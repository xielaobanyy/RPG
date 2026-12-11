import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import warnings
warnings.filterwarnings("ignore")
from segment_anything import sam_model_registry, SamPredictor
import segment_anything.build_sam as build_sam_module
import segment_anything.modeling as modeling_module
import torch.nn as nn
import torch
import argparse
import csv
import os
from torch import optim
from torch.utils.data import DataLoader
from rpg.data import TrainingDataset, stack_dict_batched, TestingDataset

from rpg.utils import FocalDiceloss_IoULoss, get_logger, generate_point, setting_prompt_none
from rpg.metrics import SegMetrics
import time
from tqdm import tqdm
import numpy as np
import datetime
from torch.nn import functional as F
import random
from segment_anything.modeling.common import LayerNorm2d
from segment_anything.modeling.image_encoder import Block, EPrompt


class SimplePatchEmbed(nn.Module):
    def __init__(self, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        self.proj = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x):
        x = self.proj(x)
        return x.permute(0, 2, 3, 1)


class PrefixPrompt(nn.Module):
    def __init__(self, num_layers, length, embed_dim, num_heads, prompt_init="uniform"):
        super().__init__()
        assert embed_dim % num_heads == 0
        prompt_shape = (num_layers, 2, length, num_heads, embed_dim // num_heads)
        if prompt_init == "zero":
            self.prompt = nn.Parameter(torch.zeros(prompt_shape))
        elif prompt_init == "uniform":
            self.prompt = nn.Parameter(torch.randn(prompt_shape))
            nn.init.uniform_(self.prompt, -1, 1)
        else:
            raise ValueError(f"Unsupported prompt_init: {prompt_init}")

    def forward(self, layer_counter, batch_size):
        prompt = self.prompt[layer_counter]
        return prompt.unsqueeze(0).expand(batch_size, -1, -1, -1, -1)


class SpatiallyBoundAttention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        attn_drop=0.0,
        proj_drop=0.0,
        wrong_region_bias=-2.0,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.wrong_region_bias = float(wrong_region_bias)

    def _regional_prefix_mask(
        self,
        batch_size,
        token_count,
        prefix_count,
        upper_prefix_count,
        token_grid_size,
        has_cls_token,
        device,
        upper_token_mask=None,
        lower_token_mask=None,
    ):
        if token_grid_size * token_grid_size + int(has_cls_token) != token_count:
            raise ValueError(
                "Token layout does not match the regional prompt mask: "
                f"tokens={token_count}, grid={token_grid_size}, "
                f"has_cls_token={has_cls_token}."
            )
        allowed = torch.ones(
            (batch_size, token_count, prefix_count),
            dtype=torch.bool,
            device=device,
        )
        spatial_offset = int(has_cls_token)

        if upper_token_mask is None or lower_token_mask is None:
            split_row = token_grid_size // 2
            spatial_rows = torch.arange(
                token_grid_size,
                device=device,
            ).repeat_interleave(token_grid_size)
            upper_tokens = spatial_rows < split_row
            lower_tokens = ~upper_tokens
            upper_tokens = upper_tokens.unsqueeze(0).expand(batch_size, -1)
            lower_tokens = lower_tokens.unsqueeze(0).expand(batch_size, -1)
        else:
            upper_tokens = upper_token_mask.to(device=device, dtype=torch.bool)
            lower_tokens = lower_token_mask.to(device=device, dtype=torch.bool)
            upper_tokens = upper_tokens.reshape(batch_size, -1)
            lower_tokens = lower_tokens.reshape(batch_size, -1)
            expected_tokens = token_grid_size * token_grid_size
            if upper_tokens.shape[1] != expected_tokens or lower_tokens.shape[1] != expected_tokens:
                raise ValueError(
                    "Regional token masks must match the patch-token grid: "
                    f"upper={tuple(upper_tokens.shape)}, "
                    f"lower={tuple(lower_tokens.shape)}, "
                    f"expected_spatial_tokens={expected_tokens}."
                )

        # A patch intersecting both contour bands is left neutral and can use both
        # prompt branches. Only unambiguous upper/lower patches are hard-bound.
        upper_only = upper_tokens & ~lower_tokens
        lower_only = lower_tokens & ~upper_tokens

        spatial_allowed = torch.ones(
            (
                batch_size,
                token_grid_size * token_grid_size,
                prefix_count,
            ),
            dtype=torch.bool,
            device=device,
        )
        if upper_prefix_count > 0:
            spatial_allowed[:, :, :upper_prefix_count] &= ~lower_only.unsqueeze(-1)
        if upper_prefix_count < prefix_count:
            spatial_allowed[:, :, upper_prefix_count:] &= ~upper_only.unsqueeze(-1)
        allowed[:, spatial_offset:, :] = spatial_allowed
        return allowed

    def forward(self, x, prompt):
        batch_size, token_count, dim = x.shape
        qkv = self.qkv(x).reshape(
            batch_size,
            token_count,
            3,
            self.num_heads,
            dim // self.num_heads,
        ).permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(0)
        prefix_mask = None

        if prompt is not None:
            if isinstance(prompt, dict):
                prompt_tensor = prompt["tensor"]
                upper_prefix_count = int(prompt["upper_prefix_count"])
                token_grid_size = int(prompt["token_grid_size"])
                has_cls_token = bool(prompt.get("has_cls_token", True))
                upper_token_mask = prompt.get("upper_token_mask")
                lower_token_mask = prompt.get("lower_token_mask")
            else:
                prompt_tensor = prompt
                upper_prefix_count = prompt_tensor.shape[2]
                token_grid_size = int(round((token_count - 1) ** 0.5))
                has_cls_token = True
                upper_token_mask = None
                lower_token_mask = None

            prompt_tensor = prompt_tensor.permute(
                1,
                0,
                3,
                2,
                4,
            ).contiguous()
            key_prefix = prompt_tensor[0]
            value_prefix = prompt_tensor[1]
            prefix_count = key_prefix.shape[2]
            prefix_mask = self._regional_prefix_mask(
                batch_size,
                token_count,
                prefix_count,
                upper_prefix_count,
                token_grid_size,
                has_cls_token,
                x.device,
                upper_token_mask=upper_token_mask,
                lower_token_mask=lower_token_mask,
            )
            key = torch.cat([key_prefix, key], dim=2)
            value = torch.cat([value_prefix, value], dim=2)

        attention = (query @ key.transpose(-2, -1)) * self.scale
        if prefix_mask is not None:
            disallowed = ~prefix_mask
            prefix_count = prefix_mask.shape[2]
            prefix_attention = attention[
                :,
                :,
                :,
                :prefix_count,
            ]
            if self.wrong_region_bias <= -1e4:
                prefix_attention = prefix_attention.masked_fill(
                    disallowed.unsqueeze(1),
                    torch.finfo(attention.dtype).min,
                )
            else:
                prefix_attention = prefix_attention + (
                    disallowed.unsqueeze(1).to(prefix_attention.dtype)
                    * self.wrong_region_bias
                )
            attention[:, :, :, :prefix_count] = prefix_attention
        attention = self.attn_drop(attention.softmax(dim=-1))
        x = (attention @ value).transpose(1, 2).reshape(
            batch_size,
            token_count,
            dim,
        )
        return self.proj_drop(self.proj(x))


class SpatiallyBoundBlock(Block):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=True,
        norm_layer=nn.LayerNorm,
        act_layer=nn.GELU,
        use_rel_pos=False,
        rel_pos_zero_init=True,
        window_size=0,
        input_size=None,
        adapter=False,
        wrong_region_bias=-2.0,
    ):
        super().__init__(
            dim=dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            norm_layer=norm_layer,
            act_layer=act_layer,
            use_rel_pos=use_rel_pos,
            rel_pos_zero_init=rel_pos_zero_init,
            window_size=window_size,
            input_size=input_size,
            adapter=adapter,
        )
        self.attn = SpatiallyBoundAttention(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            wrong_region_bias=wrong_region_bias,
        )


class FrequencyQueryBuilder(nn.Module):
    def __init__(
        self,
        image_size,
        embed_dim,
        upper_band_height=48,
        lower_band_height=48,
        region_source="label",
        train_contour_jitter=8,
        train_contour_morph=5,
        train_contour_column_drop=0.1,
        train_midline_prob=0.25,
    ):
        super().__init__()
        self.image_size = image_size
        self.upper_band_height = int(upper_band_height)
        self.lower_band_height = int(lower_band_height)
        self.region_source = region_source
        self.train_contour_jitter = max(0, int(train_contour_jitter))
        self.train_contour_morph = max(1, int(train_contour_morph))
        self.train_contour_column_drop = max(
            0.0,
            min(float(train_contour_column_drop), 0.95),
        )
        self.train_midline_prob = max(
            0.0,
            min(float(train_midline_prob), 1.0),
        )
        upper_descriptor_dim = self.upper_band_height + image_size
        lower_descriptor_dim = self.lower_band_height + image_size
        self.upper_amp_proj = nn.Sequential(
            nn.LayerNorm(upper_descriptor_dim),
            nn.Linear(upper_descriptor_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.lower_phase_proj = nn.Sequential(
            nn.LayerNorm(lower_descriptor_dim),
            nn.Linear(lower_descriptor_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def _fft_descriptor(self, region, mode):
        spectrum = torch.fft.fft2(region, dim=(-2, -1))
        if mode == "amplitude":
            freq_map = torch.log1p(torch.abs(spectrum))
        elif mode == "phase":
            freq_map = torch.angle(spectrum)
        else:
            raise ValueError(f"Unsupported frequency mode: {mode}")
        row_profile = freq_map.mean(dim=-1)
        col_profile = freq_map.mean(dim=-2)
        return torch.cat([row_profile, col_profile], dim=-1)

    def _align_labels(self, labels, batch_size, height, width):
        if labels is None:
            return None
        if labels.ndim == 3:
            labels = labels.unsqueeze(1)
        if labels.ndim != 4:
            raise ValueError(
                f"IMT labels must have shape [B, 1, H, W], got {tuple(labels.shape)}."
            )
        if labels.shape[0] != batch_size:
            if labels.shape[0] % batch_size != 0:
                raise ValueError(
                    "Cannot align IMT labels with images: "
                    f"images={batch_size}, labels={labels.shape[0]}."
                )
            labels = labels.reshape(
                batch_size,
                -1,
                labels.shape[-2],
                labels.shape[-1],
            ).amax(dim=1, keepdim=True)
        if labels.shape[-2:] != (height, width):
            labels = F.interpolate(
                labels.float(),
                size=(height, width),
                mode="nearest",
            )
        return labels[:, 0] > 0.5

    def _fallback_walls(self, batch_size, width, height, device):
        upper_y = torch.full(
            (batch_size, width),
            max(height // 2 - 1, 0),
            device=device,
            dtype=torch.long,
        )
        lower_y = torch.full(
            (batch_size, width),
            min(height // 2, height - 1),
            device=device,
            dtype=torch.long,
        )
        valid_columns = torch.ones(
            (batch_size, width),
            device=device,
            dtype=torch.bool,
        )
        return upper_y, lower_y, valid_columns

    def _perturb_training_labels(self, labels):
        batch_size, height, width = labels.shape
        perturbed = labels.float()

        if self.train_contour_jitter > 0:
            shifts = torch.randint(
                -self.train_contour_jitter,
                self.train_contour_jitter + 1,
                (batch_size, 1, 1),
                device=labels.device,
            )
            target_rows = torch.arange(
                height,
                device=labels.device,
            ).view(1, height, 1)
            source_rows = target_rows - shifts
            valid_rows = (source_rows >= 0) & (source_rows < height)
            source_rows = source_rows.clamp(0, height - 1).expand(-1, -1, width)
            perturbed = torch.gather(
                perturbed,
                dim=1,
                index=source_rows,
            ) * valid_rows.to(perturbed.dtype)

        kernel_size = self.train_contour_morph
        if kernel_size % 2 == 0:
            kernel_size += 1
        if kernel_size > 1:
            morph_mode = int(
                torch.randint(0, 3, (1,), device=labels.device).item()
            )
            padding = kernel_size // 2
            if morph_mode == 1:
                perturbed = F.max_pool2d(
                    perturbed.unsqueeze(1),
                    kernel_size=kernel_size,
                    stride=1,
                    padding=padding,
                )[:, 0]
            elif morph_mode == 2:
                perturbed = 1.0 - F.max_pool2d(
                    (1.0 - perturbed).unsqueeze(1),
                    kernel_size=kernel_size,
                    stride=1,
                    padding=padding,
                )[:, 0]

        if self.train_contour_column_drop > 0:
            keep_columns = (
                torch.rand(
                    batch_size,
                    width,
                    device=labels.device,
                )
                >= self.train_contour_column_drop
            )
            perturbed = perturbed * keep_columns.unsqueeze(1).to(perturbed.dtype)
        return perturbed > 0.5

    def _imt_walls(
        self,
        labels,
        batch_size,
        height,
        width,
        device,
        perturb=False,
    ):
        labels = self._align_labels(labels, batch_size, height, width)
        if labels is None:
            return self._fallback_walls(batch_size, width, height, device)
        if perturb:
            labels = self._perturb_training_labels(labels)

        row_ids = torch.arange(height, device=device).view(1, height, 1)
        upper_y = torch.where(labels, row_ids, height).amin(dim=1)
        lower_y = torch.where(labels, row_ids, -1).amax(dim=1)
        valid_columns = lower_y >= 0

        # IMT masks may not span every image column. Fill missing columns with
        # each sample's median wall position instead of turning them into zeros.
        fallback_upper, fallback_lower, _ = self._fallback_walls(
            batch_size,
            width,
            height,
            device,
        )
        nan = torch.full_like(upper_y, float("nan"), dtype=torch.float32)
        upper_for_median = torch.where(valid_columns, upper_y.float(), nan)
        lower_for_median = torch.where(valid_columns, lower_y.float(), nan)
        median_upper = torch.nanmedian(upper_for_median, dim=1).values
        median_lower = torch.nanmedian(lower_for_median, dim=1).values
        empty_samples = ~valid_columns.any(dim=1)
        median_upper = torch.where(
            empty_samples,
            fallback_upper[:, 0].float(),
            median_upper,
        ).long()
        median_lower = torch.where(
            empty_samples,
            fallback_lower[:, 0].float(),
            median_lower,
        ).long()
        upper_y = torch.where(valid_columns, upper_y, median_upper.unsqueeze(1))
        lower_y = torch.where(valid_columns, lower_y, median_lower.unsqueeze(1))
        valid_columns = torch.where(
            empty_samples.unsqueeze(1),
            torch.ones_like(valid_columns),
            valid_columns,
        )
        return upper_y.clamp(0, height - 1), lower_y.clamp(0, height - 1), valid_columns

    def _extract_contour_band(
        self,
        gray,
        wall_y,
        valid_columns,
        band_height,
        direction,
    ):
        batch_size, height, width = gray.shape
        offsets = torch.arange(
            band_height,
            device=gray.device,
            dtype=torch.long,
        ).view(1, band_height, 1)
        if direction == "upper":
            row_idx = wall_y.unsqueeze(1) - (band_height - 1 - offsets)
        elif direction == "lower":
            row_idx = wall_y.unsqueeze(1) + 1 + offsets
        else:
            raise ValueError(f"Unsupported contour-band direction: {direction}")
        valid = (row_idx >= 0) & (row_idx < height)
        row_idx = row_idx.clamp(0, height - 1).expand(-1, -1, width)
        band = torch.gather(gray, dim=1, index=row_idx)
        valid = valid & valid_columns.unsqueeze(1)
        return band * valid.to(dtype=gray.dtype)

    def _token_region_masks(
        self,
        upper_y,
        lower_y,
        valid_columns,
        height,
        width,
    ):
        upper_mask = torch.zeros(
            (upper_y.shape[0], height, width),
            device=upper_y.device,
            dtype=torch.float32,
        )
        lower_mask = torch.zeros_like(upper_mask)
        rows = torch.arange(height, device=upper_y.device).view(1, height, 1)
        upper_start = upper_y.unsqueeze(1) - self.upper_band_height + 1
        lower_end = lower_y.unsqueeze(1) + self.lower_band_height
        upper_mask = (
            (rows >= upper_start)
            & (rows <= upper_y.unsqueeze(1))
            & valid_columns.unsqueeze(1)
        ).float()
        lower_mask = (
            (rows > lower_y.unsqueeze(1))
            & (rows <= lower_end)
            & valid_columns.unsqueeze(1)
        ).float()
        token_grid_size = self.image_size // 16
        upper_tokens = F.adaptive_max_pool2d(
            upper_mask.unsqueeze(1),
            (token_grid_size, token_grid_size),
        )[:, 0] > 0
        lower_tokens = F.adaptive_max_pool2d(
            lower_mask.unsqueeze(1),
            (token_grid_size, token_grid_size),
        )[:, 0] > 0
        return upper_tokens, lower_tokens

    def forward(self, images, labels=None, train=False):
        gray = images.mean(dim=1)
        batch_size, height, width = gray.shape
        use_labels = labels is not None and self.region_source != "midline"
        if (
            train
            and use_labels
            and self.region_source in ("coarse", "auto")
            and self.train_midline_prob > 0
        ):
            use_labels = bool(
                torch.rand((), device=gray.device).item()
                >= self.train_midline_prob
            )
        upper_y, lower_y, valid_columns = self._imt_walls(
            labels if use_labels else None,
            batch_size,
            height,
            width,
            gray.device,
            perturb=bool(
                train
                and use_labels
                and self.region_source in ("coarse", "auto")
            ),
        )
        upper = self._extract_contour_band(
            gray,
            upper_y,
            valid_columns,
            self.upper_band_height,
            "upper",
        )
        lower = self._extract_contour_band(
            gray,
            lower_y,
            valid_columns,
            self.lower_band_height,
            "lower",
        )
        upper_query = self.upper_amp_proj(self._fft_descriptor(upper, "amplitude"))
        lower_query = self.lower_phase_proj(self._fft_descriptor(lower, "phase"))
        upper_tokens, lower_tokens = self._token_region_masks(
            upper_y,
            lower_y,
            valid_columns,
            height,
            width,
        )
        return upper_query, lower_query, upper_tokens, lower_tokens


def wrap_phase(phase):
    return torch.atan2(torch.sin(phase), torch.cos(phase))


def low_frequency_mask(height, width, ratio, device, dtype):
    fy = torch.fft.fftfreq(height, device=device).view(height, 1)
    fx = torch.fft.fftfreq(width, device=device).view(1, width)
    radius = torch.sqrt(fx.square() + fy.square())
    cutoff = max(float(ratio), 1.0 / max(height, width))
    return (radius <= cutoff).to(dtype=dtype)


class RegionFrequencyPrototypeMemory:
    def __init__(self, low_freq_ratio=0.25):
        self.low_freq_ratio = float(low_freq_ratio)
        self.prototypes = []
        self.reset_current()

    def reset_current(self):
        self.current_task_idx = None
        self.upper_amp_sum = None
        self.lower_phase_sin_sum = None
        self.lower_phase_cos_sum = None
        self.count = 0

    def begin_task(self, task_idx):
        self.reset_current()
        self.current_task_idx = int(task_idx)

    def __len__(self):
        return len(self.prototypes)

    def _extract_region_bands(self, freq_query, images, labels):
        gray = images.mean(dim=1)
        batch_size, height, width = gray.shape
        upper_y, lower_y, valid_columns = freq_query._imt_walls(
            labels,
            batch_size,
            height,
            width,
            gray.device,
            perturb=False,
        )
        upper = freq_query._extract_contour_band(
            gray,
            upper_y,
            valid_columns,
            freq_query.upper_band_height,
            "upper",
        )
        lower = freq_query._extract_contour_band(
            gray,
            lower_y,
            valid_columns,
            freq_query.lower_band_height,
            "lower",
        )
        return upper, lower, upper_y, lower_y, valid_columns

    @torch.no_grad()
    def update_current(self, freq_query, images, labels):
        upper, lower, _, _, _ = self._extract_region_bands(
            freq_query,
            images.detach(),
            labels.detach() if torch.is_tensor(labels) else labels,
        )
        upper_amp = torch.abs(torch.fft.fft2(upper, dim=(-2, -1)))
        lower_phase = torch.angle(torch.fft.fft2(lower, dim=(-2, -1)))
        batch_count = int(images.shape[0])
        upper_amp_sum = upper_amp.sum(dim=0)
        lower_sin_sum = torch.sin(lower_phase).sum(dim=0)
        lower_cos_sum = torch.cos(lower_phase).sum(dim=0)
        if self.upper_amp_sum is None:
            self.upper_amp_sum = upper_amp_sum
            self.lower_phase_sin_sum = lower_sin_sum
            self.lower_phase_cos_sum = lower_cos_sum
        else:
            self.upper_amp_sum = self.upper_amp_sum + upper_amp_sum
            self.lower_phase_sin_sum = self.lower_phase_sin_sum + lower_sin_sum
            self.lower_phase_cos_sum = self.lower_phase_cos_sum + lower_cos_sum
        self.count += batch_count

    @torch.no_grad()
    def finalize_task(self):
        if self.count <= 0 or self.upper_amp_sum is None:
            return None
        upper_amp = self.upper_amp_sum / float(self.count)
        lower_phase = torch.atan2(
            self.lower_phase_sin_sum / float(self.count),
            self.lower_phase_cos_sum / float(self.count),
        )
        prototype = {
            "task_idx": self.current_task_idx,
            "upper_amp": upper_amp.detach().cpu(),
            "lower_phase": lower_phase.detach().cpu(),
        }
        self.prototypes.append(prototype)
        self.reset_current()
        return prototype

    def _sample_interpolated_prototype(self, device, dtype):
        if len(self.prototypes) == 0:
            return None, None
        if len(self.prototypes) == 1:
            first = second = self.prototypes[0]
        else:
            first, second = random.sample(self.prototypes, 2)
        alpha = torch.rand((), device=device, dtype=dtype)
        upper_first = first["upper_amp"].to(device=device, dtype=dtype)
        upper_second = second["upper_amp"].to(device=device, dtype=dtype)
        lower_first = first["lower_phase"].to(device=device, dtype=dtype)
        lower_second = second["lower_phase"].to(device=device, dtype=dtype)
        upper_proto = alpha * upper_first + (1.0 - alpha) * upper_second
        lower_delta = wrap_phase(lower_second - lower_first)
        lower_proto = wrap_phase(lower_first + (1.0 - alpha) * lower_delta)
        return upper_proto, lower_proto

    def _prototype_context_queries(self, freq_query, upper_proto, lower_proto):
        upper_descriptor = torch.cat(
            [
                torch.log1p(upper_proto).mean(dim=-1),
                torch.log1p(upper_proto).mean(dim=-2),
            ],
            dim=-1,
        )
        lower_descriptor = torch.cat(
            [
                lower_proto.mean(dim=-1),
                lower_proto.mean(dim=-2),
            ],
            dim=-1,
        )
        graph_upper_query = freq_query.upper_amp_proj(upper_descriptor.unsqueeze(0))
        graph_lower_query = freq_query.lower_phase_proj(lower_descriptor.unsqueeze(0))
        return graph_upper_query, graph_lower_query

    def _scatter_band_delta(
        self,
        images,
        delta_band,
        wall_y,
        valid_columns,
        direction,
    ):
        batch_size, channels, height, width = images.shape
        band_height = delta_band.shape[1]
        offsets = torch.arange(
            band_height,
            device=images.device,
            dtype=torch.long,
        ).view(1, band_height, 1)
        if direction == "upper":
            row_idx = wall_y.unsqueeze(1) - (band_height - 1 - offsets)
        elif direction == "lower":
            row_idx = wall_y.unsqueeze(1) + 1 + offsets
        else:
            raise ValueError(f"Unsupported contour-band direction: {direction}")
        valid = (row_idx >= 0) & (row_idx < height) & valid_columns.unsqueeze(1)
        row_idx = row_idx.clamp(0, height - 1).expand(-1, -1, width)
        delta_canvas = torch.zeros(
            (batch_size, height, width),
            device=images.device,
            dtype=images.dtype,
        )
        delta_canvas.scatter_add_(1, row_idx, delta_band * valid.to(images.dtype))
        return images + delta_canvas.unsqueeze(1).expand(-1, channels, -1, -1)

    @torch.no_grad()
    def build_replay_inputs(self, args, freq_query, batched_input):
        if len(self.prototypes) == 0:
            return None, None, None, None
        images = batched_input["image"].detach()
        labels = batched_input["label"].detach()
        upper, lower, upper_y, lower_y, valid_columns = self._extract_region_bands(
            freq_query,
            images,
            labels,
        )
        upper_proto, lower_proto = self._sample_interpolated_prototype(
            images.device,
            images.dtype,
        )
        if upper_proto is None or lower_proto is None:
            return None, None, None, None
        graph_upper_query, graph_lower_query = self._prototype_context_queries(
            freq_query,
            upper_proto,
            lower_proto,
        )

        upper_spectrum = torch.fft.fft2(upper, dim=(-2, -1))
        upper_amp = torch.abs(upper_spectrum)
        upper_phase = torch.angle(upper_spectrum)
        lower_spectrum = torch.fft.fft2(lower, dim=(-2, -1))
        lower_amp = torch.abs(lower_spectrum)
        lower_phase = torch.angle(lower_spectrum)
        mask = low_frequency_mask(
            upper.shape[-2],
            upper.shape[-1],
            self.low_freq_ratio,
            images.device,
            images.dtype,
        ).unsqueeze(0)

        amp_strength = max(float(args.rfr_amp_blend_strength), 0.0)
        upper_amp_hat = (
            upper_amp
            + amp_strength * mask * (upper_proto.unsqueeze(0) - upper_amp)
        ).clamp_min(0.0)
        upper_hat = torch.fft.ifft2(
            upper_amp_hat * torch.exp(1j * upper_phase),
            dim=(-2, -1),
        ).real

        if float(args.rfr_phase_blend_beta) >= 0.0:
            beta = torch.tensor(
                float(args.rfr_phase_blend_beta),
                device=images.device,
                dtype=images.dtype,
            )
        else:
            beta = torch.rand((), device=images.device, dtype=images.dtype)
        lower_phase_hat = wrap_phase(
            lower_phase + beta * mask * wrap_phase(lower_proto.unsqueeze(0) - lower_phase)
        )
        lower_hat = torch.fft.ifft2(
            lower_amp * torch.exp(1j * lower_phase_hat),
            dim=(-2, -1),
        ).real

        upper_images = self._scatter_band_delta(
            images.clone(),
            upper_hat - upper,
            upper_y,
            valid_columns,
            "upper",
        )
        lower_images = self._scatter_band_delta(
            images.clone(),
            lower_hat - lower,
            lower_y,
            valid_columns,
            "lower",
        )
        upper_input = clone_training_input_with_image(
            batched_input,
            upper_images,
            "upper_prototype_replay",
        )
        lower_input = clone_training_input_with_image(
            batched_input,
            lower_images,
            "lower_prototype_replay",
        )
        return upper_input, lower_input, graph_upper_query, graph_lower_query


class InvariantFrequencyQueryBuilder(nn.Module):
    def __init__(self, image_size, embed_dim):
        super().__init__()
        descriptor_dim = image_size // 2 + image_size
        self.upper_phase_proj = nn.Sequential(
            nn.LayerNorm(descriptor_dim),
            nn.Linear(descriptor_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.lower_amp_proj = nn.Sequential(
            nn.LayerNorm(descriptor_dim),
            nn.Linear(descriptor_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def _fft_descriptor(self, region, mode):
        spectrum = torch.fft.fft2(region, dim=(-2, -1))
        if mode == "amplitude":
            freq_map = torch.log1p(torch.abs(spectrum))
        elif mode == "phase":
            freq_map = torch.angle(spectrum)
        else:
            raise ValueError(f"Unsupported frequency mode: {mode}")
        row_profile = freq_map.mean(dim=-1)
        col_profile = freq_map.mean(dim=-2)
        return torch.cat([row_profile, col_profile], dim=-1)

    def forward(self, images):
        gray = images.mean(dim=1)
        split = gray.shape[-2] // 2
        upper = gray[:, :split, :]
        lower = gray[:, split:, :]
        upper_phase_query = self.upper_phase_proj(self._fft_descriptor(upper, "phase"))
        lower_amp_query = self.lower_amp_proj(self._fft_descriptor(lower, "amplitude"))
        return upper_phase_query, lower_amp_query


class InvariantResidualGPromptRefiner(nn.Module):
    def __init__(self, embed_dim, dropout=0.1):
        super().__init__()
        self.token_norm = nn.LayerNorm(embed_dim)
        self.query_norm = nn.LayerNorm(embed_dim)
        self.query_mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.token_mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.gate = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Sigmoid(),
        )
        self.out_mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
        )
        self.residual_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, prompt, invariant_query):
        # prompt: [B, 2, length, num_heads, head_dim]
        batch_size, dual, length, num_heads, head_dim = prompt.shape
        embed_dim = num_heads * head_dim
        tokens = prompt.permute(0, 2, 1, 3, 4).contiguous().reshape(batch_size, length * dual, embed_dim)
        norm_tokens = self.token_norm(tokens)
        norm_query = self.query_norm(invariant_query)
        query_token = self.query_mlp(norm_query).unsqueeze(1)
        attn = torch.softmax((norm_tokens * query_token).sum(dim=-1, keepdim=True) / (embed_dim ** 0.5), dim=1)
        context = (attn * norm_tokens).sum(dim=1, keepdim=True)
        gate = self.gate(torch.cat([norm_tokens, query_token.expand_as(norm_tokens)], dim=-1))
        residual = self.out_mlp(self.token_mlp(norm_tokens) * query_token + context)
        refined = tokens + self.residual_scale * gate * residual
        return refined.reshape(batch_size, length, dual, num_heads, head_dim).permute(0, 2, 1, 3, 4).contiguous()


class HeteroPromptGNNLayer(nn.Module):
    def __init__(self, embed_dim, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        self.self_proj = nn.Linear(embed_dim, embed_dim)
        self.intra_proj = nn.Linear(embed_dim, embed_dim)
        self.cross_proj = nn.Linear(embed_dim, embed_dim)
        self.context_proj = nn.Linear(embed_dim * 2, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU()

    def _normalize_adj(self, scores, mask):
        masked = scores.masked_fill(mask <= 0, -1e4)
        return torch.softmax(masked, dim=-1) * mask

    def forward(self, nodes, type_ids, context):
        norm_nodes = self.norm(nodes)
        affinity = torch.matmul(
            F.normalize(norm_nodes, dim=-1),
            F.normalize(norm_nodes, dim=-1).transpose(1, 2),
        )
        same_type = (type_ids[:, :, None] == type_ids[:, None, :]).float()
        diff_type = 1.0 - same_type
        eye = torch.eye(nodes.shape[1], device=nodes.device).unsqueeze(0)
        same_type = same_type * (1.0 - eye)

        intra_adj = self._normalize_adj(affinity, same_type)
        cross_adj = self._normalize_adj(affinity, diff_type)
        intra_msg = torch.matmul(intra_adj, self.intra_proj(norm_nodes))
        cross_msg = torch.matmul(cross_adj, self.cross_proj(norm_nodes))
        context_msg = self.context_proj(context).unsqueeze(1)
        update = self.self_proj(norm_nodes) + intra_msg + cross_msg + context_msg
        return nodes + self.dropout(self.out_proj(self.act(update)))


class HeteroPromptGNN(nn.Module):
    def __init__(self, embed_dim, num_layers=2, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList(
            [HeteroPromptGNNLayer(embed_dim, dropout=dropout) for _ in range(num_layers)]
        )

    def _pool_to_center_nodes(self, pool_prompt_raw, center_prompt_idx, batch_size):
        # pool_prompt_raw: [2, pool_size, length, num_heads, head_dim]
        dual, _, length, num_heads, head_dim = pool_prompt_raw.shape
        num_centers, slots_per_center = center_prompt_idx.shape
        flat_idx = center_prompt_idx.reshape(-1)
        selected = pool_prompt_raw.index_select(1, flat_idx)
        selected = selected.reshape(dual, num_centers, slots_per_center, length, num_heads, head_dim)
        center_nodes = selected.mean(dim=(0, 2, 3)).reshape(num_centers, num_heads * head_dim)
        return center_nodes.unsqueeze(0).expand(batch_size, -1, -1)

    def _current_delta_to_prompt_delta(self, node_delta, prompt_raw):
        # node_delta: [B, embed_dim], prompt_raw: [2, B, slots, length, num_heads, head_dim]
        dual, batch_size, slots, length, num_heads, head_dim = prompt_raw.shape
        delta = node_delta.reshape(batch_size, num_heads, head_dim)
        delta = delta.unsqueeze(0).unsqueeze(2).unsqueeze(3)
        delta = delta.expand(dual, batch_size, slots, length, num_heads, head_dim)
        return delta

    def forward(
        self,
        upper_pool_prompt_raw,
        lower_pool_prompt_raw,
        current_upper_prompt_raw,
        current_lower_prompt_raw,
        center_prompt_idx,
        current_center_pos,
        upper_query,
        lower_query,
    ):
        batch_size = upper_query.shape[0]
        upper_nodes = self._pool_to_center_nodes(
            upper_pool_prompt_raw,
            center_prompt_idx,
            batch_size,
        )
        lower_nodes = self._pool_to_center_nodes(
            lower_pool_prompt_raw,
            center_prompt_idx,
            batch_size,
        )

        if current_center_pos > 0:
            upper_nodes = torch.cat(
                [upper_nodes[:, :current_center_pos].detach(), upper_nodes[:, current_center_pos:]],
                dim=1,
            )
            lower_nodes = torch.cat(
                [lower_nodes[:, :current_center_pos].detach(), lower_nodes[:, current_center_pos:]],
                dim=1,
            )

        nodes = torch.cat([upper_nodes, lower_nodes], dim=1)
        type_ids = torch.cat(
            [
                torch.zeros(upper_nodes.shape[:2], device=nodes.device, dtype=torch.long),
                torch.ones(lower_nodes.shape[:2], device=nodes.device, dtype=torch.long),
            ],
            dim=1,
        )
        context = torch.cat([upper_query, lower_query], dim=-1)
        refined_nodes = nodes
        for layer in self.layers:
            refined_nodes = layer(refined_nodes, type_ids, context)

        upper_refined, lower_refined = torch.split(
            refined_nodes,
            [upper_nodes.shape[1], lower_nodes.shape[1]],
            dim=1,
        )
        upper_delta_node = upper_refined[:, current_center_pos] - upper_nodes[:, current_center_pos]
        lower_delta_node = lower_refined[:, current_center_pos] - lower_nodes[:, current_center_pos]
        upper_delta = self._current_delta_to_prompt_delta(upper_delta_node, current_upper_prompt_raw)
        lower_delta = self._current_delta_to_prompt_delta(lower_delta_node, current_lower_prompt_raw)
        aux = {
            "active_graph_centers": int(center_prompt_idx.shape[0]),
            "current_graph_center": int(current_center_pos),
        }
        return current_upper_prompt_raw + upper_delta, current_lower_prompt_raw + lower_delta, aux


class DualPromptImageEncoderViT(nn.Module):
    def __init__(
        self,
        img_size=1024,
        patch_size=16,
        in_chans=3,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        out_chans=256,
        qkv_bias=True,
        norm_layer=nn.LayerNorm,
        act_layer=nn.GELU,
        use_abs_pos=True,
        use_rel_pos=False,
        rel_pos_zero_init=True,
        window_size=0,
        global_attn_indexes=(),
        adapter_train=False,
        num_centers=6,
        g_prompt_length=5,
        e_prompt_length=5,
        e_prompt_pool_size=18,
        e_prompt_top_k=2,
        e_prompt_slots_per_center=3,
        e_prompt_batchwise=True,
        g_prompt_layer_idx=(0, 1),
        e_prompt_layer_idx=(2, 3, 4),
        hetero_gnn_layers=1,
        imt_upper_band_height=48,
        imt_lower_band_height=48,
        imt_region_source="label",
        imt_wrong_region_bias=-2.0,
        imt_train_contour_jitter=8,
        imt_train_contour_morph=5,
        imt_train_contour_column_drop=0.1,
        imt_train_midline_prob=0.25,
        enable_hpc=True,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.register_buffer(
            "replay_upper_query_ema",
            torch.zeros(embed_dim),
        )
        self.register_buffer(
            "replay_lower_query_ema",
            torch.zeros(embed_dim),
        )
        self.register_buffer(
            "replay_query_ema_initialized",
            torch.tensor(False, dtype=torch.bool),
        )
        self.num_centers = max(1, num_centers)
        self.e_prompt_top_k = max(1, e_prompt_top_k)
        self.center_prompt_slots = max(1, int(e_prompt_slots_per_center))
        self.enable_hpc = bool(enable_hpc)
        required_pool_size = self.num_centers * self.center_prompt_slots
        if e_prompt_pool_size < required_pool_size:
            raise ValueError(
                "e_prompt_pool_size must provide disjoint candidate slots for "
                "every center: "
                f"pool_size={e_prompt_pool_size}, centers={self.num_centers}, "
                f"slots_per_center={self.center_prompt_slots}, "
                f"required>={required_pool_size}."
            )
        if self.e_prompt_top_k > self.center_prompt_slots:
            raise ValueError(
                "e_prompt_top_k cannot exceed e_prompt_slots_per_center: "
                f"top_k={self.e_prompt_top_k}, "
                f"slots_per_center={self.center_prompt_slots}."
            )
        if g_prompt_length < 2 or g_prompt_length % 2 != 0:
            raise ValueError("g_prompt_length must be an even integer >= 2 when using upper/lower invariant G-Prompt")
        self.upper_g_prompt_length = g_prompt_length // 2
        self.lower_g_prompt_length = g_prompt_length // 2
        self.g_prompt_layer_idx = list(g_prompt_layer_idx)
        self.e_prompt_layer_idx = list(e_prompt_layer_idx)
        self.patch_embed = SimplePatchEmbed(
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
        )
        self.pos_embed = None
        if use_abs_pos:
            self.pos_embed = nn.Parameter(
                torch.zeros(1, img_size // patch_size, img_size // patch_size, embed_dim)
            )
        self.blocks = nn.ModuleList()
        for i in range(depth):
            block = SpatiallyBoundBlock(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                norm_layer=norm_layer,
                act_layer=act_layer,
                use_rel_pos=use_rel_pos,
                rel_pos_zero_init=rel_pos_zero_init,
                window_size=window_size if i not in global_attn_indexes else 0,
                input_size=(img_size // patch_size, img_size // patch_size),
                adapter=False,
                wrong_region_bias=imt_wrong_region_bias,
            )
            self.blocks.append(block)
        self.neck = nn.Sequential(
            nn.Conv2d(embed_dim, out_chans, kernel_size=1, bias=False),
            LayerNorm2d(out_chans),
            nn.Conv2d(out_chans, out_chans, kernel_size=3, padding=1, bias=False),
            LayerNorm2d(out_chans),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.prompt = nn.ModuleDict(
            {
                "upper_g_prompt": PrefixPrompt(
                    num_layers=len(self.g_prompt_layer_idx),
                    length=self.upper_g_prompt_length,
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    prompt_init="uniform",
                ),
                "lower_g_prompt": PrefixPrompt(
                    num_layers=len(self.g_prompt_layer_idx),
                    length=self.lower_g_prompt_length,
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    prompt_init="uniform",
                ),
                "freq_query": FrequencyQueryBuilder(
                    image_size=img_size,
                    embed_dim=embed_dim,
                    upper_band_height=imt_upper_band_height,
                    lower_band_height=imt_lower_band_height,
                    region_source=imt_region_source,
                    train_contour_jitter=imt_train_contour_jitter,
                    train_contour_morph=imt_train_contour_morph,
                    train_contour_column_drop=imt_train_contour_column_drop,
                    train_midline_prob=imt_train_midline_prob,
                ),
                "upper_e_prompt": EPrompt(
                    length=e_prompt_length,
                    embed_dim=embed_dim,
                    embedding_key="cls",
                    prompt_init="uniform",
                    prompt_pool=True,
                    prompt_key=True,
                    pool_size=e_prompt_pool_size,
                    top_k=e_prompt_top_k,
                    batchwise_prompt=e_prompt_batchwise,
                    prompt_key_init="uniform",
                    num_layers=len(self.e_prompt_layer_idx),
                    use_prefix_tune_for_e_prompt=True,
                    num_heads=num_heads,
                    same_key_value=False,
                ),
                "lower_e_prompt": EPrompt(
                    length=e_prompt_length,
                    embed_dim=embed_dim,
                    embedding_key="cls",
                    prompt_init="uniform",
                    prompt_pool=True,
                    prompt_key=True,
                    pool_size=e_prompt_pool_size,
                    top_k=e_prompt_top_k,
                    batchwise_prompt=e_prompt_batchwise,
                    prompt_key_init="uniform",
                    num_layers=len(self.e_prompt_layer_idx),
                    use_prefix_tune_for_e_prompt=True,
                    num_heads=num_heads,
                    same_key_value=False,
                ),
                "hetero_gnn": nn.ModuleList(
                    [
                        HeteroPromptGNN(embed_dim=embed_dim, num_layers=hetero_gnn_layers)
                        for _ in range(len(self.e_prompt_layer_idx))
                    ]
                ),
            }
        )

    def _forward_backbone_tokens(self, x):
        for blk in self.blocks:
            x = blk(x)
        return x

    def _center_index(self, task_id):
        center_idx = max(int(task_id) - 1, 0)
        return min(center_idx, self.num_centers - 1)

    def _center_prompt_indices(self, prompt_module, center_idx, device):
        start = center_idx * self.center_prompt_slots
        end = start + self.center_prompt_slots
        if end > prompt_module.pool_size:
            raise ValueError(
                f"Center {center_idx} requires prompt slots [{start}, {end}), "
                f"but pool size is {prompt_module.pool_size}."
            )
        return torch.arange(start, end, device=device, dtype=torch.long)

    def _active_center_prompt_indices(self, prompt_module, current_center_idx, device):
        active_center_count = min(current_center_idx + 1, self.num_centers)
        return torch.stack(
            [
                self._center_prompt_indices(prompt_module, center_idx, device)
                for center_idx in range(active_center_count)
            ],
            dim=0,
        )

    def _query_selected_prompt_mask(
        self,
        prompt_module,
        task_id,
        query,
    ):
        center_idx = self._center_index(task_id)
        candidate_idx = self._center_prompt_indices(
            prompt_module,
            center_idx,
            query.device,
        )
        candidate_keys = prompt_module.prompt_key.index_select(
            0,
            candidate_idx,
        )
        candidate_keys = F.normalize(candidate_keys, dim=-1)
        normalized_query = F.normalize(query, dim=-1)
        similarity = normalized_query @ candidate_keys.transpose(0, 1)
        local_idx = similarity.topk(
            k=self.e_prompt_top_k,
            dim=1,
        ).indices
        return candidate_idx[local_idx]

    def _regional_prompt(
        self,
        upper_prompt,
        lower_prompt,
        upper_token_mask,
        lower_token_mask,
    ):
        return {
            "tensor": torch.cat([upper_prompt, lower_prompt], dim=2),
            "upper_prefix_count": upper_prompt.shape[2],
            "token_grid_size": self.img_size // self.patch_size,
            "has_cls_token": self.cls_token is not None,
            "upper_token_mask": upper_token_mask,
            "lower_token_mask": lower_token_mask,
        }

    @torch.no_grad()
    def update_replay_query_ema(
        self,
        upper_query,
        lower_query,
        decay,
    ):
        upper_mean = upper_query.detach().mean(dim=0)
        lower_mean = lower_query.detach().mean(dim=0)
        decay = float(decay)
        if not bool(self.replay_query_ema_initialized.item()):
            self.replay_upper_query_ema.copy_(upper_mean)
            self.replay_lower_query_ema.copy_(lower_mean)
            self.replay_query_ema_initialized.fill_(True)
            return
        self.replay_upper_query_ema.mul_(decay).add_(
            upper_mean,
            alpha=1.0 - decay,
        )
        self.replay_lower_query_ema.mul_(decay).add_(
            lower_mean,
            alpha=1.0 - decay,
        )

    def _resolve_graph_queries(
        self,
        batch_size,
        upper_query,
        lower_query,
        graph_upper_query,
        graph_lower_query,
    ):
        if graph_upper_query is None or graph_lower_query is None:
            if not bool(self.replay_query_ema_initialized.item()):
                graph_upper_query = upper_query.mean(dim=0, keepdim=True)
                graph_lower_query = lower_query.mean(dim=0, keepdim=True)
            else:
                graph_upper_query = self.replay_upper_query_ema.unsqueeze(0)
                graph_lower_query = self.replay_lower_query_ema.unsqueeze(0)

        def expand_query(query, reference):
            query = query.to(device=reference.device, dtype=reference.dtype)
            if query.ndim == 1:
                query = query.unsqueeze(0)
            if query.shape[0] == 1:
                return query.expand(batch_size, -1)
            if query.shape[0] != batch_size:
                query = query.mean(dim=0, keepdim=True).expand(batch_size, -1)
            return query

        return (
            expand_query(graph_upper_query, upper_query),
            expand_query(graph_lower_query, lower_query),
        )

    def forward(
        self,
        x: torch.Tensor,
        task_id=-1,
        cls_features=None,
        train=False,
        return_aux=False,
        labels=None,
        sample_types=None,
        graph_upper_query=None,
        graph_lower_query=None,
    ):
        input_images = x
        x = self.patch_embed(x)
        if self.pos_embed is not None:
            x = x + self.pos_embed
        b, _, _, dim = x.size()
        x = x.reshape(b, -1, dim)

        if self.cls_token is not None:
            x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1)

        current_center_idx = self._center_index(task_id)
        upper_query, lower_query, upper_token_mask, lower_token_mask = self.prompt["freq_query"](
            input_images,
            labels=labels,
            train=train,
        )
        upper_prompt_mask = self._query_selected_prompt_mask(
            self.prompt["upper_e_prompt"],
            task_id,
            upper_query,
        )
        lower_prompt_mask = self._query_selected_prompt_mask(
            self.prompt["lower_e_prompt"],
            task_id,
            lower_query,
        )
        active_center_prompt_idx = self._active_center_prompt_indices(
            self.prompt["upper_e_prompt"],
            current_center_idx,
            x.device,
        )
        upper_out = self.prompt["upper_e_prompt"](x, prompt_mask=upper_prompt_mask, cls_features=upper_query)
        lower_out = self.prompt["lower_e_prompt"](x, prompt_mask=lower_prompt_mask, cls_features=lower_query)
        upper_e_prompt_raw = upper_out["batched_prompt_raw"]
        lower_e_prompt_raw = lower_out["batched_prompt_raw"]
        if current_center_idx > 0 and self.enable_hpc:
            graph_upper_query, graph_lower_query = self._resolve_graph_queries(
                b,
                upper_query,
                lower_query,
                graph_upper_query,
                graph_lower_query,
            )

        g_prompt_counter = -1
        e_prompt_counter = -1
        graph_aux = {}
        g_shared_feature = None
        for i, blk in enumerate(self.blocks):
            if i in self.g_prompt_layer_idx:
                g_prompt_counter += 1
                upper_g_prompt = self.prompt["upper_g_prompt"](g_prompt_counter, x.shape[0])
                lower_g_prompt = self.prompt["lower_g_prompt"](g_prompt_counter, x.shape[0])
                g_prompt = self._regional_prompt(
                    upper_g_prompt,
                    lower_g_prompt,
                    upper_token_mask,
                    lower_token_mask,
                )
                x = blk(x, prompt=g_prompt)
                g_shared_feature = F.normalize(x.mean(dim=1), dim=-1)
            elif i in self.e_prompt_layer_idx:
                e_prompt_counter += 1
                if current_center_idx == 0 or not self.enable_hpc:
                    refined_upper_raw = upper_e_prompt_raw[e_prompt_counter]
                    refined_lower_raw = lower_e_prompt_raw[e_prompt_counter]
                    graph_aux = {
                        "active_graph_centers": 0,
                        "current_graph_center": current_center_idx,
                    }
                else:
                    refined_upper_raw, refined_lower_raw, graph_aux = self.prompt["hetero_gnn"][e_prompt_counter](
                        self.prompt["upper_e_prompt"].prompt[e_prompt_counter],
                        self.prompt["lower_e_prompt"].prompt[e_prompt_counter],
                        upper_e_prompt_raw[e_prompt_counter],
                        lower_e_prompt_raw[e_prompt_counter],
                        active_center_prompt_idx,
                        current_center_idx,
                        graph_upper_query,
                        graph_lower_query,
                    )
                upper_prompt = refined_upper_raw.reshape(
                    refined_upper_raw.shape[1],
                    refined_upper_raw.shape[0],
                    refined_upper_raw.shape[2] * refined_upper_raw.shape[3],
                    refined_upper_raw.shape[4],
                    refined_upper_raw.shape[5],
                )
                lower_prompt = refined_lower_raw.reshape(
                    refined_lower_raw.shape[1],
                    refined_lower_raw.shape[0],
                    refined_lower_raw.shape[2] * refined_lower_raw.shape[3],
                    refined_lower_raw.shape[4],
                    refined_lower_raw.shape[5],
                )
                merged_e_prompt = self._regional_prompt(
                    upper_prompt,
                    lower_prompt,
                    upper_token_mask,
                    lower_token_mask,
                )
                x = blk(x, prompt=merged_e_prompt)
            else:
                x = blk(x)

        x = x[:, 1:, :]
        token_size = self.img_size // self.patch_size
        x = x.transpose(1, 2).reshape(b, dim, token_size, token_size)
        x = self.neck(x)
        x = x.reshape(b, -1, token_size)
        if return_aux:
            aux = {
                "upper_reduce_sim": upper_out.get("reduce_sim", torch.tensor(0.0, device=x.device)),
                "lower_reduce_sim": lower_out.get("reduce_sim", torch.tensor(0.0, device=x.device)),
                "upper_prompt_idx": upper_out.get("prompt_idx"),
                "lower_prompt_idx": lower_out.get("prompt_idx"),
                "upper_token_mask": upper_token_mask,
                "lower_token_mask": lower_token_mask,
                "active_graph_centers": graph_aux.get("active_graph_centers", 0),
                "current_graph_center": graph_aux.get("current_graph_center", current_center_idx),
                "g_shared_feature": g_shared_feature,
                "graph_context_source": (
                    "replay"
                    if current_center_idx > 0
                    else "not_used_task1"
                ),
            }
            return x, aux
        return x


build_sam_module.ImageEncoderViT = DualPromptImageEncoderViT
modeling_module.ImageEncoderViT = DualPromptImageEncoderViT


def build_dualprompt_image_encoder(args):
    encoder_configs = {
        "vit_b": {
            "embed_dim": 768,
            "depth": 12,
            "num_heads": 12,
            "global_attn_indexes": [2, 5, 8, 11],
        },
        "vit_l": {
            "embed_dim": 1024,
            "depth": 24,
            "num_heads": 16,
            "global_attn_indexes": [5, 11, 17, 23],
        },
        "vit_h": {
            "embed_dim": 1280,
            "depth": 32,
            "num_heads": 16,
            "global_attn_indexes": [7, 15, 23, 31],
        },
        "default": {
            "embed_dim": 1280,
            "depth": 32,
            "num_heads": 16,
            "global_attn_indexes": [7, 15, 23, 31],
        },
    }
    config = encoder_configs[args.model_type]
    return DualPromptImageEncoderViT(
        depth=config["depth"],
        embed_dim=config["embed_dim"],
        img_size=args.image_size,
        mlp_ratio=4,
        norm_layer=nn.LayerNorm,
        num_heads=config["num_heads"],
        patch_size=16,
        qkv_bias=True,
        use_rel_pos=True,
        global_attn_indexes=config["global_attn_indexes"],
        window_size=14,
        out_chans=256,
        adapter_train=args.encoder_adapter,
        num_centers=len(args.trainsets_order),
        g_prompt_length=args.g_prompt_length,
        e_prompt_length=args.e_prompt_length,
        e_prompt_pool_size=args.e_prompt_pool_size,
        e_prompt_top_k=args.e_prompt_top_k,
        e_prompt_slots_per_center=args.e_prompt_slots_per_center,
        e_prompt_batchwise=args.e_prompt_batchwise,
        g_prompt_layer_idx=args.g_prompt_layer_idx,
        e_prompt_layer_idx=args.e_prompt_layer_idx,
        hetero_gnn_layers=args.hetero_gnn_layers,
        imt_upper_band_height=args.imt_upper_band_height,
        imt_lower_band_height=args.imt_lower_band_height,
        imt_region_source=args.imt_region_source,
        imt_wrong_region_bias=args.imt_wrong_region_bias,
        imt_train_contour_jitter=args.imt_train_contour_jitter,
        imt_train_contour_morph=args.imt_train_contour_morph,
        imt_train_contour_column_drop=args.imt_train_contour_column_drop,
        imt_train_midline_prob=args.imt_train_midline_prob,
        enable_hpc=bool(args.enable_hpc),
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--work_dir", type=str, default="outputs/rpg_seed3407", help="work dir")
    parser.add_argument("--run_name", type=str, default="rpg", help="run model name")
    parser.add_argument("--epochs", type=int, default=50, help="number of epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="train batch size")
    parser.add_argument("--image_size", type=int, default=256, help="image_size")
    parser.add_argument("--mask_num", type=int, default=2, help="get mask number")
    parser.add_argument("--data_path", type=str, default="data", help="dataset root")
    parser.add_argument("--seed", type=int, default=42, help="global random seed")
    parser.add_argument(
        "--rfr_replay_batch_size",
        type=int,
        default=16,
        help="number of current samples used to synthesize each online RFR replay stream",
    )
    parser.add_argument("--replay_query_ema_decay", type=float, default=0.0, help="EMA decay for replay-derived upper-amplitude/lower-phase GNN context used at inference")
    parser.add_argument("--rfr_low_freq_ratio", type=float, default=0.25, help="low-frequency radius ratio used by prototype-guided RFR modulation")
    parser.add_argument("--rfr_amp_blend_strength", type=float, default=1.0, help="strength for pulling current upper-band amplitude toward the replay prototype; 1.0 preserves the original masked replacement")
    parser.add_argument("--rfr_phase_blend_beta", type=float, default=-1.0, help="fixed lower-band phase blend beta in [0, 1]; negative keeps the original random beta per replay batch")
    parser.add_argument("--metrics", nargs='+', default=['iou', 'dice', 'hd95', 'asd'], help="metrics")
    parser.add_argument("--cl_metric", type=str, default="dice", help="metric used to compute BWT and FWT")
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument("--lr", type=float, default=5e-5, help="learning rate")
    parser.add_argument('--min_lr', default=1e-5, type=float, help='minimum learning rate')
    parser.add_argument("--resume", type=str, default=None, help="load resume") 
    parser.add_argument("--start_task_idx", type=int, default=1, help="first continual task index to train; use 2 to reuse a trained task-1 checkpoint")
    parser.add_argument("--start_from_checkpoint", type=str, default=None, help="region-bound checkpoint used to initialize --start_task_idx when starting from task > 1; old prompt-pool checkpoints are incompatible")
    parser.add_argument("--model_type", type=str, default="vit_b", help="sam model_type")
    parser.add_argument("--sam_checkpoint", type=str, default="checkpoints/sam_vit_b_01ec64.pth", help="sam checkpoint")
    # parser.add_argument("--sam_checkpoint", type=str, default=None, help="sam checkpoint")
    parser.add_argument("--iter_point", type=int, default=8, help="point iterations")
    parser.add_argument('--lr_scheduler', type=str, default="MultiStepLR", help='lr scheduler, eg. MultiStepLR, CosineAnnealingLR')
    parser.add_argument('--freeze', type=str, default=["blocks", "patch_embed", "cls_token", "norm", "pos_embed"], help='freeze prarm')
    parser.add_argument("--point_list", type=list, default=[1], help="point_list")
    parser.add_argument("--multimask", type=bool, default=True, help="ouput multimask")
    parser.add_argument("--encoder_adapter", type=bool, default=False, help="use adapter")
    parser.add_argument("--use_amp", type=bool, default=False, help="use amp")
    
    # cl
    # parser.add_argument('--trainsets_order', default=['RUNMC-1', 'BMC-2', 'I2CVB-3', 'UCL-4', 'BIDMC-5', 'HK-6'], type=list, help="learning order") 
    parser.add_argument('--trainsets_order', nargs='+', default=['data1', 'data2', 'data3', 'data6', 'data5', 'data4'], help="learning order")
    parser.add_argument('--epoch_classifier', default=1, type=int)
    parser.add_argument('--cls_token_len', default=10, type=int, help="The length of cls token in the task classifier")
    # val
    parser.add_argument("--point_num", type=int, default=1, help="point num")
    parser.add_argument("--prompt_path", type=str, default=None, help="fix prompt path")
    parser.add_argument("--boxes_prompt", type=bool, default=False, help="use boxes prompt")
    parser.add_argument("--save_pred", type=bool, default=False, help="save reslut")
    parser.add_argument("--g_prompt_length", type=int, default=8, help="DualPrompt G-Prompt length; must be even for upper/lower invariant split")
    parser.add_argument("--g_prompt_layer_idx", nargs="+", type=int, default=[0, 1], help="layers that receive G-Prompt")
    parser.add_argument("--e_prompt_layer_idx", nargs="+", type=int, default=[2, 3, 4], help="layers that receive E-Prompt")
    parser.add_argument("--e_prompt_length", "--prompt_length", dest="e_prompt_length", type=int, default=10, help="DualPrompt E-Prompt length")
    parser.add_argument("--e_prompt_pool_size", "--prompt_pool_size", dest="e_prompt_pool_size", type=int, default=18, help="DualPrompt E-Prompt pool size")
    parser.add_argument("--e_prompt_top_k", "--prompt_top_k", dest="e_prompt_top_k", type=int, default=2, help="number of E-Prompts selected per sample")
    parser.add_argument("--e_prompt_slots_per_center", type=int, default=3, help="candidate E-Prompt slots assigned to each center before frequency-query Top-k selection")
    parser.add_argument("--e_prompt_batchwise", type=bool, default=False, help="retained for checkpoint/config compatibility; region-bound selection is always frequency-query driven per sample")
    parser.add_argument("--pull_constraint_coeff", type=float, default=0.1, help="weight for the top-k-normalized E-Prompt key-query pull constraint")
    parser.add_argument("--g_grad_replay_coeff", type=float, default=0.5, help="SRPO lambda_1: replay-gradient incorporation strength for compatible shared-prompt updates")
    parser.add_argument("--g_grad_min_cos", type=float, default=0.2, help="SRPO delta: cosine-compatibility threshold for replay-gradient incorporation")
    parser.add_argument("--g_grad_conflict_coeff", type=float, default=0.5, help="SRPO lambda_2: attenuation strength for conflicting shared-prompt gradients")
    parser.add_argument("--enable_rfr", type=int, choices=[0, 1], default=1, help="enable Region-Aware Frequency Replay streams")
    parser.add_argument("--enable_hpc", type=int, choices=[0, 1], default=1, help="enable Heterogeneity-guided Prompt Calibration GNN")
    parser.add_argument("--enable_gph", "--enable_srpo", "--enable_cpo", dest="enable_srpo", type=int, choices=[0, 1], default=1, help="enable Gradient-Aligned Prompt Harmonization (legacy name: SRPO)")
    parser.add_argument("--ggrad_vis_csv", type=str, default=None, help="optional CSV path used by plot_shared_prompt_gradient_mechanism.py")
    parser.add_argument("--ggrad_vis_interval", type=int, default=1, help="record one gradient-visualization row every N training batches")
    parser.add_argument("--analyze_rgpa_gradients", action="store_true", help="record and plot pre-regulation current/replay gradient agreement during the final site")
    parser.add_argument("--prefill_rfr_memory", action="store_true", help="rebuild historical prototypes from training data when restarting a later task")
    parser.add_argument("--rgpa_gradient_analysis_dir", type=str, default=None, help="output directory for RGPA gradient-agreement CSVs and figures")
    parser.add_argument("--hetero_gnn_layers", type=int, default=1, help="number of GNN layers for upper/lower heterogeneous prompt refinement")
    parser.add_argument("--imt_upper_band_height", type=int, default=48, help="pixels sampled upward from the upper IMT contour for upper-amplitude prompt matching")
    parser.add_argument("--imt_lower_band_height", type=int, default=48, help="pixels sampled downward from the lower IMT contour for lower-phase prompt matching")
    parser.add_argument("--imt_wrong_region_bias", type=float, default=-2.0, help="finite attention-logit penalty for a prompt used outside its IMT region; values <= -1e4 recover hard masking")
    parser.add_argument("--imt_train_contour_jitter", type=int, default=8, help="maximum vertical pixel shift applied to GT contours during training")
    parser.add_argument("--imt_train_contour_morph", type=int, default=5, help="maximum odd dilation/erosion kernel used to imitate coarse contour errors during training")
    parser.add_argument("--imt_train_contour_column_drop", type=float, default=0.1, help="probability of dropping an IMT contour column during training")
    parser.add_argument("--imt_train_midline_prob", type=float, default=0.25, help="probability of hiding GT contours during training to learn the first-pass midline coarse segmentation")
    parser.add_argument(
        "--imt_region_source",
        choices=["label", "coarse", "auto", "midline"],
        default="coarse",
        help=(
            "source of the IMT walls: label uses GT masks in train/eval (oracle); "
            "coarse/auto use GT in training and a first-pass predicted mask in "
            "evaluation; midline never uses masks"
        ),
    )
    parser.add_argument(
        "--imt_coarse_threshold",
        type=float,
        default=0.0,
        help="logit threshold used to binarize the first-pass coarse IMT prediction",
    )
    parser.add_argument(
        "--imt_coarse_smooth_kernel",
        type=int,
        default=5,
        help="odd morphological closing kernel for the coarse IMT routing mask; 1 disables smoothing",
    )
    args = parser.parse_args(argv)
    if args.resume is not None:
        args.sam_checkpoint = None
    if not 0.0 <= args.replay_query_ema_decay < 1.0:
        raise ValueError("--replay_query_ema_decay must be in [0, 1).")
    if args.rfr_replay_batch_size <= 0:
        raise ValueError("--rfr_replay_batch_size must be positive.")
    if not 0.0 < args.rfr_low_freq_ratio <= 0.5:
        raise ValueError("--rfr_low_freq_ratio must be in (0, 0.5].")
    if args.rfr_amp_blend_strength < 0.0:
        raise ValueError("--rfr_amp_blend_strength must be non-negative.")
    if args.rfr_phase_blend_beta > 1.0:
        raise ValueError("--rfr_phase_blend_beta must be <= 1.0, or negative to use random beta.")
    if args.ggrad_vis_interval <= 0:
        raise ValueError("--ggrad_vis_interval must be positive.")
    return args



def to_device(batch_input, device):
    device_input = {}
    for key, value in batch_input.items():
        if value is not None:
            if key=='image' or key=='label':
                device_input[key] = value.float().to(device)
            elif type(value) is list or type(value) is torch.Size:
                 device_input[key] = value
            else:
                device_input[key] = value.to(device)
        else:
            device_input[key] = value
    return device_input

def set_seed(seed=42):
    import os
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def build_dataloader_generator(seed=42):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def load_replay_context_checkpoint(model, checkpoint_path, device):
    state_dict = torch.load(checkpoint_path, map_location=device)
    incompatible = model.load_state_dict(state_dict, strict=False)
    allowed_missing = {
        "image_encoder.replay_upper_query_ema",
        "image_encoder.replay_lower_query_ema",
        "image_encoder.replay_query_ema_initialized",
    }
    unexpected_missing = [
        key for key in incompatible.missing_keys
        if key not in allowed_missing
    ]
    if unexpected_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            "Checkpoint is incompatible with replay-context model: "
            f"missing={unexpected_missing}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    if incompatible.missing_keys:
        print(
            "Checkpoint has no replay-query EMA buffers; they will be "
            "initialized from the first replay batches."
        )


def metrics_list_to_dict(args, metrics_list):
    return {args.metrics[i]: float(metrics_list[i]) for i in range(len(metrics_list))}


def task_name_from_idx(args, task_idx):
    return args.trainsets_order[task_idx - 1]


def build_current_training_source(args, dataset_name):
    return {
        "path": os.path.join(args.data_path, dataset_name),
        "sample_type": "current",
        "source_center": dataset_name,
    }


def compute_dualprompt_pull_constraint(args, prompt_aux):
    if not prompt_aux:
        return torch.tensor(0.0, device=args.device), 0.0
    if "reduce_sim" in prompt_aux:
        reduce_sim = prompt_aux["reduce_sim"]
    else:
        upper_sim = prompt_aux.get("upper_reduce_sim", torch.tensor(0.0, device=args.device))
        lower_sim = prompt_aux.get("lower_reduce_sim", torch.tensor(0.0, device=args.device))
        reduce_sim = 0.5 * (upper_sim + lower_sim)
    pull_loss = -reduce_sim / max(int(args.e_prompt_top_k), 1)
    return pull_loss, float(pull_loss.item())


def grad_norm_by_name(model, name_part):
    total = 0.0
    for name, param in model.named_parameters():
        if name_part not in name or param.grad is None:
            continue
        total += float(param.grad.detach().norm().item())
    return total


def named_g_prompt_params(model, prompt_part):
    name_part = f"image_encoder.prompt.{prompt_part}_g_prompt"
    return [
        (name, param)
        for name, param in model.named_parameters()
        if name_part in name and param.requires_grad
    ]


def flatten_grads(grads, params):
    if len(params) == 0:
        return None
    chunks = []
    for grad, param in zip(grads, params):
        if grad is None:
            chunks.append(torch.zeros_like(param, memory_format=torch.preserve_format).reshape(-1))
        else:
            chunks.append(grad.detach().reshape(-1))
    if len(chunks) == 0:
        return None
    return torch.cat(chunks)


def set_flat_grads(params, flat_grad):
    if flat_grad is None:
        return
    offset = 0
    for param in params:
        numel = param.numel()
        grad = flat_grad[offset : offset + numel].view_as(param).to(device=param.device, dtype=param.dtype)
        if param.grad is None:
            param.grad = grad.clone()
        else:
            param.grad.copy_(grad)
        offset += numel


def cosine_between_grads(a, b):
    if a is None or b is None:
        return 0.0
    denom = a.norm() * b.norm()
    if float(denom.item()) <= 1e-12:
        return 0.0
    return float(torch.dot(a, b).div(denom).clamp(-1.0, 1.0).item())


def compute_gradient_cosine(current_grad, replay_grad, eps=1e-12):
    if current_grad is None or replay_grad is None:
        return 0.0, 0
    denom = current_grad.norm() * replay_grad.norm() + eps
    cosine = torch.dot(current_grad, replay_grad).div(denom).clamp(-1.0, 1.0)
    return float(cosine.item()), 1


def selectively_regulated_prompt_grad(current_grad, replay_grad, lambda_1, delta, lambda_2):
    """Apply SRPO's three-way regulation to a shared-prompt gradient."""
    if current_grad is None:
        return None, 0.0, 0.0
    cos_value = cosine_between_grads(current_grad, replay_grad)
    if replay_grad is None or lambda_1 <= 0:
        return current_grad, cos_value, 0.0
    if cos_value > delta:
        return current_grad + lambda_1 * cos_value * replay_grad, cos_value, cos_value
    if cos_value < 0.0 and lambda_2 > 0:
        conflict_weight = abs(cos_value)
        keep_ratio = max(0.0, 1.0 - lambda_2 * conflict_weight)
        return keep_ratio * current_grad, cos_value, -conflict_weight
    return current_grad, cos_value, 0.0


def project_gradient_trajectory(current_grad, replay_grad, final_grad, replay_coeff):
    if current_grad is None or replay_grad is None or final_grad is None:
        return None
    norm = current_grad.norm()
    if norm.item() <= 1e-12 or replay_grad.norm().item() <= 1e-12:
        return None
    e1 = current_grad / norm
    orth = replay_grad - torch.dot(replay_grad, e1) * e1
    e2 = orth / orth.norm() if orth.norm().item() > 1e-12 else torch.zeros_like(e1)
    vectors = {
        "current": current_grad,
        "replay": replay_grad,
        "naive_replay": current_grad + replay_coeff * replay_grad,
        "cpo": final_grad,
    }
    return {
        name: (float((torch.dot(vector, e1) / (norm + 1e-12)).item()),
               float((torch.dot(vector, e2) / (norm + 1e-12)).item()))
        for name, vector in vectors.items()
    }


def flat_grad_norm(grad):
    if grad is None:
        return 0.0
    return float(grad.norm().item())


def batch_indices_by_type(sample_types, target_type, device):
    if sample_types is None:
        return None
    indices = [idx for idx, sample_type in enumerate(sample_types) if sample_type == target_type]
    if len(indices) == 0:
        return None
    return torch.tensor(indices, device=device, dtype=torch.long)


def expanded_mask_indices(indices, mask_num, device):
    expanded = []
    for idx in indices.detach().cpu().tolist():
        expanded.extend(range(idx * mask_num, (idx + 1) * mask_num))
    if len(expanded) == 0:
        return None
    return torch.tensor(expanded, device=device, dtype=torch.long)


def subset_batched_input(batched_input, indices, mask_num):
    subset = {}
    batch_size = batched_input["image"].shape[0]
    cpu_indices = indices.detach().cpu().tolist()
    mask_indices = expanded_mask_indices(indices, mask_num, indices.device)
    for key, value in batched_input.items():
        if torch.is_tensor(value) and value.shape[0] == batch_size:
            subset[key] = value.index_select(0, indices)
        elif (
            torch.is_tensor(value)
            and mask_indices is not None
            and value.shape[0] == batch_size * mask_num
        ):
            subset[key] = value.index_select(0, mask_indices)
        elif isinstance(value, list) and len(value) == batch_size:
            subset[key] = [value[idx] for idx in cpu_indices]
        else:
            subset[key] = value
    return subset


def sample_online_rfr_input(batched_input, replay_batch_size, mask_num):
    current_batch_size = int(batched_input["image"].shape[0])
    target_batch_size = min(current_batch_size, int(replay_batch_size))
    if target_batch_size == current_batch_size:
        return batched_input
    indices = torch.randperm(
        current_batch_size,
        device=batched_input["image"].device,
    )[:target_batch_size]
    return subset_batched_input(
        batched_input,
        indices,
        mask_num=mask_num,
    )


def forward_subset_loss(
    args,
    model,
    batched_input,
    criterion,
    task_idx,
    indices,
    graph_upper_query=None,
    graph_lower_query=None,
):
    subset_input = subset_batched_input(batched_input, indices, args.mask_num)
    labels = subset_input["label"]
    image_embeddings, prompt_aux = model.image_encoder(
        subset_input["image"],
        task_idx,
        train=True,
        return_aux=True,
        labels=labels,
        sample_types=subset_input.get("sample_type", None),
        graph_upper_query=graph_upper_query,
        graph_lower_query=graph_lower_query,
    )

    batch_size = image_embeddings.shape[0]
    image_embeddings_repeat = []
    for i in range(batch_size):
        image_embeddings_repeat.append(image_embeddings[i].repeat(args.mask_num, 1, 1, 1))
    image_embeddings = torch.cat(image_embeddings_repeat, dim=0)

    masks, _, iou_predictions = prompt_and_decoder(
        args,
        subset_input,
        model,
        image_embeddings,
        decoder_iter=False,
    )
    seg_loss = criterion(masks, labels.float(), iou_predictions)
    pull_loss, _ = compute_dualprompt_pull_constraint(args, prompt_aux)
    return seg_loss + args.pull_constraint_coeff * pull_loss


def compute_flat_g_prompt_grad(
    args,
    model,
    batched_input,
    criterion,
    task_idx,
    indices,
    prompt_part,
    graph_upper_query=None,
    graph_lower_query=None,
):
    if indices is None or int(indices.numel()) == 0:
        return None
    named_params = named_g_prompt_params(model, prompt_part)
    params = [param for _, param in named_params]
    if len(params) == 0:
        return None
    loss = forward_subset_loss(
        args,
        model,
        batched_input,
        criterion,
        task_idx,
        indices,
        graph_upper_query=graph_upper_query,
        graph_lower_query=graph_lower_query,
    )
    grads = torch.autograd.grad(loss, params, retain_graph=False, allow_unused=True)
    return flatten_grads(grads, params)


def apply_srpo_g_prompt_gradients(
    args,
    model,
    current_input,
    upper_replay_input,
    lower_replay_input,
    criterion,
    task_idx,
    graph_upper_query,
    graph_lower_query,
):
    stats = {
        "upper_cos": 0.0,
        "lower_cos": 0.0,
        "upper_weight": 0.0,
        "lower_weight": 0.0,
        "upper_active": 0,
        "lower_active": 0,
        "upper_current_norm": 0.0,
        "lower_current_norm": 0.0,
        "upper_replay_norm": 0.0,
        "lower_replay_norm": 0.0,
        "upper_final_norm": 0.0,
        "lower_final_norm": 0.0,
        "upper_valid": 0,
        "lower_valid": 0,
        "applied": 0,
    }
    if task_idx == 1 or args.g_grad_replay_coeff <= 0 or not bool(args.enable_srpo):
        return stats

    if upper_replay_input is None or lower_replay_input is None:
        return stats

    device = current_input["image"].device
    current_indices = torch.arange(
        current_input["image"].shape[0],
        device=device,
    )
    upper_indices = torch.arange(
        upper_replay_input["image"].shape[0],
        device=device,
    )
    lower_indices = torch.arange(
        lower_replay_input["image"].shape[0],
        device=device,
    )
    detached_upper_query = graph_upper_query.detach()
    detached_lower_query = graph_lower_query.detach()

    upper_params = [param for _, param in named_g_prompt_params(model, "upper")]
    lower_params = [param for _, param in named_g_prompt_params(model, "lower")]

    upper_current = compute_flat_g_prompt_grad(
        args,
        model,
        current_input,
        criterion,
        task_idx,
        current_indices,
        "upper",
        detached_upper_query,
        detached_lower_query,
    )
    lower_current = compute_flat_g_prompt_grad(
        args,
        model,
        current_input,
        criterion,
        task_idx,
        current_indices,
        "lower",
        detached_upper_query,
        detached_lower_query,
    )
    upper_replay = compute_flat_g_prompt_grad(
        args,
        model,
        upper_replay_input,
        criterion,
        task_idx,
        upper_indices,
        "upper",
        detached_upper_query,
        detached_lower_query,
    )
    lower_replay = compute_flat_g_prompt_grad(
        args,
        model,
        lower_replay_input,
        criterion,
        task_idx,
        lower_indices,
        "lower",
        detached_upper_query,
        detached_lower_query,
    )

    upper_pre_cos, upper_valid = compute_gradient_cosine(upper_current, upper_replay)
    lower_pre_cos, lower_valid = compute_gradient_cosine(lower_current, lower_replay)

    upper_final, upper_cos, upper_weight = selectively_regulated_prompt_grad(
        upper_current,
        upper_replay,
        args.g_grad_replay_coeff,
        args.g_grad_min_cos,
        args.g_grad_conflict_coeff,
    )
    lower_final, lower_cos, lower_weight = selectively_regulated_prompt_grad(
        lower_current,
        lower_replay,
        args.g_grad_replay_coeff,
        args.g_grad_min_cos,
        args.g_grad_conflict_coeff,
    )

    set_flat_grads(upper_params, upper_final)
    set_flat_grads(lower_params, lower_final)

    stats["upper_cos"] = upper_pre_cos
    stats["lower_cos"] = lower_pre_cos
    stats["upper_weight"] = upper_weight
    stats["lower_weight"] = lower_weight
    stats["upper_active"] = int(upper_weight > 0.0)
    stats["lower_active"] = int(lower_weight > 0.0)
    stats["upper_current_norm"] = flat_grad_norm(upper_current)
    stats["lower_current_norm"] = flat_grad_norm(lower_current)
    stats["upper_replay_norm"] = flat_grad_norm(upper_replay)
    stats["lower_replay_norm"] = flat_grad_norm(lower_replay)
    stats["upper_final_norm"] = flat_grad_norm(upper_final)
    stats["lower_final_norm"] = flat_grad_norm(lower_final)
    stats["upper_valid"] = upper_valid
    stats["lower_valid"] = lower_valid
    if args.analyze_rgpa_gradients and task_idx == len(args.trainsets_order):
        stats["gradient_trajectories"] = {
            "upper": project_gradient_trajectory(upper_current, upper_replay, upper_final, args.g_grad_replay_coeff),
            "lower": project_gradient_trajectory(lower_current, lower_replay, lower_final, args.g_grad_replay_coeff),
        }
    stats["applied"] = int(upper_final is not None or lower_final is not None)
    return stats


GGRAD_VIS_FIELDNAMES = [
    "center",
    "global_step",
    "task_idx",
    "epoch",
    "batch",
    "task_step",
    "epoch_progress",
    "threshold",
    "upper_cos",
    "lower_cos",
    "upper_inner_product",
    "lower_inner_product",
    "upper_weight",
    "lower_weight",
    "upper_active",
    "lower_active",
    "upper_cumulative_activation",
    "lower_cumulative_activation",
    "upper_cumulative_conflict",
    "lower_cumulative_conflict",
    "upper_current_norm",
    "lower_current_norm",
    "upper_replay_norm",
    "lower_replay_norm",
    "upper_final_norm",
    "lower_final_norm",
]


def maybe_write_ggrad_visualization_row(
    args,
    task_idx,
    epoch,
    batch,
    batches_per_epoch,
    ggrad_stats,
):
    if args.ggrad_vis_csv is None:
        return
    if task_idx == 1:
        return
    if batch % args.ggrad_vis_interval != 0:
        return

    if not hasattr(args, "_ggrad_vis_global_step"):
        args._ggrad_vis_global_step = 0
    if not hasattr(args, "_ggrad_vis_task_state"):
        args._ggrad_vis_task_state = {}
    args._ggrad_vis_global_step += 1
    if task_idx not in args._ggrad_vis_task_state:
        args._ggrad_vis_task_state[task_idx] = {
            "steps": 0,
            "upper_active": 0,
            "lower_active": 0,
            "upper_conflict": 0,
            "lower_conflict": 0,
        }
    state = args._ggrad_vis_task_state[task_idx]
    state["steps"] += 1
    state["upper_active"] += int(ggrad_stats["upper_active"])
    state["lower_active"] += int(ggrad_stats["lower_active"])
    state["upper_conflict"] += int(ggrad_stats["upper_cos"] < 0.0)
    state["lower_conflict"] += int(ggrad_stats["lower_cos"] < 0.0)

    csv_path = args.ggrad_vis_csv
    csv_dir = os.path.dirname(csv_path)
    if csv_dir:
        os.makedirs(csv_dir, exist_ok=True)

    write_header = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
    upper_inner = (
        ggrad_stats["upper_cos"]
        * ggrad_stats["upper_current_norm"]
        * ggrad_stats["upper_replay_norm"]
    )
    lower_inner = (
        ggrad_stats["lower_cos"]
        * ggrad_stats["lower_current_norm"]
        * ggrad_stats["lower_replay_norm"]
    )
    row = {
        "center": task_name_from_idx(args, task_idx),
        "global_step": args._ggrad_vis_global_step,
        "task_idx": task_idx,
        "epoch": epoch + 1,
        "batch": batch + 1,
        "task_step": state["steps"],
        "epoch_progress": epoch + float(batch + 1) / float(max(batches_per_epoch, 1)),
        "threshold": args.g_grad_min_cos,
        "upper_cos": ggrad_stats["upper_cos"],
        "lower_cos": ggrad_stats["lower_cos"],
        "upper_inner_product": upper_inner,
        "lower_inner_product": lower_inner,
        "upper_weight": ggrad_stats["upper_weight"],
        "lower_weight": ggrad_stats["lower_weight"],
        "upper_active": ggrad_stats["upper_active"],
        "lower_active": ggrad_stats["lower_active"],
        "upper_cumulative_activation": state["upper_active"] / state["steps"],
        "lower_cumulative_activation": state["lower_active"] / state["steps"],
        "upper_cumulative_conflict": state["upper_conflict"] / state["steps"],
        "lower_cumulative_conflict": state["lower_conflict"] / state["steps"],
        "upper_current_norm": ggrad_stats["upper_current_norm"],
        "lower_current_norm": ggrad_stats["lower_current_norm"],
        "upper_replay_norm": ggrad_stats["upper_replay_norm"],
        "lower_replay_norm": ggrad_stats["lower_replay_norm"],
        "upper_final_norm": ggrad_stats["upper_final_norm"],
        "lower_final_norm": ggrad_stats["lower_final_norm"],
    }
    with open(csv_path, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=GGRAD_VIS_FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


class RGPAGradientAgreementAnalyzer:
    RAW_FIELDNAMES = [
        "global_step",
        "task_idx",
        "center",
        "epoch",
        "iteration",
        "task_step",
        "delta",
        "rho_upper",
        "rho_lower",
        "upper_valid",
        "lower_valid",
    ]
    EPOCH_FIELDNAMES = [
        "task_idx",
        "center",
        "epoch",
        "delta",
        "upper_mean_cosine",
        "lower_mean_cosine",
        "upper_update_count",
        "lower_update_count",
    ]
    STATS_FIELDNAMES = [
        "region",
        "delta",
        "update_count",
        "ratio_rho_gt_delta",
        "ratio_rho_lt_0",
        "mean_cosine",
        "std_cosine",
    ]

    def __init__(self, output_dir, delta, final_task_idx):
        self.output_dir = os.path.abspath(output_dir)
        self.delta = float(delta)
        self.final_task_idx = int(final_task_idx)
        self.global_step = 0
        self.task_step = 0
        self.records = []
        os.makedirs(self.output_dir, exist_ok=True)
        self.raw_csv = os.path.join(self.output_dir, "rgpa_gradient_cosine_raw.csv")
        self.epoch_csv = os.path.join(self.output_dir, "rgpa_gradient_cosine_epoch.csv")
        self.stats_csv = os.path.join(self.output_dir, "rgpa_gradient_cosine_stats.csv")
        self.png_path = os.path.join(self.output_dir, "rgpa_gradient_cosine.png")
        self.pdf_path = os.path.join(self.output_dir, "rgpa_gradient_cosine.pdf")
        self.trajectory_csv = os.path.join(self.output_dir, "cpo_gradient_trajectory_projection.csv")
        self.trajectory_fields = [
            "global_step", "task_idx", "center", "epoch", "iteration", "task_step",
            "region", "beta", "decision", "vector", "x", "y",
        ]
        with open(self.trajectory_csv, "w", newline="", encoding="utf-8") as file:
            csv.DictWriter(file, fieldnames=self.trajectory_fields).writeheader()
        with open(self.raw_csv, "w", newline="", encoding="utf-8") as file:
            csv.DictWriter(file, fieldnames=self.RAW_FIELDNAMES).writeheader()

    def record(self, task_idx, center, epoch, batch, stats):
        if int(task_idx) != self.final_task_idx:
            return
        if not stats.get("upper_valid", 0) and not stats.get("lower_valid", 0):
            return
        self.global_step += 1
        self.task_step += 1
        row = {
            "global_step": self.global_step,
            "task_idx": int(task_idx),
            "center": center,
            "epoch": int(epoch) + 1,
            "iteration": int(batch) + 1,
            "task_step": self.task_step,
            "delta": self.delta,
            "rho_upper": float(stats["upper_cos"]),
            "rho_lower": float(stats["lower_cos"]),
            "upper_valid": int(stats.get("upper_valid", 0)),
            "lower_valid": int(stats.get("lower_valid", 0)),
        }
        self.records.append(row)
        with open(self.raw_csv, "a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=self.RAW_FIELDNAMES)
            writer.writerow(row)

        with open(self.trajectory_csv, "a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=self.trajectory_fields)
            for region, coords in stats.get("gradient_trajectories", {}).items():
                if coords is None:
                    continue
                beta = float(stats[f"{region}_cos"])
                decision = "enhance" if beta > self.delta else "attenuate" if beta < 0 else "retain"
                for vector, (x, y) in coords.items():
                    writer.writerow({
                        **{key: row[key] for key in self.trajectory_fields[:6]},
                        "region": region, "beta": beta, "decision": decision,
                        "vector": vector, "x": x, "y": y,
                    })

    def _region_values(self, region):
        value_key = f"rho_{region}"
        valid_key = f"{region}_valid"
        return np.asarray(
            [row[value_key] for row in self.records if int(row[valid_key]) == 1],
            dtype=np.float64,
        )

    def epoch_rows(self):
        epoch_to_rows = {}
        for row in self.records:
            epoch_to_rows.setdefault(row["epoch"], []).append(row)
        rows = []
        for epoch in sorted(epoch_to_rows):
            selected = epoch_to_rows[epoch]
            upper = np.asarray(
                [row["rho_upper"] for row in selected if int(row["upper_valid"]) == 1],
                dtype=np.float64,
            )
            lower = np.asarray(
                [row["rho_lower"] for row in selected if int(row["lower_valid"]) == 1],
                dtype=np.float64,
            )
            rows.append(
                {
                    "task_idx": selected[0]["task_idx"],
                    "center": selected[0]["center"],
                    "epoch": epoch,
                    "delta": self.delta,
                    "upper_mean_cosine": float(upper.mean()) if upper.size else 0.0,
                    "lower_mean_cosine": float(lower.mean()) if lower.size else 0.0,
                    "upper_update_count": int(upper.size),
                    "lower_update_count": int(lower.size),
                }
            )
        return rows

    def stats_rows(self):
        rows = []
        for region in ("upper", "lower"):
            values = self._region_values(region)
            if values.size:
                rows.append(
                    {
                        "region": region,
                        "delta": self.delta,
                        "update_count": int(values.size),
                        "ratio_rho_gt_delta": float((values > self.delta).mean()),
                        "ratio_rho_lt_0": float((values < 0.0).mean()),
                        "mean_cosine": float(values.mean()),
                        "std_cosine": float(values.std(ddof=0)),
                    }
                )
            else:
                rows.append(
                    {
                        "region": region,
                        "delta": self.delta,
                        "update_count": 0,
                        "ratio_rho_gt_delta": 0.0,
                        "ratio_rho_lt_0": 0.0,
                        "mean_cosine": 0.0,
                        "std_cosine": 0.0,
                    }
                )
        return rows

    def finalize(self):
        epoch_rows = self.epoch_rows()
        with open(self.epoch_csv, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=self.EPOCH_FIELDNAMES)
            writer.writeheader()
            writer.writerows(epoch_rows)

        with open(self.stats_csv, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=self.STATS_FIELDNAMES)
            writer.writeheader()
            writer.writerows(self.stats_rows())

        if epoch_rows:
            self.plot(epoch_rows)

    def plot(self, epoch_rows):
        import matplotlib.pyplot as plt

        epochs = np.asarray([row["epoch"] for row in epoch_rows], dtype=np.float64)
        upper = np.asarray([row["upper_mean_cosine"] for row in epoch_rows], dtype=np.float64)
        lower = np.asarray([row["lower_mean_cosine"] for row in epoch_rows], dtype=np.float64)

        plt.rcParams.update(
            {
                "font.family": "Arial",
                "font.size": 10,
                "axes.labelsize": 10,
                "axes.titlesize": 11,
                "legend.fontsize": 9,
                "xtick.labelsize": 9,
                "ytick.labelsize": 9,
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
            }
        )
        figure, axis = plt.subplots(figsize=(3.5, 2.6), constrained_layout=True)
        axis.plot(epochs, upper, color="#548235", marker="o", linewidth=1.6, markersize=3.2, label="Upper G-Prompt")
        axis.plot(epochs, lower, color="#2E75B6", marker="s", linewidth=1.6, markersize=3.2, label="Lower G-Prompt")
        axis.axhline(0.0, color="#4D4D4D", linestyle="--", linewidth=1.0)
        axis.axhline(self.delta, color="#7A7A7A", linestyle="--", linewidth=1.0)
        axis.set_xlabel("Training Epoch")
        axis.set_ylabel("Gradient Cosine Similarity")
        axis.set_title("Current-Replay Gradient Agreement During Site F Training")
        axis.set_ylim(-1.0, 1.0)
        axis.grid(axis="y", color="#D9D9D9", linewidth=0.6)
        axis.legend(frameon=False, loc="best")
        for spine in axis.spines.values():
            spine.set_linewidth(0.8)
        axis.tick_params(width=0.8, length=3)
        figure.savefig(self.png_path, dpi=600, bbox_inches="tight")
        figure.savefig(self.pdf_path, bbox_inches="tight")
        plt.close(figure)


def compute_cl_metrics(r_matrix, metric_name):
    task_indices = sorted(r_matrix.keys())
    n = len(task_indices)
    if n <= 1:
        return None

    bwt_sum = 0.0
    bwt_count = 0
    for i in task_indices:
        for j in task_indices:
            if j >= i:
                continue
            delta = r_matrix[i][j][metric_name] - r_matrix[j][j][metric_name]
            bwt_sum += delta
            bwt_count += 1

    fwt_sum = 0.0
    fwt_count = 0
    for i in task_indices:
        for j in task_indices:
            if j <= i:
                continue
            fwt_sum += r_matrix[i][j][metric_name]
            fwt_count += 1

    bwt = bwt_sum / bwt_count if bwt_count > 0 else None
    result = {
        "BWT": bwt,
        "FWT": fwt_sum / fwt_count if fwt_count > 0 else None,
    }
    if metric_name not in ("hd95", "asd") and bwt is not None:
        result["REM"] = 1.0 - abs(min(bwt, 0.0))
        result["BWT+"] = max(bwt, 0.0)
    return result


def log_cl_matrix(args, loggers, r_matrix, metric_name):
    task_indices = sorted(r_matrix.keys())
    header = "R matrix ({})\t{}".format(
        metric_name,
        "\t".join([f"test_task_{task_idx}({task_name_from_idx(args, task_idx)})" for task_idx in task_indices]),
    )
    print(header)
    if loggers is not None:
        loggers.info(header)

    for train_task_idx in task_indices:
        row_values = []
        for test_task_idx in task_indices:
            value = r_matrix[train_task_idx][test_task_idx][metric_name]
            row_values.append(f"{value:.4f}")
        row = f"after_task_{train_task_idx}({task_name_from_idx(args, train_task_idx)})\t" + "\t".join(row_values)
        print(row)
        if loggers is not None:
            loggers.info(row)


def prompt_and_decoder(args, batched_input, model, image_embeddings, decoder_iter = False):
    batch_size = image_embeddings.shape[0]
    prompt_embed_dim = model.mask_decoder.transformer_dim
    image_pe = model.prompt_encoder.get_dense_pe()
    pe_h, pe_w = image_pe.shape[-2], image_pe.shape[-1]

    sparse_embeddings = torch.zeros(
        (batch_size, 0, prompt_embed_dim),
        device=image_embeddings.device,
        dtype=image_embeddings.dtype,
    )
    dense_embeddings = torch.zeros(
        (batch_size, prompt_embed_dim, pe_h, pe_w),
        device=image_embeddings.device,
        dtype=image_embeddings.dtype,
    )
    low_res_masks, iou_predictions = model.mask_decoder(
        image_embeddings = image_embeddings,
        image_pe = image_pe,
        sparse_prompt_embeddings=sparse_embeddings,
        dense_prompt_embeddings=dense_embeddings,
        multimask_output=args.multimask,
    )
  
    if args.multimask:
        max_values, max_indexs = torch.max(iou_predictions, dim=1)
        max_values = max_values.unsqueeze(1)
        iou_predictions = max_values
        low_res = []
        for i, idx in enumerate(max_indexs):
            low_res.append(low_res_masks[i:i+1, idx])
        low_res_masks = torch.stack(low_res, 0)

    masks = F.interpolate(low_res_masks,(args.image_size, args.image_size), mode="bilinear", align_corners=False,)
    return masks, low_res_masks, iou_predictions


def build_coarse_imt_routing_mask(args, model, batched_input, task_idx):
    coarse_embeddings = model.image_encoder(
        batched_input["image"],
        task_idx,
        train=False,
        labels=None,
        sample_types=None,
    )
    coarse_masks, _, _ = prompt_and_decoder(
        args,
        batched_input,
        model,
        coarse_embeddings,
        decoder_iter=False,
    )
    coarse_binary = (
        coarse_masks > args.imt_coarse_threshold
    ).to(dtype=coarse_masks.dtype)

    kernel_size = max(1, int(args.imt_coarse_smooth_kernel))
    if kernel_size % 2 == 0:
        kernel_size += 1
    if kernel_size > 1:
        padding = kernel_size // 2
        dilated = F.max_pool2d(
            coarse_binary,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
        )
        coarse_binary = -F.max_pool2d(
            -dilated,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
        )
    return coarse_binary.detach()


def prepare_training_batch(batched_input, args):
    batched_input = stack_dict_batched(batched_input)
    batched_input = to_device(batched_input, args.device)
    batched_input["boxes"] = None
    batched_input["mask_inputs"] = None
    batched_input["point_coords"] = None
    batched_input["point_labels"] = None
    return batched_input


def clone_training_input_with_image(batched_input, image, sample_type):
    cloned = {}
    for key, value in batched_input.items():
        if torch.is_tensor(value):
            cloned[key] = value.detach().clone()
        elif isinstance(value, list):
            cloned[key] = list(value)
        else:
            cloned[key] = value
    cloned["image"] = image.detach()
    batch_size = image.shape[0]
    cloned["sample_type"] = [sample_type] * batch_size
    cloned["source_center"] = ["prototype_memory"] * batch_size
    return cloned


def next_cycled_batch(loader, iterator):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def build_replay_graph_queries(
    args,
    model,
    upper_replay_input,
    lower_replay_input,
):
    freq_query = model.image_encoder.prompt["freq_query"]
    upper_queries, _, _, _ = freq_query(
        upper_replay_input["image"],
        labels=upper_replay_input["label"],
        train=True,
    )
    _, lower_queries, _, _ = freq_query(
        lower_replay_input["image"],
        labels=lower_replay_input["label"],
        train=True,
    )
    graph_upper_query = upper_queries.mean(dim=0, keepdim=True)
    graph_lower_query = lower_queries.mean(dim=0, keepdim=True)
    model.image_encoder.update_replay_query_ema(
        graph_upper_query,
        graph_lower_query,
        args.replay_query_ema_decay,
    )
    return graph_upper_query, graph_lower_query


def train_one_epoch(
    args,
    model,
    optimizer,
    train_loader,
    epoch,
    criterion,
    task_idx,
    dataset_name,
    rfr_memory=None,
    rgpa_analyzer=None,
):
    train_loader = tqdm(train_loader)
    train_losses = []
    train_iter_metrics = [0] * len(args.metrics)
    
      
    for batch, batched_input in enumerate(train_loader):
        batched_input = prepare_training_batch(batched_input, args)
        upper_replay_input = None
        lower_replay_input = None
        graph_upper_query = None
        graph_lower_query = None
        freq_query = model.image_encoder.prompt["freq_query"]
        if rfr_memory is not None and bool(args.enable_rfr) and epoch == 0:
            rfr_memory.update_current(
                freq_query,
                batched_input["image"],
                batched_input["label"],
            )
        if (
            task_idx > 1
            and bool(args.enable_rfr)
            and rfr_memory is not None
            and len(rfr_memory) > 0
        ):
            replay_source_input = sample_online_rfr_input(
                batched_input,
                args.rfr_replay_batch_size,
                args.mask_num,
            )
            (
                upper_replay_input,
                lower_replay_input,
                graph_upper_query,
                graph_lower_query,
            ) = rfr_memory.build_replay_inputs(
                args,
                freq_query,
                replay_source_input,
            )
            if upper_replay_input is not None and lower_replay_input is not None:
                model.image_encoder.update_replay_query_ema(
                    graph_upper_query,
                    graph_lower_query,
                    args.replay_query_ema_decay,
                )
        flag = "no prompt"


#        for n, value in model.image_encoder.named_parameters():
#            if "Adapter" in n:
#                value.requires_grad = True
#            else:
#                value.requires_grad = False

        labels = batched_input["label"]
        #print(batched_input["image"].shape)
        image_embeddings, prompt_aux = model.image_encoder(
            batched_input["image"],
            task_idx,
            train=True,
            return_aux=True,
            labels=labels,
            sample_types=batched_input.get("sample_type", None),
            graph_upper_query=graph_upper_query,
            graph_lower_query=graph_lower_query,
        )


        
        B, _, _ = image_embeddings.shape
        image_embeddings_repeat = []
        for i in range(B):
            image_embed = image_embeddings[i]
            image_embed = image_embed.repeat(args.mask_num, 1, 1, 1)
            image_embeddings_repeat.append(image_embed)
        image_embeddings = torch.cat(image_embeddings_repeat, dim=0)
        
        masks, low_res_masks, iou_predictions = prompt_and_decoder(
            args, batched_input, model, image_embeddings, decoder_iter=False
        )
        
      
        
        seg_loss = criterion(masks, labels.float(), iou_predictions)
        pull_loss, pull_loss_item = compute_dualprompt_pull_constraint(args, prompt_aux)
        loss = seg_loss + args.pull_constraint_coeff * pull_loss
        loss.backward(retain_graph=False)
        ggrad_stats = apply_srpo_g_prompt_gradients(
            args,
            model,
            batched_input,
            upper_replay_input,
            lower_replay_input,
            criterion,
            task_idx,
            graph_upper_query,
            graph_lower_query,
        )
        maybe_write_ggrad_visualization_row(
            args,
            task_idx,
            epoch,
            batch,
            len(train_loader),
            ggrad_stats,
        )
        if rgpa_analyzer is not None:
            rgpa_analyzer.record(
                task_idx,
                dataset_name,
                epoch,
                batch,
                ggrad_stats,
            )
        prompt_grad_norm = grad_norm_by_name(model, "image_encoder.prompt")
        neck_grad_norm = grad_norm_by_name(model, "image_encoder.neck")

        optimizer.step()
        optimizer.zero_grad()

#        if int(batch + 1) % 50 == 0:
#            print(f'Epoch: {epoch+1}, Batch: {batch+1}, prompt: {flag}, metrics: {SegMetrics(masks, labels, args.metrics)}')
#
#        if int(batch + 1) % 200 == 0:
#            print(f"epoch:{epoch+1}, iteration:{batch+1}, loss:{loss.item()}")
#            save_path = os.path.join(f"{args.work_dir}/models", args.run_name, f"epoch{epoch+1}_batch{batch+1}_sam.pth")
#            state = {'model': model.state_dict(), 'optimizer': optimizer}
#            torch.save(state, save_path)

        train_losses.append(loss.item())

        gpu_info = {'gpu_name': args.device}
        train_loader.set_postfix(
            train_loss=f"{loss.item():.6f}",
            seg_loss=f"{float(seg_loss.item()):.6f}",
            pull_loss=f"{pull_loss_item:.6f}",
            upper_unique=int(torch.unique(prompt_aux["upper_prompt_idx"]).numel()) if prompt_aux.get("upper_prompt_idx") is not None else 0,
            lower_unique=int(torch.unique(prompt_aux["lower_prompt_idx"]).numel()) if prompt_aux.get("lower_prompt_idx") is not None else 0,
            graph_centers=prompt_aux.get("active_graph_centers", 0),
            ggrad_ucos=f"{ggrad_stats['upper_cos']:.3f}",
            ggrad_lcos=f"{ggrad_stats['lower_cos']:.3f}",
            ggrad_uw=f"{ggrad_stats['upper_weight']:.3f}",
            ggrad_lw=f"{ggrad_stats['lower_weight']:.3f}",
            prompt_grad=f"{prompt_grad_norm:.3e}",
            neck_grad=f"{neck_grad_norm:.3e}",
            gpu_info=gpu_info,
        )

        train_batch_metrics = SegMetrics(masks, labels.float(), args.metrics)

        train_iter_metrics = [train_iter_metrics[i] + train_batch_metrics[i] for i in range(len(args.metrics))]

    return train_losses, train_iter_metrics


def postprocess_masks(low_res_masks, image_size, original_size):
    masks = F.interpolate(
        low_res_masks,
        (image_size, image_size),
        mode="bilinear",
        align_corners=False,
    )

    if isinstance(original_size, (list, tuple)) and len(original_size) == 2:
        ori_h, ori_w = original_size
        if isinstance(ori_h, torch.Tensor) and ori_h.ndim > 0:
            size_pairs = [(int(h), int(w)) for h, w in zip(ori_h.tolist(), ori_w.tolist())]
        elif isinstance(ori_h, (list, tuple)):
            size_pairs = [(int(h), int(w)) for h, w in zip(ori_h, ori_w)]
        else:
            size_pairs = [(int(ori_h), int(ori_w))]
    else:
        raise ValueError(f"Unsupported original_size format: {type(original_size)}")

    processed_masks = []
    pads = []
    for mask, (ori_h, ori_w) in zip(masks, size_pairs):
        mask = mask.unsqueeze(0)
        if ori_h < image_size and ori_w < image_size:
            top = (image_size - ori_h) // 2
            left = (image_size - ori_w) // 2
            mask = mask[..., top : ori_h + top, left : ori_w + left]
            pad = (top, left)
        else:
            mask = F.interpolate(mask, (ori_h, ori_w), mode="bilinear", align_corners=False)
            pad = None
        processed_masks.append(mask)
        pads.append(pad)

    if len(processed_masks) == 1:
        return processed_masks[0], pads[0]
    return torch.cat(processed_masks, dim=0), pads


def validate_one_epoch(
    args,
    model,
    val_loader,
    criterion,
    task_idx,
):
    model.eval()
    val_loss = []
    val_iter_metrics = [0] * len(args.metrics)
    val_metrics = {}
    prompt_dict = {}

    val_pbar = tqdm(val_loader, desc='Validation')
    l = len(val_loader)

    with torch.no_grad():
        for i, batched_input in enumerate(val_pbar):
            batched_input = to_device(batched_input, args.device)
            ori_labels = batched_input["ori_label"]
            original_size = batched_input["original_size"]
            labels = batched_input["label"]
            img_name = batched_input['name'][0]

            if args.prompt_path is None:
                prompt_dict[img_name] = {
                            "boxes": batched_input["boxes"].squeeze(1).cpu().numpy().tolist(),
                            "point_coords": batched_input["point_coords"].squeeze(1).cpu().numpy().tolist(),
                            "point_labels": batched_input["point_labels"].squeeze(1).cpu().numpy().tolist()
                            }
            if args.imt_region_source == "label":
                routing_mask = labels
            elif args.imt_region_source in ("coarse", "auto"):
                routing_mask = build_coarse_imt_routing_mask(
                    args,
                    model,
                    batched_input,
                    task_idx,
                )
            else:
                routing_mask = None

            image_embeddings = model.image_encoder(
                batched_input["image"],
                task_idx,
                train=False,
                labels=routing_mask,
                sample_types=None,
            )

            if args.boxes_prompt:
                save_path = os.path.join(args.work_dir, args.run_name, "boxes_prompt")
                batched_input["point_coords"], batched_input["point_labels"] = None, None
                masks, low_res_masks, iou_predictions = prompt_and_decoder(args, batched_input, model, image_embeddings)
                points_show = None

            else:
                save_path = os.path.join(f"{args.work_dir}", args.run_name, f"iter{args.iter_point if args.iter_point > 1 else args.point_num}_prompt")
                batched_input["boxes"] = None
                point_coords, point_labels = [batched_input["point_coords"]], [batched_input["point_labels"]]

                for iter in range(args.iter_point):
                    masks, low_res_masks, iou_predictions = prompt_and_decoder(args, batched_input, model, image_embeddings)
                    if iter != args.iter_point-1:
                        batched_input = generate_point(masks, labels, low_res_masks, batched_input, args.point_num)
                        batched_input = to_device(batched_input, args.device)
                        point_coords.append(batched_input["point_coords"])
                        point_labels.append(batched_input["point_labels"])
                        batched_input["point_coords"] = torch.concat(point_coords,dim=1)
                        batched_input["point_labels"] = torch.concat(point_labels, dim=1)

                points_show = (torch.concat(point_coords, dim=1), torch.concat(point_labels, dim=1))

            masks, pad = postprocess_masks(low_res_masks, args.image_size, original_size)
            if args.save_pred:
                save_masks(masks, save_path, img_name, args.image_size, original_size, pad, batched_input.get("boxes", None), points_show)

            loss = criterion(masks, ori_labels.float(), iou_predictions)
            val_loss.append(loss.item())

            val_batch_metrics = SegMetrics(masks, ori_labels.float(), args.metrics)
            #print("2222222222222222222222222")
            #print(val_batch_metrics)
            val_iter_metrics = [val_iter_metrics[i] + val_batch_metrics[i] for i in range(len(args.metrics))]
            #train_iter_metrics = [train_iter_metrics[i] + train_batch_metrics[i] for i in range(len(args.metrics))]
            

    return val_loss, val_iter_metrics

@torch.no_grad()
def prefill_rfr_memory_from_previous_tasks(args, model, memory, task_idx):
    was_training = model.training
    model.eval()
    try:
        for previous in range(1, task_idx):
            memory.begin_task(previous)
            dataset = TrainingDataset(
                [build_current_training_source(args, task_name_from_idx(args, previous))],
                image_size=args.image_size, mode="train", point_num=1,
                mask_num=args.mask_num, requires_name=False,
            )
            loader = DataLoader(
                dataset, batch_size=args.batch_size, shuffle=False, num_workers=0,
                worker_init_fn=seed_worker,
                generator=build_dataloader_generator(args.seed + 1000 + previous),
            )
            for batch in tqdm(loader, desc=f"Prefill RFR task {previous}"):
                batch = prepare_training_batch(batch, args)
                memory.update_current(model.image_encoder.prompt["freq_query"], batch["image"], batch["label"])
            if memory.finalize_task() is None:
                raise RuntimeError(f"Could not rebuild RFR prototype for task {previous}")
        print(f"Rebuilt historical RFR memory: {len(memory)} prototypes")
    finally:
        memory.begin_task(task_idx)
        model.train(was_training)


def main(args):
    set_seed(args.seed)  # random seed setting
    if args.ggrad_vis_csv is not None:
        ggrad_vis_dir = os.path.dirname(args.ggrad_vis_csv)
        if ggrad_vis_dir:
            os.makedirs(ggrad_vis_dir, exist_ok=True)
        with open(args.ggrad_vis_csv, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=GGRAD_VIS_FIELDNAMES)
            writer.writeheader()
        args._ggrad_vis_global_step = 0
        args._ggrad_vis_task_state = {}
        print(f"G-Prompt gradient visualization CSV: {args.ggrad_vis_csv}")
    if args.start_task_idx < 1 or args.start_task_idx > len(args.trainsets_order):
        raise ValueError(
            f"--start_task_idx must be in [1, {len(args.trainsets_order)}], got {args.start_task_idx}"
        )
    

    # Early stopping parameters
    patience = 5  # 允许验证集表现没有提升的最大epoch数
    patience_counter = 0  # 当前没有提升的epoch数

    # 记录每个任务的测试结果和对应的 test_loader
    task_results = {}
    r_matrix = {}
    task_loaders = {}  # 用来保存每个任务的 test_loader 
    rfr_memory = RegionFrequencyPrototypeMemory(args.rfr_low_freq_ratio)
    rgpa_analyzer = None
    if args.analyze_rgpa_gradients:
        rgpa_output_dir = args.rgpa_gradient_analysis_dir or os.path.join(
            args.work_dir,
            "rgpa_gradient_analysis",
        )
        rgpa_analyzer = RGPAGradientAgreementAnalyzer(
            rgpa_output_dir,
            args.g_grad_min_cos,
            final_task_idx=len(args.trainsets_order),
        )
        print(
            "RGPA gradient agreement analysis enabled for "
            f"task {len(args.trainsets_order)} ({task_name_from_idx(args, len(args.trainsets_order))}): "
            f"{rgpa_analyzer.output_dir}"
        )

    for loader_task_idx, loader_dataset_name in enumerate(args.trainsets_order, start=1):
        loader_data_path = os.path.join(args.data_path, loader_dataset_name)
        test_dataset = TestingDataset(
            data_path=loader_data_path,
            image_size=args.image_size,
            mode='test',
            requires_name=True,
            point_num=args.point_num,
            return_ori_mask=True,
            prompt_path=args.prompt_path,
        )
        task_loaders[loader_task_idx] = DataLoader(
            dataset=test_dataset,
            batch_size=64,
            shuffle=False,
            num_workers=0,
            worker_init_fn=seed_worker,
            generator=build_dataloader_generator(args.seed + loader_task_idx),
        )

    for dataset_name in args.trainsets_order[args.start_task_idx - 1:]:

        print(f"============================================Starting training for dataset: {dataset_name}")
        task_idx = int(args.trainsets_order.index(dataset_name)) + 1
        print(f"============================================Task_idx: {task_idx}")
        print(f"============================================Domain checkpoint mapping: domain{task_idx} <-> {dataset_name}")
        if bool(args.enable_rfr):
            rfr_memory.begin_task(task_idx)

        if task_idx==1:
            model = sam_model_registry[args.model_type](args).to(args.device)
            old_image_encoder_state = model.image_encoder.state_dict()
            model.image_encoder = build_dualprompt_image_encoder(args).to(args.device)
            model.image_encoder.load_state_dict(old_image_encoder_state, strict=False)
            print(f"image_encoder class: {model.image_encoder.__class__}")
            # Task 1 learns the full SAM/DualPrompt model; later tasks only tune prompts and the SAM neck.
            for name, param in model.named_parameters():
                param.requires_grad = True

            # print("Trainable parameters:")
            # for name, param in model.named_parameters():
            #     if param.requires_grad:
            #         print(f"  {name}")   

            args.lr = 5e-5

        elif task_idx > 1:
            model = sam_model_registry[args.model_type](args).to(args.device)
            model.image_encoder = build_dualprompt_image_encoder(args).to(args.device)
            print(f"image_encoder class: {model.image_encoder.__class__}")
            save_path = os.path.join(args.work_dir, "models", args.run_name)
            pre_model_path = os.path.join(save_path, f"domain{int(task_idx)-1}_sam_vit_b.pth")
            if task_idx == args.start_task_idx and args.start_from_checkpoint is not None:
                pre_model_path = args.start_from_checkpoint
            prev_task_name = task_name_from_idx(args, int(task_idx) - 1)
            print(
                f"-----------------------------Load pre best model for domain{int(task_idx)-1} "
                f"({prev_task_name}) from {pre_model_path}"
            )
            load_replay_context_checkpoint(
                model,
                pre_model_path,
                args.device,
            )
            # Freeze the backbone, prompt encoder, and mask decoder after task 1.
            # Continual updates follow DualPrompt-style prompt tuning plus the SAM neck adapter.
            for name, param in model.named_parameters():
                # print(name)
                if 'image_encoder.prompt' in name or 'image_encoder.neck' in name:
                    param.requires_grad = True
                else:
                    param.requires_grad = False

            print("Trainable parameters:")
            for name, param in model.named_parameters():
                if param.requires_grad:
                    print(f"  {name}")   


        if (task_idx == args.start_task_idx and task_idx > 1
                and args.prefill_rfr_memory and bool(args.enable_rfr)):
            prefill_rfr_memory_from_previous_tasks(args, model, rfr_memory, task_idx)

        # 1. Train the current task model
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=0)
        # optimizer = optim.SGD(filter(lambda p: p.requires_grad, model.parameters()), momentum=0.9, lr=args.lr, weight_decay=0)
        criterion = FocalDiceloss_IoULoss()
        loggers = get_logger(os.path.join(args.work_dir, "logs", f"{args.run_name}_{datetime.datetime.now().strftime('%Y%m%d-%H%M.log')}"))
        if args.ggrad_vis_csv is not None:
            loggers.info(f"G-Prompt gradient visualization CSV: {args.ggrad_vis_csv}")
        if rgpa_analyzer is not None:
            loggers.info(
                "RGPA gradient agreement analysis directory: "
                f"{rgpa_analyzer.output_dir}"
            )

        current_data_path = os.path.join(args.data_path, dataset_name)
        current_source = build_current_training_source(args, dataset_name)
        train_dataset = TrainingDataset(
            [current_source],
            image_size=args.image_size,
            mode='train',
            point_num=1,
            mask_num=args.mask_num,
            requires_name=False,
        )
        source_info = (
            f"Training streams for task {task_idx} ({dataset_name}): "
            f"current_only_for_selection_and_segmentation={len(train_dataset)}, "
            f"historical_region_frequency_prototypes={len(rfr_memory)}, "
            f"prototype_replay={'enabled' if task_idx > 1 and bool(args.enable_rfr) and len(rfr_memory) > 0 else 'disabled'}"
        )
        balance_info = (
            f"Prototype RFR for task {task_idx}: "
            f"low_freq_ratio={args.rfr_low_freq_ratio}, "
            f"amp_blend_strength={args.rfr_amp_blend_strength}, "
            f"phase_blend_beta={'random' if args.rfr_phase_blend_beta < 0 else args.rfr_phase_blend_beta}, "
            f"current_site_prototype_accumulation=online"
        )
        print(source_info)
        print(balance_info)
        loggers.info(source_info)
        loggers.info(balance_info)
        loggers.info(f"Training sample count: {len(train_dataset)}")

        g = build_dataloader_generator(args.seed + task_idx)
        # train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=0,
            worker_init_fn=seed_worker,
            generator=g,
        )
        # Test dataset
        test_dataset = TestingDataset(data_path=current_data_path, image_size=args.image_size, mode='test', requires_name=True, point_num=args.point_num, return_ori_mask=True, prompt_path=args.prompt_path)
        # test_loader = DataLoader(dataset=test_dataset, batch_size=1, shuffle=False, num_workers=4)
        test_loader = DataLoader(
            dataset=test_dataset,
            batch_size=64,
            shuffle=False,
            num_workers=0,
            worker_init_fn=seed_worker,
            generator=g,
        )
        # 保存当前任务的 test_loader
        task_loaders[task_idx] = test_loader

        # 训练当前任务并进行验证
        best_dice = -1e10
        l1 = len(train_loader)
        l2 = len(test_loader)
        method_info = (
            "Region-bound Hetero DualPrompt with prototype-guided region-aware frequency rehearsal (RFR), replay-context GNN, and selectively regulated upper/lower shared-prompt optimization (SRPO): "
            "g_layers={}, e_layers={}, "
            "g_len={} (upper={}, lower={}), "
            "upper/lower e_pool_size={}, e_len={}, e_top_k={}, "
            "candidate_slots_per_center={}, query_selected_slots={}, "
            "selection_query=current_center_only, "
            "graph_context=(prototype_LIB_amplitude_replay, prototype_MAB_phase_replay), "
            "rfr_low_freq_ratio={}, rfr_amp_blend_strength={}, rfr_phase_blend_beta={}, replay_query_ema_decay={}, "
            "rfr_replay_batch_size={}, "
            "spatial_prompt_binding=IMT_contour_band, "
            "imt_region_source={}, imt_band_heights=({}, {}), "
            "imt_wrong_region_bias={}, train_contour_noise=(jitter:{}, morph:{}, column_drop:{}, midline_prob:{}), "
            "imt_coarse_threshold={}, imt_coarse_smooth_kernel={}, "
            "hetero_gnn_layers={}, pull_constraint_coeff={} (top_k_normalized), "
            "g_grad_replay_coeff={}, g_grad_min_cos={}, g_grad_conflict_coeff={}, "
            "ablation_flags=(RFR:{}, HPC:{}, SRPO:{})"
        ).format(
            args.g_prompt_layer_idx,
            args.e_prompt_layer_idx,
            args.g_prompt_length,
            args.g_prompt_length // 2,
            args.g_prompt_length // 2,
            args.e_prompt_pool_size,
            args.e_prompt_length,
            args.e_prompt_top_k,
            args.e_prompt_slots_per_center,
            args.e_prompt_top_k,
            args.rfr_low_freq_ratio,
            args.rfr_amp_blend_strength,
            "random" if args.rfr_phase_blend_beta < 0 else args.rfr_phase_blend_beta,
            args.replay_query_ema_decay,
            args.rfr_replay_batch_size,
            args.imt_region_source,
            args.imt_upper_band_height,
            args.imt_lower_band_height,
            args.imt_wrong_region_bias,
            args.imt_train_contour_jitter,
            args.imt_train_contour_morph,
            args.imt_train_contour_column_drop,
            args.imt_train_midline_prob,
            args.imt_coarse_threshold,
            args.imt_coarse_smooth_kernel,
            args.hetero_gnn_layers,
            args.pull_constraint_coeff,
            args.g_grad_replay_coeff,
            args.g_grad_min_cos,
            args.g_grad_conflict_coeff,
            int(bool(args.enable_rfr)),
            int(bool(args.enable_hpc)),
            int(bool(args.enable_srpo)),
        )
        print(method_info)
        loggers.info(method_info)

        for epoch in range(0, args.epochs):
            model.train()
            train_losses, train_iter_metrics = train_one_epoch(
                args,
                model,
                optimizer,
                train_loader,
                epoch,
                criterion,
                task_idx,
                dataset_name,
                rfr_memory=rfr_memory,
                rgpa_analyzer=rgpa_analyzer,
            )
            train_iter_metrics = [metric / l1 for metric in train_iter_metrics]
            train_metrics = {args.metrics[i]: '{:.4f}'.format(train_iter_metrics[i]) for i in range(len(train_iter_metrics))}
            average_loss1 = np.mean(train_losses)
            loggers.info(f"Epoch: {epoch + 1}, Train loss: {average_loss1:.4f}, metrics: {train_metrics}")

            model.eval()
            val_losses, val_iter_metrics = validate_one_epoch(
                args,
                model,
                test_loader,
                criterion,
                task_idx,
            )
            val_iter_metrics = [metric / l2 for metric in val_iter_metrics]
            val_metrics = {args.metrics[i]: '{:.4f}'.format(val_iter_metrics[i]) for i in range(len(val_iter_metrics))}
            average_loss2 = np.mean(val_losses)
            loggers.info(f"Epoch: {epoch + 1}, Val loss: {average_loss2:.4f}, Val metrics: {val_metrics}")

            if float(val_metrics["dice"]) > best_dice:
                best_dice = float(val_metrics["dice"])

                save_path = os.path.join(args.work_dir, "models", args.run_name)

                if not os.path.exists(save_path):
                    os.makedirs(save_path)

                save_path = os.path.join(save_path, f"domain{task_idx}_sam_vit_b.pth")
                torch.save(model.state_dict(), save_path)
                loggers.info(f"Save the best model in Task{task_idx}: {best_dice}")
                patience_counter = 0  # Reset patience counter since validation improved
            else:
                patience_counter += 1  # Increment the patience counter
                print(f"Validation metric did not improve. Patience counter: {patience_counter}/{patience}")

            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch+1}.")
                break

        if bool(args.enable_rfr):
            prototype = rfr_memory.finalize_task()
            if prototype is not None:
                prototype_info = (
                    f"Stored prototype-guided RFR memory for task {task_idx} "
                    f"({task_name_from_idx(args, task_idx)}); "
                    f"memory_size={len(rfr_memory)}"
                )
                print(prototype_info)
                loggers.info(prototype_info)

        # 训练完当前任务后，使用当前模型评估所有已训练任务
        model_path = os.path.join(args.work_dir, "models", args.run_name)
        model_path = os.path.join(model_path, f"domain{task_idx}_sam_vit_b.pth")
        print(
            f"After training current task, load best model domain{task_idx}_sam_vit_b.pth "
            f"({task_name_from_idx(args, task_idx)})"
        )
        model.load_state_dict(torch.load(model_path))

        for prev_task_idx in range(1, task_idx + 1):
            loggers.info(
                f"Evaluating domain{task_idx} ({task_name_from_idx(args, task_idx)}) "
                f"on task {prev_task_idx} ({task_name_from_idx(args, prev_task_idx)}) test set:"
            )

            model.eval()
            prev_task_test_loader = task_loaders[prev_task_idx]
            len_prev_task = len(prev_task_test_loader)
            prev_task_loss, prev_task_metrics = validate_one_epoch(
                args,
                model,
                prev_task_test_loader,
                criterion,
                task_idx,
            )
            prev_task_metrics = [metric / len_prev_task for metric in prev_task_metrics]
            prev_task_metrics = {
                args.metrics[i]: '{:.4f}'.format(prev_task_metrics[i]) for i in range(len(prev_task_metrics))
            }
            task_results[prev_task_idx] = prev_task_metrics
            loggers.info(f"Revalidate Task {prev_task_idx} - Test Metrics: {prev_task_metrics}")
        r_matrix[task_idx] = {}
        for eval_task_idx in range(1, len(args.trainsets_order) + 1):
            loggers.info(
                f"Evaluating after task {task_idx} ({task_name_from_idx(args, task_idx)}) "
                f"on task {eval_task_idx} ({task_name_from_idx(args, eval_task_idx)}) test set:"
            )

            model.eval()
            eval_task_test_loader = task_loaders[eval_task_idx]
            len_eval_task = len(eval_task_test_loader)
            eval_task_loss, eval_task_metrics = validate_one_epoch(
                args,
                model,
                eval_task_test_loader,
                criterion,
                task_idx,
            )
            eval_task_metrics = [metric / len_eval_task for metric in eval_task_metrics]
            eval_task_metrics_dict = metrics_list_to_dict(args, eval_task_metrics)
            r_matrix[task_idx][eval_task_idx] = eval_task_metrics_dict
            loggers.info(
                f"After Task {task_idx} on Test Task {eval_task_idx} - Metrics: {eval_task_metrics_dict}"
            )
    print("All learned tasks' test results:")
    for task_idx, metrics in task_results.items():
        print(f"Task {task_idx} - Metrics: {metrics}")

    if args.cl_metric not in args.metrics:
        raise ValueError(f"--cl_metric must be one of {args.metrics}, got {args.cl_metric}")

    hd95_cl_metrics = None
    if "hd95" in args.metrics and args.cl_metric != "hd95":
        log_cl_matrix(args, loggers, r_matrix, "hd95")
        hd95_cl_metrics = compute_cl_metrics(r_matrix, "hd95")
    asd_cl_metrics = None
    if "asd" in args.metrics and args.cl_metric != "asd":
        log_cl_matrix(args, loggers, r_matrix, "asd")
        asd_cl_metrics = compute_cl_metrics(r_matrix, "asd")

    log_cl_matrix(args, loggers, r_matrix, args.cl_metric)
    cl_metrics = compute_cl_metrics(r_matrix, args.cl_metric)
    final_task_idx = max(r_matrix.keys()) if len(r_matrix) > 0 else None
    if final_task_idx is not None:
        final_row = r_matrix[final_task_idx]
        final_hd95_values = [
            final_row[test_task_idx]["hd95"]
            for test_task_idx in sorted(final_row.keys())
            if "hd95" in final_row[test_task_idx]
        ]
        if len(final_hd95_values) > 0:
            avg_final_hd95 = sum(final_hd95_values) / len(final_hd95_values)
            avg_final_hd95_text = f"Average hd95 of final model across evaluated tasks: {avg_final_hd95:.4f}"
            print(avg_final_hd95_text)
            loggers.info(avg_final_hd95_text)
        final_asd_values = [
            final_row[test_task_idx]["asd"]
            for test_task_idx in sorted(final_row.keys())
            if "asd" in final_row[test_task_idx]
        ]
        if len(final_asd_values) > 0:
            avg_final_asd = sum(final_asd_values) / len(final_asd_values)
            avg_final_asd_text = f"Average asd of final model across evaluated tasks: {avg_final_asd:.4f}"
            print(avg_final_asd_text)
            loggers.info(avg_final_asd_text)
        final_dice_values = [
            final_row[test_task_idx]["dice"]
            for test_task_idx in sorted(final_row.keys())
            if "dice" in final_row[test_task_idx]
        ]
        if len(final_dice_values) > 0:
            avg_final_dice = sum(final_dice_values) / len(final_dice_values)
            avg_final_dice_text = f"Average dice of final model across evaluated tasks: {avg_final_dice:.4f}"
            print(avg_final_dice_text)
            loggers.info(avg_final_dice_text)
    if hd95_cl_metrics is not None:
        hd95_bwt = hd95_cl_metrics["BWT"]
        hd95_fwt = hd95_cl_metrics["FWT"]
        hd95_bwt_text = "None" if hd95_bwt is None else f"{hd95_bwt:.4f}"
        hd95_fwt_text = "None" if hd95_fwt is None else f"{hd95_fwt:.4f}"
        hd95_summary = (
            f"Continual learning metrics based on hd95: BWT={hd95_bwt_text}, "
            f"FWT={hd95_fwt_text} (lower is better)"
        )
        print(hd95_summary)
        loggers.info(hd95_summary)
    if asd_cl_metrics is not None:
        asd_bwt = asd_cl_metrics["BWT"]
        asd_fwt = asd_cl_metrics["FWT"]
        asd_bwt_text = "None" if asd_bwt is None else f"{asd_bwt:.4f}"
        asd_fwt_text = "None" if asd_fwt is None else f"{asd_fwt:.4f}"
        asd_summary = (
            f"Continual learning metrics based on asd: BWT={asd_bwt_text}, "
            f"FWT={asd_fwt_text} (lower is better)"
        )
        print(asd_summary)
        loggers.info(asd_summary)

    if cl_metrics is not None:
        bwt_value = cl_metrics["BWT"]
        fwt_value = cl_metrics["FWT"]
        bwt_text = "None" if bwt_value is None else f"{bwt_value:.4f}"
        fwt_text = "None" if fwt_value is None else f"{fwt_value:.4f}"
        if args.cl_metric == "hd95":
            summary = (
                f"Continual learning metrics based on hd95: BWT={bwt_text}, "
                f"FWT={fwt_text} (lower is better)"
            )
        else:
            rem_value = cl_metrics["REM"]
            positive_bwt_value = cl_metrics["BWT+"]
            rem_text = f"{rem_value:.4f}"
            positive_bwt_text = f"{positive_bwt_value:.4f}"
            summary = (
                f"Continual learning metrics based on {args.cl_metric}: "
                f"BWT={bwt_text}, FWT={fwt_text}, REM={rem_text}, BWT+={positive_bwt_text}"
            )
        print(summary)
        loggers.info(summary)

    if rgpa_analyzer is not None:
        rgpa_analyzer.finalize()
        print(f"RGPA gradient agreement analysis saved to: {rgpa_analyzer.output_dir}")
        if loggers is not None:
            loggers.info(
                "RGPA gradient agreement analysis saved to: "
                f"{rgpa_analyzer.output_dir}"
            )

    if args.use_amp:
        model = model.half()


if __name__ == '__main__':
    args = parse_args()

    main(args)
