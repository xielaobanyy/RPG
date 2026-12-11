# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Optional, Tuple, Type
from timm.models.layers import PatchEmbed, Mlp, DropPath, trunc_normal_, lecun_normal_
from .common import LayerNorm2d, MLPBlock
import math


# dual prompt
class EPrompt(nn.Module):
    def __init__(self, length=5, embed_dim=768, embedding_key='mean', prompt_init='uniform', prompt_pool=False, 
                 prompt_key=False, pool_size=None, top_k=None, batchwise_prompt=False, prompt_key_init='uniform',
                 num_layers=1, use_prefix_tune_for_e_prompt=False, num_heads=-1, same_key_value=False,):
        super().__init__()

        self.length = length
        self.prompt_pool = prompt_pool
        self.embedding_key = embedding_key
        self.prompt_init = prompt_init
        self.prompt_key = prompt_key
        self.pool_size = pool_size
        self.top_k = top_k
        self.batchwise_prompt = batchwise_prompt
        self.num_layers = num_layers
        self.use_prefix_tune_for_e_prompt = use_prefix_tune_for_e_prompt
        self.num_heads = num_heads
        self.same_key_value = same_key_value

        if self.prompt_pool:
            # user prefix style
            if self.use_prefix_tune_for_e_prompt:
                assert embed_dim % self.num_heads == 0
                if self.same_key_value:
                    prompt_pool_shape = (self.num_layers, 1, self.pool_size, self.length, 
                                        self.num_heads, embed_dim // self.num_heads)

                    if prompt_init == 'zero':
                        self.prompt = nn.Parameter(torch.zeros(prompt_pool_shape))
                    elif prompt_init == 'uniform':
                        self.prompt = nn.Parameter(torch.randn(prompt_pool_shape))
                        nn.init.uniform_(self.prompt, -1, 1)
                    self.prompt = self.prompt.repeat(1, 2, 1, 1, 1, 1)
                else:
                    prompt_pool_shape = (self.num_layers, 2, self.pool_size, self.length, 
                                        self.num_heads, embed_dim // self.num_heads)
                    if prompt_init == 'zero':
                        self.prompt = nn.Parameter(torch.zeros(prompt_pool_shape))
                    elif prompt_init == 'uniform':
                        self.prompt = nn.Parameter(torch.randn(prompt_pool_shape)) # num_layers, 2, pool_size, length, num_heads, embed_dim // num_heads
                        nn.init.uniform_(self.prompt, -1, 1)
            else:
                prompt_pool_shape=(self.num_layers, self.pool_size, self.length, embed_dim)
                if prompt_init == 'zero':
                    self.prompt = nn.Parameter(torch.zeros(prompt_pool_shape))
                elif prompt_init == 'uniform':
                    self.prompt = nn.Parameter(torch.randn(prompt_pool_shape))
                    nn.init.uniform_(self.prompt, -1, 1)
                    
        # if using learnable prompt keys
        if prompt_key:
            key_shape = (pool_size, embed_dim)
            if prompt_key_init == 'zero':
                self.prompt_key = nn.Parameter(torch.zeros(key_shape))
            elif prompt_key_init == 'uniform':
                self.prompt_key = nn.Parameter(torch.randn(key_shape))
                nn.init.uniform_(self.prompt_key, -1, 1)
        else:
            # else use mean of prompt as key
            # only compatible with prompt, not prefix
            prompt_mean = torch.mean(self.prompt, dim=[0, 2])
            self.prompt_key = prompt_mean 
            
    def l2_normalize(self, x, dim=None, epsilon=1e-12):
        """Normalizes a given vector or matrix."""
        square_sum = torch.sum(x ** 2, dim=dim, keepdim=True)
        x_inv_norm = torch.rsqrt(torch.maximum(square_sum, torch.tensor(epsilon, device=x.device)))
        return x * x_inv_norm
    
    def forward(self, x_embed, prompt_mask=None, cls_features=None):
        out = dict()
        if self.prompt_pool:
            if self.embedding_key == 'mean':
                x_embed_mean = torch.mean(x_embed, dim=1)
            elif self.embedding_key == 'max':
                x_embed_mean = torch.max(x_embed, dim=1)[0]
            elif self.embedding_key == 'mean_max':
                x_embed_mean = torch.max(x_embed, dim=1)[0] + 2 * torch.mean(x_embed, dim=1)
            elif self.embedding_key == 'cls':
                if cls_features is None:
                    x_embed_mean = torch.max(x_embed, dim=1)[0] # B, C
                else:
                    x_embed_mean = cls_features
            else:
                raise NotImplementedError("Not supported way of calculating embedding keys!")

            prompt_key_norm = self.l2_normalize(self.prompt_key, dim=-1) # Pool_size, C
            x_embed_norm = self.l2_normalize(x_embed_mean, dim=-1) # B, C
            

            similarity = torch.matmul(prompt_key_norm, x_embed_norm.t()) # pool_size, B or Pool_size, #class, B
            similarity = similarity.t() # B, pool_size

            (similarity_top_k, idx) = torch.topk(similarity, k=self.top_k, dim=1) # B, top_k
            out['similarity'] = similarity

            if self.batchwise_prompt:
                prompt_id, id_counts = torch.unique(idx, return_counts=True, sorted=True)
                # In jnp.unique, when the 'size' is specified and there are fewer than the indicated number of elements,
                # the remaining elements will be filled with 'fill_value', the default is the minimum value along the specified dimension.
                # Unless dimension is specified, this will be flattend if it is not already 1D.
                if prompt_id.shape[0] < self.pool_size:
                    prompt_id = torch.cat([prompt_id, torch.full((self.pool_size - prompt_id.shape[0],), torch.min(idx.flatten()), device=prompt_id.device)])
                    id_counts = torch.cat([id_counts, torch.full((self.pool_size - id_counts.shape[0],), 0, device=id_counts.device)])
                _, major_idx = torch.topk(id_counts, k=self.top_k) # top_k
                major_prompt_id = prompt_id[major_idx] # top_k
                # expand to batch
                idx = major_prompt_id.expand(x_embed.shape[0], -1).contiguous() # B, top_k
            
            if prompt_mask is not None:
                idx = prompt_mask # B, top_k
            
            out['prompt_idx'] = idx
            if self.use_prefix_tune_for_e_prompt:
                batched_prompt_raw = self.prompt[:,:,idx]  # num_layers, B, top_k, length, C
                num_layers, dual, batch_size, top_k, length, num_heads, heads_embed_dim = batched_prompt_raw.shape
                batched_prompt = batched_prompt_raw.reshape(
                    num_layers, batch_size, dual, top_k * length, num_heads, heads_embed_dim
                )
            else:
                batched_prompt_raw = self.prompt[:,idx]
                num_layers, batch_size, top_k, length, embed_dim = batched_prompt_raw.shape
                batched_prompt = batched_prompt_raw.reshape(
                    num_layers, batch_size, top_k * length, embed_dim
                )

            batched_key_norm = prompt_key_norm[idx] # B, top_k, C

            out['selected_key'] = batched_key_norm
            out['prompt_key_norm'] = prompt_key_norm
            out['x_embed_norm'] = x_embed_norm
            out['batched_prompt_raw'] = batched_prompt_raw

            # Put pull_constraint loss calculation inside
            x_embed_norm = x_embed_norm.unsqueeze(1) # B, 1, C
            sim = batched_key_norm * x_embed_norm # B, top_k, C
            reduce_sim = torch.sum(sim) / x_embed.shape[0] # Scalar
            
            out['reduce_sim'] = reduce_sim
        else:
            # user prefix style
            if self.use_prefix_tune_for_e_prompt:
                assert embed_dim % self.num_heads == 0
                if self.same_key_value:
                    prompt_pool_shape = (self.num_layers, 1, self.length, 
                                        self.num_heads, embed_dim // self.num_heads)
                    if self.prompt_init == 'zero':
                        self.prompt = nn.Parameter(torch.zeros(prompt_pool_shape))
                    elif self.prompt_init == 'uniform':
                        self.prompt = nn.Parameter(torch.randn(prompt_pool_shape))
                        nn.init.uniform_(self.prompt, -1, 1)
                    self.prompt = self.prompt.repeat(1, 2, 1, 1, 1)
                else:
                    prompt_pool_shape = (self.num_layers, 2, self.length, 
                                        self.num_heads, embed_dim // self.num_heads)
                    if self.prompt_init == 'zero':
                        self.prompt = nn.Parameter(torch.zeros(prompt_pool_shape))
                    elif self.prompt_init == 'uniform':
                        self.prompt = nn.Parameter(torch.randn(prompt_pool_shape)) # num_layers, 2, length, num_heads, embed_dim // num_heads
                        nn.init.uniform_(self.prompt, -1, 1)
                batched_prompt = self.prompt.unsqueeze(0).expand(-1, x_embed.shape[0], -1, -1, -1)
            else:
                prompt_pool_shape = (self.num_layers, self.length, embed_dim)
                if self.prompt_init == 'zero':
                    self.prompt = nn.Parameter(torch.zeros(prompt_pool_shape))
                elif self.prompt_init == 'uniform':
                    self.prompt = nn.Parameter(torch.randn(prompt_pool_shape))
                    nn.init.uniform_(self.prompt, -1, 1)
                batched_prompt = self.prompt.unsqueeze(0).expand(-1, x_embed.shape[0], -1, -1)
        
        out['batched_prompt'] = batched_prompt
        # print(out['batched_prompt'].shape)
        return out


class RegionQueryBuilder(nn.Module):
    def __init__(self, image_size: int, embed_dim: int) -> None:
        super().__init__()
        descriptor_dim = image_size * 2
        self.upper_proj = nn.Sequential(
            nn.LayerNorm(descriptor_dim),
            nn.Linear(descriptor_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.lower_proj = nn.Sequential(
            nn.LayerNorm(descriptor_dim),
            nn.Linear(descriptor_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def _split_masks(self, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        heights = labels.shape[-2]
        row_coords = torch.arange(heights, device=labels.device, dtype=torch.float32).view(1, 1, heights, 1)
        label_mass = labels.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
        row_center = (labels * row_coords).sum(dim=(2, 3), keepdim=True) / label_mass
        upper_mask = labels * (row_coords <= row_center).float()
        lower_mask = labels * (row_coords > row_center).float()
        return upper_mask, lower_mask

    def _fft_descriptor(self, region: torch.Tensor, mode: str) -> torch.Tensor:
        spectrum = torch.fft.fft2(region, dim=(-2, -1))
        if mode == "amplitude":
            freq_map = torch.abs(spectrum)
        elif mode == "phase":
            freq_map = torch.angle(spectrum)
        else:
            raise ValueError(f"Unsupported fft mode: {mode}")
        row_profile = freq_map.mean(dim=-1)
        col_profile = freq_map.mean(dim=-2)
        return torch.cat([row_profile, col_profile], dim=-1)

    def forward(
        self, images: torch.Tensor, labels: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        gray_images = images.mean(dim=1, keepdim=True)
        if labels is None:
            split_point = gray_images.shape[-2] // 2
            upper_region = gray_images[:, :, :split_point, :]
            lower_region = gray_images[:, :, split_point:, :]
            upper_region = F.pad(upper_region, (0, 0, 0, gray_images.shape[-2] - upper_region.shape[-2]))
            lower_region = F.pad(lower_region, (0, 0, split_point, 0))
        else:
            upper_mask, lower_mask = self._split_masks(labels.float())
            upper_region = gray_images * upper_mask
            lower_region = gray_images * lower_mask

        upper_descriptor = self._fft_descriptor(upper_region.squeeze(1), mode="amplitude")
        lower_descriptor = self._fft_descriptor(lower_region.squeeze(1), mode="phase")
        upper_query = self.upper_proj(upper_descriptor)
        lower_query = self.lower_proj(lower_descriptor)
        return upper_query, lower_query


class SharedPromptRefiner(nn.Module):
    def __init__(self, embed_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.context_fuser = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.scale_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.Sigmoid(),
        )
        self.prompt_norm = nn.LayerNorm(embed_dim)
        self.prompt_mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
        )
        self.context_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        shared_prompt: torch.Tensor,
        current_context: torch.Tensor,
        replay_context: torch.Tensor,
    ) -> torch.Tensor:
        fused_context = self.context_fuser(torch.cat([current_context, replay_context], dim=-1))
        scale = self.scale_proj(fused_context).unsqueeze(1)
        modulated_prompt = shared_prompt * scale
        norm_prompt = self.prompt_norm(modulated_prompt)
        prompt_delta = self.prompt_mlp(norm_prompt)
        context_delta = self.context_proj(fused_context).unsqueeze(1)
        refined_prompt = shared_prompt + self.dropout(prompt_delta) + context_delta
        return refined_prompt


class HeteroPromptGNNLayer(nn.Module):
    def __init__(self, embed_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        self.self_proj = nn.Linear(embed_dim, embed_dim)
        self.uu_proj = nn.Linear(embed_dim, embed_dim)
        self.ll_proj = nn.Linear(embed_dim, embed_dim)
        self.ul_proj = nn.Linear(embed_dim, embed_dim)
        self.context_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def _normalize_relation(self, relation_scores: torch.Tensor) -> torch.Tensor:
        denom = relation_scores.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return relation_scores / denom

    def forward(
        self,
        node_features: torch.Tensor,
        base_affinity: torch.Tensor,
        relation_masks: dict,
        replay_context: torch.Tensor,
    ) -> torch.Tensor:
        norm_nodes = self.norm(node_features)
        uu_adj = self._normalize_relation(base_affinity * relation_masks["uu"])
        ll_adj = self._normalize_relation(base_affinity * relation_masks["ll"])
        ul_adj = self._normalize_relation(base_affinity * relation_masks["ul"])

        messages = (
            torch.matmul(uu_adj, self.uu_proj(norm_nodes))
            + torch.matmul(ll_adj, self.ll_proj(norm_nodes))
            + torch.matmul(ul_adj, self.ul_proj(norm_nodes))
        )
        context_bias = self.context_proj(replay_context).unsqueeze(1)
        updates = self.self_proj(norm_nodes) + messages + context_bias
        refined = node_features + self.dropout(self.out_proj(self.activation(updates)))
        return refined


class HeteroPromptGraphBlock(nn.Module):
    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.gnn1 = HeteroPromptGNNLayer(embed_dim)
        self.gnn2 = HeteroPromptGNNLayer(embed_dim)
        self.ffn_norm = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim, embed_dim),
        )
        self.dropout = nn.Dropout(0.1)

    def _build_relation_masks(self, batch_size: int, upper_count: int, lower_count: int, device: torch.device):
        total = upper_count + lower_count
        uu = torch.zeros(batch_size, total, total, device=device)
        ll = torch.zeros(batch_size, total, total, device=device)
        ul = torch.zeros(batch_size, total, total, device=device)
        uu[:, :upper_count, :upper_count] = 1.0
        ll[:, upper_count:, upper_count:] = 1.0
        ul[:, :upper_count, upper_count:] = 1.0
        ul[:, upper_count:, :upper_count] = 1.0
        return {"uu": uu, "ll": ll, "ul": ul}

    def forward(
        self,
        upper_nodes: torch.Tensor,
        lower_nodes: torch.Tensor,
        replay_context: torch.Tensor,
        task_context: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        node_features = torch.cat([upper_nodes, lower_nodes], dim=1)
        normalized_nodes = F.normalize(node_features, dim=-1)
        base_affinity = torch.softmax(
            torch.matmul(normalized_nodes, normalized_nodes.transpose(1, 2)), dim=-1
        )
        combined_context = replay_context + task_context
        relation_masks = self._build_relation_masks(
            node_features.shape[0], upper_nodes.shape[1], lower_nodes.shape[1], node_features.device
        )
        refined = self.gnn1(node_features, base_affinity, relation_masks, combined_context)
        refined = self.gnn2(refined, base_affinity, relation_masks, combined_context)
        refined = refined + self.dropout(self.ffn(self.ffn_norm(refined)))
        upper_refined, lower_refined = torch.split(
            refined, [upper_nodes.shape[1], lower_nodes.shape[1]], dim=1
        )
        return upper_refined, lower_refined

# l2p prompt
class Prompt(nn.Module):
    def __init__(self, length=5, embed_dim=768, embedding_key='mean', prompt_init='uniform', prompt_pool=False, 
                 prompt_key=False, pool_size=None, top_k=None, batchwise_prompt=False, prompt_key_init='uniform',):
        super().__init__()

        self.length = length
        self.embed_dim = embed_dim
        self.prompt_pool = prompt_pool
        self.embedding_key = embedding_key
        self.prompt_init = prompt_init
        self.prompt_key = prompt_key
        self.pool_size = pool_size
        self.top_k = top_k
        self.batchwise_prompt = batchwise_prompt

        if self.prompt_pool:
            prompt_pool_shape = (pool_size, length, embed_dim)
            if prompt_init == 'zero':
                self.prompt = nn.Parameter(torch.zeros(prompt_pool_shape))
            elif prompt_init == 'uniform':
                self.prompt = nn.Parameter(torch.randn(prompt_pool_shape))
                nn.init.uniform_(self.prompt, -1, 1)
        
        # if using learnable prompt keys
        if prompt_key:
            key_shape = (pool_size, embed_dim)
            if prompt_key_init == 'zero':
                self.prompt_key = nn.Parameter(torch.zeros(key_shape))
            elif prompt_key_init == 'uniform':
                self.prompt_key = nn.Parameter(torch.randn(key_shape))
                nn.init.uniform_(self.prompt_key, -1, 1)
        else:
            # else use mean of prompt as key
            # only compatible with prompt, not prefix
            prompt_mean = torch.mean(self.prompt, dim=1)
            self.prompt_key = prompt_mean
    
    def l2_normalize(self, x, dim=None, epsilon=1e-12):
        """Normalizes a given vector or matrix."""
        square_sum = torch.sum(x ** 2, dim=dim, keepdim=True)
        x_inv_norm = torch.rsqrt(torch.maximum(square_sum, torch.tensor(epsilon, device=x.device)))
        return x * x_inv_norm
    
    def forward(self, x_embed, prompt_mask=None, cls_features=None):
        out = dict()
        if self.prompt_pool:
            if self.embedding_key == 'mean':
                x_embed_mean = torch.mean(x_embed, dim=1)
            elif self.embedding_key == 'max':
                x_embed_mean = torch.max(x_embed, dim=1)[0]
            elif self.embedding_key == 'mean_max':
                x_embed_mean = torch.max(x_embed, dim=1)[0] + 2 * torch.mean(x_embed, dim=1)
            elif self.embedding_key == 'cls':
                if cls_features is None:
                    x_embed_mean = torch.max(x_embed, dim=1)[0] # B, C
                else:
                    x_embed_mean = cls_features
            else:
                raise NotImplementedError("Not supported way of calculating embedding keys!")

            prompt_norm = self.l2_normalize(self.prompt_key, dim=1) # Pool_size, C
            x_embed_norm = self.l2_normalize(x_embed_mean, dim=1) # B, C

            similarity = torch.matmul(x_embed_norm, prompt_norm.t()) # B, Pool_size
            
            if prompt_mask is None:
                _, idx = torch.topk(similarity, k=self.top_k, dim=1) # B, top_k
                if self.batchwise_prompt:
                    prompt_id, id_counts = torch.unique(idx, return_counts=True, sorted=True)
                    # In jnp.unique, when the 'size' is specified and there are fewer than the indicated number of elements,
                    # the remaining elements will be filled with 'fill_value', the default is the minimum value along the specified dimension.
                    # Unless dimension is specified, this will be flattend if it is not already 1D.
                    if prompt_id.shape[0] < self.pool_size:
                        prompt_id = torch.cat([prompt_id, torch.full((self.pool_size - prompt_id.shape[0],), torch.min(idx.flatten()), device=prompt_id.device)])
                        id_counts = torch.cat([id_counts, torch.full((self.pool_size - id_counts.shape[0],), 0, device=id_counts.device)])
                    _, major_idx = torch.topk(id_counts, k=self.top_k) # top_k
                    major_prompt_id = prompt_id[major_idx] # top_k
                    # expand to batch
                    idx = major_prompt_id.expand(x_embed.shape[0], -1) # B, top_k
            else:
                idx = prompt_mask # B, top_k

            batched_prompt_raw = self.prompt[idx] # B, top_k, length, C
            batch_size, top_k, length, c = batched_prompt_raw.shape
            batched_prompt = batched_prompt_raw.reshape(batch_size, top_k * length, c) # B, top_k * length, C
            # print("ccccccccccccccccccccccccccccccc")
            # print(batched_prompt.shape)
            out['prompt_idx'] = idx

            # Debugging, return sim as well
            out['prompt_norm'] = prompt_norm
            out['x_embed_norm'] = x_embed_norm
            out['similarity'] = similarity

            # Put pull_constraint loss calculation inside
            batched_key_norm = prompt_norm[idx] # B, top_k, C
            out['selected_key'] = batched_key_norm
            x_embed_norm = x_embed_norm.unsqueeze(1) # B, 1, C
            sim = batched_key_norm * x_embed_norm # B, top_k, C
            reduce_sim = torch.sum(sim) / x_embed.shape[0] # Scalar

            out['reduce_sim'] = reduce_sim
        else:
            if self.prompt_init == 'zero':
                self.prompt = nn.Parameter(torch.zeros(self.length, self.embed_dim))
            elif self.prompt_init == 'uniform':
                self.prompt = nn.Parameter(torch.randn(self.length, self.embed_dim))
                nn.init.uniform_(self.prompt)
            batched_prompt = self.prompt.unsqueeze(0).expand(x_embed.shape[0], -1, -1)
        
        # The input with the prompt concatenated to the front. [B, prompt+token, C]
        out['total_prompt_len'] = batched_prompt.shape[1]
        out['prompted_embedding'] = torch.cat([batched_prompt, x_embed], dim=1)
        # print("bbbbbbbbbbbbbbbb")
        # print(batched_prompt.shape)
        # print(x_embed.shape)
        return out

class TaskClassifier(nn.Module):
    def __init__(self, layer_sizes, token_len=10, dropout_rate=0.1):
        """ layer_sizes
        """
        super(TaskClassifier, self).__init__()
        self.cls_token = nn.Parameter(torch.randn(1, token_len, 256))  # cls token default length is 768

        layers = []
        if len(layer_sizes) >= 3:
            for i in range(len(layer_sizes) - 3):
                layers.append(nn.Linear(layer_sizes[i], layer_sizes[i+1]))  # add linear layer
                layers.append(nn.ReLU())  # add ReLU activation
                layers.append(nn.Dropout(dropout_rate))  # add dropout layer
        layers.append(nn.Linear(layer_sizes[-2], layer_sizes[-1])) 

        self.classifier_head = nn.Sequential(*layers)  # combine all layers

    def forward(self, inputs):
        # cls_token = self.cls_token.expand(inputs.shape[0], -1)  # expand cls token to batch size
        # inputs = torch.cat([cls_token, inputs], axis=1)  # cat cls token to the front
        inputs = inputs.flatten(1)
        logits = self.classifier_head(inputs)  # forward pass
        return logits

# This class and its supporting functions below lightly adapted from the ViTDet backbone available at: https://github.com/facebookresearch/detectron2/blob/main/detectron2/modeling/backbone/vit.py # noqa

class Adapter_Layer(nn.Module):
    def __init__(self, embed_dim, mlp_ratio=0.25, norm_layer = nn.LayerNorm, skip_connect=True):
        super().__init__()
        self.skip_connect = skip_connect
        hidden_dim = int(embed_dim * mlp_ratio)
        self.norm = norm_layer(embed_dim)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.channel = nn.Sequential(
                nn.Linear(embed_dim, hidden_dim, bias=False),
                nn.ReLU(),
                nn.Linear(hidden_dim, embed_dim, bias=False),
                nn.Sigmoid()
        )

        self.spatial = nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim, kernel_size=3, stride=2, padding=1, bias=False),
                nn.ReLU(),
                nn.ConvTranspose2d(embed_dim, embed_dim, kernel_size=4, stride=2, padding=1, bias=False),
                nn.ReLU(),
        )
        
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                
    def forward(self, x):
        #x -> （B, H, W, C）-> （B, C, H, W）
        x = x.permute(0,3,1,2)
        B, C, _, _ = x.size()
        x_channel = self.channel(self.avg_pool(x).view(B, C)).view(B, C, 1, 1) * x
        x_spatial = self.spatial(x_channel)
        
        if self.skip_connect:
            x = x + x_spatial
        else:
            x = x_spatial
        #（B, C, H, W） -> (B, H, W, C)
        x = x.permute(0,2,3,1)
        return self.norm(x)
 
 
class LoRA_Layer(nn.Module):
    def __init__(self, embed_dim, rank=4, alpha=1.0, dropout=0.0):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        self.lora_A = nn.Linear(embed_dim, rank, bias=False)
        self.lora_B = nn.Linear(rank, embed_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        # x shape: (B, H, W, C)
        lora_out = self.lora_B(self.dropout(self.lora_A(x)))
        return lora_out * self.scaling    

class Block(nn.Module):
    # ... 原有构造函数参数保持不变，新增 lora 参数
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        norm_layer: nn.Module = nn.LayerNorm,
        act_layer: nn.Module = nn.GELU,
        use_rel_pos: bool = False,
        rel_pos_zero_init: bool = True,
        window_size: int = 0,
        attn_drop=0.,
        drop=0.,
        input_size: tuple = None,
        adapter: bool = False,
        lora_rank: int = 4,
        lora_alpha: float = 1.0,
        lora_dropout: float = 0.0,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.adapter = adapter
        # self.attn = Attention(
        #     dim,
        #     num_heads=num_heads,
        #     qkv_bias=qkv_bias,
        #     use_rel_pos=use_rel_pos,
        #     rel_pos_zero_init=rel_pos_zero_init,
        #     input_size=input_size if window_size == 0 else (window_size, window_size),
        # )
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.norm2 = norm_layer(dim)
        self.mlp = MLPBlock(embedding_dim=dim, mlp_dim=int(dim * mlp_ratio), act=act_layer)
        self.window_size = window_size

        if self.adapter:
            self.Adapter = Adapter_Layer(dim)
#            self.LoRA = LoRA_Layer(dim, rank=lora_rank, alpha=lora_alpha, dropout=lora_dropout)

    def forward(self, x: torch.Tensor, prompt=None) -> torch.Tensor:
        shortcut = x
        x = self.norm1(x)
        # print("qqqqqqqqqqqqqqqqqqqqqqqqq")
        # print(x.shape)
        # if self.window_size > 0:
        #     H, W = x.shape[1], x.shape[2]
        #     x, pad_hw = window_partition(x, self.window_size)

        x = self.attn(x, prompt)

        # if self.window_size > 0:
        #     x = window_unpartition(x, self.window_size, pad_hw, (H, W))

        x = shortcut + x

        if self.adapter:
            x_norm = self.norm2(x)
            x = x + self.mlp(x_norm) + self.Adapter(x_norm)
        else:
            x = x + self.mlp(self.norm2(x))

        return x


class ImageEncoderViT(nn.Module):
    def __init__(
        self,
        img_size: int = 1024,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        out_chans: int = 256,
        prompt_rows: int = 5,
        qkv_bias: bool = True,
        norm_layer: Type[nn.Module] = nn.LayerNorm,
        act_layer: Type[nn.Module] = nn.GELU,
        use_abs_pos: bool = True,
        use_rel_pos: bool = False,
        rel_pos_zero_init: bool = True,
        window_size: int = 0,
        global_attn_indexes: Tuple[int, ...] = (),
        adapter_train = False,
        num_centers: int = 6,
    ) -> None:
        super().__init__()
        self.img_size = img_size

        self.patch_embed = PatchEmbed(
            kernel_size=(patch_size, patch_size),
            stride=(patch_size, patch_size),
            in_chans=in_chans,
            embed_dim=embed_dim,
        )

        self.pos_embed: Optional[nn.Parameter] = None
        if use_abs_pos:
            self.pos_embed = nn.Parameter(
                torch.zeros(1, img_size // patch_size, img_size // patch_size, embed_dim)
            )

        self.blocks = nn.ModuleList()
        for i in range(depth):
            use_adapter = False
            # # From the sixth block to use Adapter
            # if adapter_train and i >= 0:
            #     use_adapter = True

            block = Block(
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
                adapter=use_adapter,
            )
            self.blocks.append(block)

        self.neck = nn.Sequential(
            nn.Conv2d(
                embed_dim,
                out_chans,
                kernel_size=1,
                bias=False,
            ),
            LayerNorm2d(out_chans),
            nn.Conv2d(
                out_chans,
                out_chans,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            LayerNorm2d(out_chans),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        ## l2prompt
        self.use_prompt_mask = True
        # self.prompt = Prompt(length=8, embed_dim=embed_dim, embedding_key="cls", prompt_init='uniform',
        #         prompt_pool=True, prompt_key=True, pool_size=10, top_k=4, batchwise_prompt=True, 
        #         prompt_key_init='uniform',)

        ## dualprompt 
        # self.patch_embed = embed_layer(img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        self.norm = norm_layer(embed_dim)
        self.pos_drop = nn.Dropout(p=0.)
        self.use_g_prompt = True
        self.use_e_prompt = True
        self.use_prefix_tune_for_g_prompt = True
        self.use_prefix_tune_for_e_prompt = True
        self.num_centers = max(1, num_centers)
        self.e_prompt_layer_idx = [2, 3, 4]
        num_e_prompt = len(self.e_prompt_layer_idx) if self.e_prompt_layer_idx is not None else 0
        prompt_pool_size = max(10, self.num_centers * 4)
        self.upper_e_prompt = EPrompt(length=8, embed_dim=embed_dim, embedding_key="cls", prompt_init='uniform',
                prompt_pool=True, prompt_key=True, pool_size=prompt_pool_size, top_k=4, batchwise_prompt=True,
                prompt_key_init='uniform', num_layers=num_e_prompt, use_prefix_tune_for_e_prompt=True,
                num_heads=num_heads, same_key_value=False)
        self.lower_e_prompt = EPrompt(length=8, embed_dim=embed_dim, embedding_key="cls", prompt_init='uniform',
                prompt_pool=True, prompt_key=True, pool_size=prompt_pool_size, top_k=4, batchwise_prompt=True,
                prompt_key_init='uniform', num_layers=num_e_prompt, use_prefix_tune_for_e_prompt=True,
                num_heads=num_heads, same_key_value=False)
        self.g_prompt_layer_idx = [0, 1]
        g_prompt_length = 5
        num_g_prompt = len(self.g_prompt_layer_idx) if self.g_prompt_layer_idx is not None else 0
        g_prompt_shape=(num_g_prompt, 2, g_prompt_length, num_heads, embed_dim // num_heads)
        ## 初始化 share_prompt
        self.g_prompt = nn.Parameter(torch.randn(g_prompt_shape))
        nn.init.uniform_(self.g_prompt, -1, 1)
        self.region_query_builder = RegionQueryBuilder(img_size, embed_dim)
        self.hetero_prompt_graphs = nn.ModuleList(
            [HeteroPromptGraphBlock(embed_dim) for _ in range(num_e_prompt)]
        )
        self.center_embedding = nn.Embedding(self.num_centers, embed_dim)
        self.upper_center_classifier = nn.Linear(embed_dim, self.num_centers)
        self.lower_center_classifier = nn.Linear(embed_dim, self.num_centers)

    def _build_task_prompt_mask(self, x: torch.Tensor, task_id: int, prompt_module: EPrompt) -> Optional[torch.Tensor]:
        start = task_id * prompt_module.top_k
        end = (task_id + 1) * prompt_module.top_k
        single_prompt_mask = torch.arange(start, end).to(x.device)
        prompt_mask = single_prompt_mask.unsqueeze(0).expand(x.shape[0], -1)
        if end > prompt_module.pool_size:
            return None
        return prompt_mask

    def _merge_expert_prompts(self, upper_prompt: torch.Tensor, lower_prompt: torch.Tensor) -> torch.Tensor:
        if self.use_prefix_tune_for_e_prompt:
            return torch.cat([upper_prompt, lower_prompt], dim=2)
        return torch.cat([upper_prompt, lower_prompt], dim=2)

    def _center_index(self, task_id: int, device: torch.device) -> torch.Tensor:
        center_idx = max(task_id - 1, 0)
        center_idx = min(center_idx, self.num_centers - 1)
        return torch.tensor(center_idx, device=device, dtype=torch.long)

    def _prompt_raw_to_nodes(self, prompt_raw: torch.Tensor) -> torch.Tensor:
        # prompt_raw: [2, B, top_k, length, num_heads, head_dim]
        prompt_raw = prompt_raw.permute(1, 2, 0, 3, 4, 5).contiguous()
        batch_size, top_k, dual, length, num_heads, head_dim = prompt_raw.shape
        node_features = prompt_raw.mean(dim=(2, 3)).reshape(batch_size, top_k, num_heads * head_dim)
        return node_features

    def _pool_raw_to_nodes(
        self, pool_prompt_raw: torch.Tensor, batch_size: int, center_embed: torch.Tensor
    ) -> torch.Tensor:
        # pool_prompt_raw: [2, pool_size, length, num_heads, head_dim]
        pool_prompt_raw = pool_prompt_raw.permute(1, 0, 2, 3, 4).contiguous()
        pool_size, dual, length, num_heads, head_dim = pool_prompt_raw.shape
        pool_nodes = pool_prompt_raw.mean(dim=(1, 2)).reshape(pool_size, num_heads * head_dim)
        return pool_nodes.unsqueeze(0).expand(batch_size, -1, -1) + center_embed.unsqueeze(1)

    def _nodes_to_prompt_delta(self, node_delta: torch.Tensor, prompt_raw: torch.Tensor) -> torch.Tensor:
        # node_delta: [B, top_k, embed_dim], prompt_raw: [2, B, top_k, length, num_heads, head_dim]
        dual, batch_size, top_k, length, num_heads, head_dim = prompt_raw.shape
        node_delta = node_delta.view(batch_size, top_k, num_heads, head_dim)
        node_delta = node_delta.unsqueeze(2).unsqueeze(3).expand(batch_size, top_k, dual, length, num_heads, head_dim)
        node_delta = node_delta.permute(2, 0, 1, 3, 4, 5).contiguous()
        return node_delta

    def _nodes_to_pool_delta(self, node_delta: torch.Tensor, pool_prompt_raw: torch.Tensor) -> torch.Tensor:
        # node_delta: [B, pool_size, embed_dim], pool_prompt_raw: [2, pool_size, length, num_heads, head_dim]
        dual, pool_size, length, num_heads, head_dim = pool_prompt_raw.shape
        node_delta = node_delta.view(node_delta.shape[0], pool_size, num_heads, head_dim)
        node_delta = node_delta.unsqueeze(2).unsqueeze(3).expand(
            node_delta.shape[0], pool_size, dual, length, num_heads, head_dim
        )
        node_delta = node_delta.permute(0, 2, 1, 3, 4, 5).contiguous()
        return node_delta

    def _gather_selected_nodes(self, pool_nodes: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        gather_idx = idx.unsqueeze(-1).expand(-1, -1, pool_nodes.shape[-1])
        return torch.gather(pool_nodes, 1, gather_idx)

    def _gather_selected_prompt_raw(self, pool_prompt_raw: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        # pool_prompt_raw: [B, 2, pool_size, length, num_heads, head_dim]
        pool_prompt_raw = pool_prompt_raw.permute(0, 2, 1, 3, 4, 5).contiguous()
        gather_idx = idx.view(idx.shape[0], idx.shape[1], 1, 1, 1, 1).expand(
            -1, -1, pool_prompt_raw.shape[2], pool_prompt_raw.shape[3], pool_prompt_raw.shape[4], pool_prompt_raw.shape[5]
        )
        selected = torch.gather(pool_prompt_raw, 1, gather_idx)
        return selected.permute(2, 0, 1, 3, 4, 5).contiguous()

    def _build_replay_context(
        self,
        upper_queries: torch.Tensor,
        lower_queries: torch.Tensor,
        sample_types: Optional[list],
        center_embed: torch.Tensor,
    ) -> torch.Tensor:
        if sample_types is None:
            return center_embed
        replay_mask = torch.tensor(
            [sample_type != "current" for sample_type in sample_types],
            device=upper_queries.device,
            dtype=torch.bool,
        )
        if replay_mask.any():
            replay_context = torch.cat([upper_queries[replay_mask], lower_queries[replay_mask]], dim=0).mean(dim=0, keepdim=True)
            replay_context = replay_context.expand(upper_queries.shape[0], -1)
            return replay_context
        return center_embed

    def _refine_region_prompts(
        self,
        upper_prompt_raw: torch.Tensor,
        lower_prompt_raw: torch.Tensor,
        upper_idx: torch.Tensor,
        lower_idx: torch.Tensor,
        layer_idx: int,
        center_embed: torch.Tensor,
        replay_context: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        return upper_prompt_raw, lower_prompt_raw, {}
       
    def forward(
        self,
        x: torch.Tensor,
        task_id=-1,
        cls_features=None,
        train=False,
        return_aux=False,
        labels: Optional[torch.Tensor] = None,
        sample_types: Optional[list] = None,
    ):
        imbed6 = None
        input_images = x
        x = self.patch_embed(x)
        # print(x.shape)
        b, _, _, dim = x.size()
        x = x.reshape(b, -1, dim)

        if self.cls_token is not None:
            x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1)

        ##   prompt begin
        if self.use_g_prompt or self.use_e_prompt:
            center_idx = self._center_index(task_id, x.device)
            center_embed = self.center_embedding(center_idx).unsqueeze(0).expand(x.shape[0], -1)
            if labels is not None:
                labels = labels.float()
                if labels.shape[0] != input_images.shape[0]:
                    labels = labels[: input_images.shape[0]]
            upper_queries, lower_queries = self.region_query_builder(input_images, labels)
            upper_cls_features = upper_queries + center_embed
            lower_cls_features = lower_queries + center_embed
            replay_context = self._build_replay_context(
                upper_cls_features, lower_cls_features, sample_types, center_embed
            )
            upper_prompt_mask = None
            lower_prompt_mask = None

            g_prompt_counter = -1
            e_prompt_counter = -1
            graph_aux = {}

            upper_res = self.upper_e_prompt(x, prompt_mask=upper_prompt_mask, cls_features=upper_cls_features)
            lower_res = self.lower_e_prompt(x, prompt_mask=lower_prompt_mask, cls_features=lower_cls_features)

            upper_e_prompt = upper_res['batched_prompt']
            lower_e_prompt = lower_res['batched_prompt']
            upper_e_prompt_raw = upper_res['batched_prompt_raw']
            lower_e_prompt_raw = lower_res['batched_prompt_raw']
            upper_prompt_idx = upper_res['prompt_idx']
            lower_prompt_idx = lower_res['prompt_idx']

            for i, blk in enumerate(self.blocks):

                if i in self.g_prompt_layer_idx:

                    if self.use_prefix_tune_for_g_prompt:
                        g_prompt_counter += 1
                        # Prefix tunning, [B, 2, g_prompt_length, num_heads, embed_dim // num_heads]
                        idx = torch.tensor([g_prompt_counter] * x.shape[0]).to(x.device)
                        g_prompt = self.g_prompt[idx]
                    else:
                        g_prompt=None
                    # print("111111111111111111111")
                    # print(x.shape)
                    # print(g_prompt.shape)
                    x = blk(x, prompt=g_prompt)

                elif i in self.e_prompt_layer_idx:
                    e_prompt_counter += 1
                    if self.use_prefix_tune_for_e_prompt:
                        refined_upper_raw, refined_lower_raw, layer_aux = self._refine_region_prompts(
                            upper_e_prompt_raw[e_prompt_counter],
                            lower_e_prompt_raw[e_prompt_counter],
                            upper_prompt_idx,
                            lower_prompt_idx,
                            e_prompt_counter,
                            center_embed,
                            replay_context,
                        )
                        graph_aux = layer_aux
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
                        merged_e_prompt = self._merge_expert_prompts(
                            upper_prompt,
                            lower_prompt,
                        )
                        # Prefix tunning, [B, 2, top_k * e_prompt_length, num_heads, embed_dim // num_heads]
                        # Upper and lower expert prompts retrieve independently, then are fused before attention.
                        x = blk(x, prompt=merged_e_prompt)
                    else:
                        # Pommpt tunning, [B, top_k * e_prompt_length, embed_dim]
                        prompt = self._merge_expert_prompts(
                            upper_e_prompt[e_prompt_counter],
                            lower_e_prompt[e_prompt_counter],
                        )
                        x = torch.cat([prompt, x], dim=1)
                        x = blk(x)                    
                else:
                    x = blk(x)      
        # print(x.shape)
        x = x[:, 1:, :]                  # [B, 256, 768]
        x = x.transpose(1, 2).reshape(b, 768, 16, 16)
        x = self.neck(x)
        # x = self.norm(x)
        x = x.reshape(b, -1, 16)                     
        if return_aux:
            return x, graph_aux
        return x

class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, prompt):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)   # make torchscript happy (cannot use tensor as tuple)

        if prompt is not None:
            # prefix key, value
            prompt = prompt.permute(1, 0, 3, 2, 4).contiguous() # 2, B, num_heads, prompt_length, C // num_heads
            key_prefix = prompt[0] # B, num_heads, prompt_length, embed_dim // num_heads
            value_prefix = prompt[1] # B, num_heads, prompt_length, embed_dim // num_heads

            expected_shape = (B, self.num_heads, C // self.num_heads)
            
            assert (key_prefix.shape[0], key_prefix.shape[1], key_prefix.shape[3]) == expected_shape, f'key_prefix.shape: {key_prefix.shape} not match k.shape: {k.shape}'
            assert (value_prefix.shape[0], value_prefix.shape[1], value_prefix.shape[3]) == expected_shape, f'value_prefix.shape: {value_prefix.shape} not match v.shape: {v.shape}'

            k = torch.cat([key_prefix, k], dim=2)
            v = torch.cat([value_prefix, v], dim=2)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

# class Attention(nn.Module):
#     """Multi-head Attention block with relative position embeddings."""

#     def __init__(
#         self,
#         dim: int,
#         num_heads: int = 8,
#         qkv_bias: bool = True,
#         use_rel_pos: bool = False,
#         rel_pos_zero_init: bool = True,
#         input_size: Optional[Tuple[int, int]] = None,
#     ) -> None:
#         """
#         Args:
#             dim (int): Number of input channels.
#             num_heads (int): Number of attention heads.
#             qkv_bias (bool):  If True, add a learnable bias to query, key, value.
#             rel_pos (bool): If True, add relative positional embeddings to the attention map.
#             rel_pos_zero_init (bool): If True, zero initialize relative positional parameters.
#             input_size (tuple(int, int) or None): Input resolution for calculating the relative
#                 positional parameter size.
#         """
#         super().__init__()
#         self.num_heads = num_heads
#         head_dim = dim // num_heads
#         self.scale = head_dim**-0.5

#         self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
#         self.proj = nn.Linear(dim, dim)

#         self.use_rel_pos = use_rel_pos
#         if self.use_rel_pos:
#             assert (
#                 input_size is not None
#             ), "Input size must be provided if using relative positional encoding."
#             # initialize relative positional embeddings
#             self.rel_pos_h = nn.Parameter(torch.zeros(2 * input_size[0] - 1, head_dim))
#             self.rel_pos_w = nn.Parameter(torch.zeros(2 * input_size[1] - 1, head_dim))

#     def forward(self, x: torch.Tensor, *args) -> torch.Tensor:
#         B, H, W, _ = x.shape
#         # qkv with shape (3, B, nHead, H * W, C)
#         qkv = self.qkv(x).reshape(B, H * W, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
#         # q, k, v with shape (B * nHead, H * W, C)
#         q, k, v = qkv.reshape(3, B * self.num_heads, H * W, -1).unbind(0)

#         attn = (q * self.scale) @ k.transpose(-2, -1)

#         if self.use_rel_pos:
#             attn = add_decomposed_rel_pos(attn, q, self.rel_pos_h, self.rel_pos_w, (H, W), (H, W))

#         attn = attn.softmax(dim=-1)
#         x = (attn @ v).view(B, self.num_heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
#         x = self.proj(x)

#         return x


def window_partition(x: torch.Tensor, window_size: int) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """
    Partition into non-overlapping windows with padding if needed.
    Args:
        x (tensor): input tokens with [B, H, W, C].
        window_size (int): window size.

    Returns:
        windows: windows after partition with [B * num_windows, window_size, window_size, C].
        (Hp, Wp): padded height and width before partition
    """
    B, H, W, C = x.shape

    pad_h = (window_size - H % window_size) % window_size
    pad_w = (window_size - W % window_size) % window_size
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
    Hp, Wp = H + pad_h, W + pad_w

    x = x.view(B, Hp // window_size, window_size, Wp // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows, (Hp, Wp)


def window_unpartition(
    windows: torch.Tensor, window_size: int, pad_hw: Tuple[int, int], hw: Tuple[int, int]
) -> torch.Tensor:
    """
    Window unpartition into original sequences and removing padding.
    Args:
        windows (tensor): input tokens with [B * num_windows, window_size, window_size, C].
        window_size (int): window size.
        pad_hw (Tuple): padded height and width (Hp, Wp).
        hw (Tuple): original height and width (H, W) before padding.

    Returns:
        x: unpartitioned sequences with [B, H, W, C].
    """
    Hp, Wp = pad_hw
    H, W = hw
    B = windows.shape[0] // (Hp * Wp // window_size // window_size)
    x = windows.view(B, Hp // window_size, Wp // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, Hp, Wp, -1)

    if Hp > H or Wp > W:
        x = x[:, :H, :W, :].contiguous()
    return x


def get_rel_pos(q_size: int, k_size: int, rel_pos: torch.Tensor) -> torch.Tensor:
    """
    Get relative positional embeddings according to the relative positions of
        query and key sizes.
    Args:
        q_size (int): size of query q.
        k_size (int): size of key k.
        rel_pos (Tensor): relative position embeddings (L, C).

    Returns:
        Extracted positional embeddings according to relative positions.
    """
    max_rel_dist = int(2 * max(q_size, k_size) - 1)
    # Interpolate rel pos if needed.
    if rel_pos.shape[0] != max_rel_dist:
        # Interpolate rel pos.
        rel_pos_resized = F.interpolate(
            rel_pos.reshape(1, rel_pos.shape[0], -1).permute(0, 2, 1),
            size=max_rel_dist,
            mode="linear",
        )
        rel_pos_resized = rel_pos_resized.reshape(-1, max_rel_dist).permute(1, 0)
    else:
        rel_pos_resized = rel_pos

    # Scale the coords with short length if shapes for q and k are different.
    q_coords = torch.arange(q_size)[:, None] * max(k_size / q_size, 1.0)
    k_coords = torch.arange(k_size)[None, :] * max(q_size / k_size, 1.0)
    relative_coords = (q_coords - k_coords) + (k_size - 1) * max(q_size / k_size, 1.0)

    return rel_pos_resized[relative_coords.long()]


def add_decomposed_rel_pos(
    attn: torch.Tensor,
    q: torch.Tensor,
    rel_pos_h: torch.Tensor,
    rel_pos_w: torch.Tensor,
    q_size: Tuple[int, int],
    k_size: Tuple[int, int],
) -> torch.Tensor:
    """
    Calculate decomposed Relative Positional Embeddings from :paper:`mvitv2`.
    https://github.com/facebookresearch/mvit/blob/19786631e330df9f3622e5402b4a419a263a2c80/mvit/models/attention.py   # noqa B950
    Args:
        attn (Tensor): attention map.
        q (Tensor): query q in the attention layer with shape (B, q_h * q_w, C).
        rel_pos_h (Tensor): relative position embeddings (Lh, C) for height axis.
        rel_pos_w (Tensor): relative position embeddings (Lw, C) for width axis.
        q_size (Tuple): spatial sequence size of query q with (q_h, q_w).
        k_size (Tuple): spatial sequence size of key k with (k_h, k_w).

    Returns:
        attn (Tensor): attention map with added relative positional embeddings.
    """
    q_h, q_w = q_size
    k_h, k_w = k_size
    Rh = get_rel_pos(q_h, k_h, rel_pos_h)
    Rw = get_rel_pos(q_w, k_w, rel_pos_w)

    B, _, dim = q.shape
    r_q = q.reshape(B, q_h, q_w, dim)

    # r_q = r_q.to(torch.float) #todo   opt_level="O2" 模式下需要注释
    r_q = r_q.to(Rh.dtype) #todo
    
    rel_h = torch.einsum("bhwc,hkc->bhwk", r_q, Rh)
    rel_w = torch.einsum("bhwc,wkc->bhwk", r_q, Rw)

    attn = (
        attn.view(B, q_h, q_w, k_h, k_w) + rel_h[:, :, :, :, None] + rel_w[:, :, :, None, :]
    ).view(B, q_h * q_w, k_h * k_w)

    return attn


class PatchEmbed(nn.Module):
    """
    Image to Patch Embedding.
    """

    def __init__(
        self,
        kernel_size: Tuple[int, int] = (16, 16),
        stride: Tuple[int, int] = (16, 16),
        padding: Tuple[int, int] = (0, 0),
        in_chans: int = 3,
        embed_dim: int = 768,
    ) -> None:
        """
        Args:
            kernel_size (Tuple): kernel size of the projection layer.
            stride (Tuple): stride of the projection layer.
            padding (Tuple): padding size of the projection layer.
            in_chans (int): Number of input image channels.
            embed_dim (int):  embed_dim (int): Patch embedding dimension.
        """
        super().__init__()

        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=kernel_size, stride=stride, padding=padding
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        # B C H W -> B H W C
        x = x.permute(0, 2, 3, 1)
        return x
