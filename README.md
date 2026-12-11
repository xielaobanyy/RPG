# RPG

## Regional Replay Meets Prompt Graphs for Cross-Site Continual Intima-Media Segmentation

Code release for **RPG: Regional Replay Meets Prompt Graphs for Cross-Site
Continual Intima-Media Segmentation**.

Shuo Gao, Jun Xue, Yang Chen, Jingyang Zhang, Meng Yang, and Guangquan Zhou.

RPG addresses sequential multi-site carotid intima-media segmentation with
regional shared and site-specific prefix prompts in a SAM ViT-B backbone.
Its three components are:

- **RFR - Region-Aware Frequency Rehearsal:** retains historical LIB-amplitude
  and MAB-phase prototypes for frequency-level context and image-level replay.
- **HPC - Heterogeneity-Guided Prompt Calibration:** calibrates site-specific
  prompts through heterogeneous intra-region and cross-region graph propagation.
- **GPH - Gradient-Aligned Prompt Harmonization:** incorporates aligned replay
  gradients and attenuates conflicting current-site shared-prompt gradients.

This repository contains the online prototype-replay implementation used by the
final reference experiment. It does not require precomputed amplitude/phase
augmentation folders. The legacy internal name `SRPO` refers to manuscript GPH;
the public training entry accepts `--enable_gph`.

## Installation

Use Python 3.9 or 3.10 and a CUDA-capable PyTorch installation for training.
From the repository root:

```bash
conda create -n rpg python=3.9 -y
conda activate rpg
pip install torch==2.4.1 torchvision==0.19.1
pip install -r requirements.txt
python smoke_test.py
```

Select the appropriate CUDA wheel for your system when installing PyTorch.
`smoke_test.py` uses synthetic inputs on CPU and requires no dataset or weights.

## Data Preparation

Images and annotations are not distributed in this repository. Obtain the public
CUBS datasets from their providers. The private external datasets are not included.
Preserve the patient-disjoint partitions used in the study when reproducing its
results; the utility below builds manifests but does not create patient splits.

Prepare each site with binary masks (0/1 or 0/255). Corresponding images and
masks must have matching filename stems:

```text
data/
  data1/
    images/train/example.png
    images/test/example.png
    masks/train/example.png
    masks/test/example.png
    image2label_train.json
    label2image_test.json
  data2/
  data3/
  data6/
  data5/
  data4/
```

Generate manifests separately for each site's existing split:

```bash
python scripts/prepare_manifest.py --site_dir data/data1 --split train
python scripts/prepare_manifest.py --site_dir data/data1 --split test
```

Training manifest (`image2label_train.json`):

```json
{"images/train/example.png": ["masks/train/example.png"]}
```

Evaluation manifest (`label2image_test.json`):

```json
{"masks/test/example.png": "images/test/example.png"}
```

Relative paths resolve against the manifest directory; absolute paths are also
supported. The default sequential order is:

| Manuscript site | A | B | C | D | E | F |
| --- | --- | --- | --- | --- | --- | --- |
| Data directory | data1 | data2 | data3 | data6 | data5 | data4 |

The original patient split manifests are not bundled, so newly generated splits
do not guarantee the same numerical results.

## Pretrained Weights

Place the original SAM ViT-B initialization file at
`checkpoints/sam_vit_b_01ec64.pth`, or supply its path with `--sam_checkpoint`.
The implementation is adapted from SAM/SAM-Med2D. The recorded experiment uses
the checkpoint with this filename; it should not be described as a verified
medical-pretrained checkpoint solely on the basis of the surrounding framework.

Trained RPG weights are not included. No public trained-weight download is
configured in this release. Checkpoints belong in GitHub Releases or external
storage rather than the source repository.

## Training

The default configuration reproduces the settings of the final reference run:

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --config configs/rpg_vit_b.json \
  --data_path data \
  --sam_checkpoint checkpoints/sam_vit_b_01ec64.pth \
  --work_dir outputs/rpg_seed3407 \
  --run_name rpg
```

Inspect the resolved arguments without training:

```bash
python train.py --config configs/rpg_vit_b.json --dry_run
```

Command-line arguments override configuration values. Training writes the resolved
configuration, logs, and `models/rpg/domain{1..6}_sam_vit_b.pth` under `--work_dir`.
Use a new output directory/run name for a new experiment.

Key settings: seed 3407; 256 x 256 input; Adam with learning rate 5e-5; current-site
batch size 64; 50 epochs maximum per site with early-stopping patience 5; RFR replay
batch cap 8; HPC depth 2; GPH coefficients 0.1 and 0.75 with alignment threshold 0.3.
Shared prompts enter blocks [0, 1], and site-specific prompts enter blocks [2, 3, 4].

The implementation trains all model parameters at the first site; from the second site,
only the prompt namespace (including HPC/query projections) and encoder neck
are trainable. See [reproducibility notes](docs/REPRODUCIBILITY.md) for implementation details.

Start from site 1 for the default experiment. RFR prototype memory is held in
memory across sites and is not included in the model state dictionary. The
legacy `--prefill_rfr_memory` recovery option rereads previous training sites;
it is not an exact resume or a no-historical-data continual-learning protocol.

## Evaluation

Evaluate the final checkpoint on all six sites:

```bash
python evaluate.py \
  --checkpoint checkpoints/domain6_sam_vit_b.pth \
  --data_path data --task_idx 6 \
  --output_dir outputs/evaluation_final
```

Reconstruct the full train-test matrix and FA/BWT/FWT from all six checkpoints:

```bash
python evaluate.py \
  --checkpoint_dir outputs/rpg_seed3407/models/rpg \
  --data_path data --output_dir outputs/evaluation_matrix
```

The evaluation writes `metrics.csv` and `metrics.json`, uses strict checkpoint
loading and predicted coarse-mask routing, and reports distance metrics in pixels
at the original image resolution. The specified stage selects the current-site
prompt; the stage-6 model uses that prompt for every evaluated site, as in the
reference trainer. No external point or box prompt is consumed by the decoder.

To evaluate additional sites, use `--centers site_g site_h` with the same manifest
format. For mixed original image dimensions use `--batch_size 1`; the reference
batch size of 64 requires collatable image/mask dimensions and weights batches
equally, including a shorter final batch. Changing batch size can change metrics.

## Reference Results

Final full-model results on Sites A-F, verified against the saved run log:

| Metric | A | B | C | D | E | F | FA | BWT | FWT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DSC (%) | 81.41 | 80.68 | 77.82 | 82.37 | 82.46 | 79.66 | 80.74 | -1.34 | 79.41 |
| HD95 (pixels) | 13.7411 | 19.6487 | 23.2328 | 10.6897 | 13.2686 | 21.2921 | 16.9788 | 0.7242 | 20.6411 |

The manuscript displays HD95 FA as 16.97. This release retains the recorded
16.9788 value instead of silently altering the result. Machine-readable metrics
are in [results/reference_metrics.json](results/reference_metrics.json).

## Code Layout

```text
train.py                     Configuration-based continual training entry
evaluate.py                  Checkpoint evaluation and continual metrics
smoke_test.py                Synthetic module/gradient and optional weight checks
configs/rpg_vit_b.json       Final full-model configuration
rpg/engine.py               Prompts, RFR memory, HPC, GPH and training loop
rpg/data.py                 Dataset loading and portable manifest paths
rpg/metrics.py              DSC, IoU, HD95 and ASD
rpg/utils.py                Transforms, losses and training helpers
segment_anything/           Required adapted SAM implementation
scripts/prepare_manifest.py Manifest generation for pre-split data
results/                    Recorded reference metrics and source provenance
docs/REPRODUCIBILITY.md      Protocol and packaging changes
```

## Acknowledgments and License

Built upon [SAM](https://github.com/facebookresearch/segment-anything),
[SAM-Med2D](https://github.com/OpenGVLab/SAM-Med2D), and the prefix-prompt
implementation in the original research workspace. Existing source copyright
headers and the [Apache-2.0 license](LICENSE) are retained. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation

```bibtex
@unpublished{gao_rpg,
  title = {RPG: Regional Replay Meets Prompt Graphs for Cross-Site Continual Intima-Media Segmentation},
  author = {Gao, Shuo and Xue, Jun and Chen, Yang and Zhang, Jingyang and Yang, Meng and Zhou, Guangquan},
  note = {Manuscript under submission}
}
```
