# RPG

Code for **RPG: Regional Replay Meets Prompt Graphs for Cross-Site Continual Intima-Media Segmentation**.

Shuo Gao, Jun Xue, Yang Chen, Jingyang Zhang, Meng Yang, and Guangquan Zhou.

RPG is a SAM-based framework for continual multi-site carotid intima-media
segmentation, consisting of three modules:

- **RFR:** Region-Aware Frequency Rehearsal.
- **HPC:** Heterogeneity-Guided Prompt Calibration.
- **GPH:** Gradient-Aligned Prompt Harmonization.

## Installation

```bash
conda create -n rpg python=3.9 -y
conda activate rpg
pip install torch==2.4.1 torchvision==0.19.1
pip install -r requirements.txt
```

## Data and Initialization

Place the site datasets under `data/`, with `image2label_train.json` and
`label2image_test.json` in each site directory. Configure the data path and site
order in `configs/rpg_vit_b.json`.

Place the pretrained SAM ViT-B checkpoint at
`checkpoints/sam_vit_b_01ec64.pth`.

## Training

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --config configs/rpg_vit_b.json \
  --data_path data \
  --sam_checkpoint checkpoints/sam_vit_b_01ec64.pth \
  --work_dir outputs/rpg_seed3407 \
  --run_name rpg
```

Configurations can be adjusted in `configs/rpg_vit_b.json` or overridden through
command-line arguments. Model checkpoints are saved to
`outputs/rpg_seed3407/models/rpg/`.

## Evaluation

Evaluate the final model:

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py \
  --checkpoint outputs/rpg_seed3407/models/rpg/domain6_sam_vit_b.pth \
  --data_path data \
  --task_idx 6 \
  --output_dir outputs/evaluation_final
```

Evaluate all learning stages to obtain FA, BWT, and FWT:

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py \
  --checkpoint_dir outputs/rpg_seed3407/models/rpg \
  --data_path data \
  --output_dir outputs/evaluation_matrix
```

Evaluation results are saved as `metrics.csv` and `metrics.json`.

## Acknowledgments

This implementation builds upon [SAM](https://github.com/facebookresearch/segment-anything)
and [SAM-Med2D](https://github.com/OpenGVLab/SAM-Med2D).
See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).

## Citation

```bibtex
@unpublished{gao_rpg,
  title = {RPG: Regional Replay Meets Prompt Graphs for Cross-Site Continual Intima-Media Segmentation},
  author = {Gao, Shuo and Xue, Jun and Chen, Yang and Zhang, Jingyang and Yang, Meng and Zhou, Guangquan},
  note = {Manuscript under submission}
}
```
