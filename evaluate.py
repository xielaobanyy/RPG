"""Evaluate saved continual checkpoints with the reference metric aggregation."""

import argparse
import csv
import json
from pathlib import Path

from rpg.config import DEFAULT_CONFIG, load_args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--checkpoint_dir", type=Path,
                        help="Directory containing domain1...domain6_sam_vit_b.pth")
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--task_idx", type=int, default=6)
    parser.add_argument("--centers", nargs="+",
                        help="Default: the six training-stream sites")
    parser.add_argument("--batch_size", type=int, default=64)
    options = parser.parse_args()
    if options.batch_size < 1:
        parser.error("--batch_size must be positive")
    from rpg import engine
    from rpg.data import TestingDataset
    from rpg.utils import FocalDiceloss_IoULoss
    import torch
    from torch.utils.data import DataLoader

    args = load_args(options.config, ["--data_path", options.data_path,
                                     "--device", options.device])
    args.sam_checkpoint = None
    args.imt_region_source = "coarse"
    if not 1 <= options.task_idx <= len(args.trainsets_order):
        parser.error("--task_idx must be within the configured site order")
    engine.set_seed(args.seed)
    centers = options.centers or args.trainsets_order
    stages = (range(1, len(args.trainsets_order) + 1) if options.checkpoint_dir
              else [options.task_idx])
    options.output_dir.mkdir(parents=True, exist_ok=False)
    args.work_dir = str(options.output_dir)
    model = engine.sam_model_registry[args.model_type](args)
    model.image_encoder = engine.build_dualprompt_image_encoder(args)
    model = model.to(args.device)
    criterion = FocalDiceloss_IoULoss()
    matrix, rows = {}, []
    for stage in stages:
        checkpoint = (options.checkpoint_dir / f"domain{stage}_sam_vit_b.pth"
                      if options.checkpoint_dir else options.checkpoint)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        matrix[stage] = {}
        for center_index, center in enumerate(centers, start=1):
            dataset = TestingDataset(str(Path(options.data_path) / center),
                                     image_size=args.image_size, return_ori_mask=True)
            if not len(dataset):
                raise ValueError("Empty evaluation split: " + center)
            loader = DataLoader(dataset, batch_size=options.batch_size,
                                shuffle=False, num_workers=0)
            _, totals = engine.validate_one_epoch(args, model, loader, criterion, stage)
            metrics = dict(zip(args.metrics, [float(v / len(loader)) for v in totals]))
            matrix[stage][center_index] = metrics
            rows.append({"stage": stage, "center": center, **metrics})
        fieldnames = list(rows[0])
        with (options.output_dir / "metrics.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    final = matrix[max(matrix)]
    report = {
        "config": vars(args),
        "checkpoint": str(options.checkpoint or options.checkpoint_dir),
        "batch_size": options.batch_size,
        "aggregation": "equal mean of batch means per site; equal mean of sites for FA",
        "routing": "predicted coarse mask",
        "matrix": matrix,
        "final_average": {metric: sum(row[metric] for row in final.values()) / len(final)
                          for metric in args.metrics},
    }
    if options.checkpoint_dir and centers == args.trainsets_order:
        report["continual_metrics"] = {
            metric: engine.compute_cl_metrics(matrix, metric) for metric in args.metrics
        }
    (options.output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["final_average"], indent=2))


if __name__ == "__main__":
    main()
