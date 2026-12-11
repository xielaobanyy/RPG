"""Train RPG on a sequential stream of sites."""

import argparse
import json
from pathlib import Path

from rpg.config import DEFAULT_CONFIG, load_args


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dry_run", action="store_true")
    options, overrides = parser.parse_known_args()
    args = load_args(options.config, overrides)
    if options.dry_run:
        print(json.dumps(vars(args), indent=2))
        return
    if args.device.startswith("cuda"):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Check the GPU and PyTorch installation.")
    if args.sam_checkpoint and not Path(args.sam_checkpoint).is_file():
        raise FileNotFoundError(args.sam_checkpoint)
    output = Path(args.work_dir)
    output.mkdir(parents=True, exist_ok=True)
    config_file = output / (args.run_name + "_config.json")
    if config_file.exists():
        raise FileExistsError("Choose a new --work_dir or --run_name: " + str(config_file))
    config_file.write_text(json.dumps(vars(args), indent=2) + "\n")
    from rpg.engine import main as train
    train(args)


if __name__ == "__main__":
    main()
