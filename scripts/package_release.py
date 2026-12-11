"""Create a source-only ZIP; exclude model weights, data and generated outputs."""

import argparse
from pathlib import Path
import zipfile


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=root.parent / "RPG_submission.zip")
    args = parser.parse_args()
    excluded_dirs = {".git", "__pycache__", ".pytest_cache", ".venv", "data",
                     "checkpoints", "outputs", ".idea", ".vscode", "wandb"}
    excluded_suffixes = {".pth", ".pt", ".ckpt", ".npy", ".npz", ".log", ".zip",
                         ".pyc", ".pyo"}
    paths = [path for path in sorted(root.rglob("*"))
             if path.is_file() and not path.is_symlink()
             and not any(part in excluded_dirs for part in path.relative_to(root).parts)
             and path.suffix not in excluded_suffixes and path.name != ".env"]
    with zipfile.ZipFile(args.output, "x", zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, Path("RPG") / path.relative_to(root))
    print(f"Packaged {len(paths)} files: {args.output}")


if __name__ == "__main__":
    main()
