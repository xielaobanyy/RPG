"""Build portable manifests from already separated image and binary-mask folders."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site_dir", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], required=True)
    options = parser.parse_args()
    site = options.site_dir.resolve()
    images = site / "images" / options.split
    masks = site / "masks" / options.split
    suffixes = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    if not images.is_dir() or not masks.is_dir():
        parser.error("Expected images/<split> and masks/<split> directories")
    def index(directory):
        result = {}
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.suffix.lower() in suffixes:
                if path.stem in result:
                    raise ValueError("Duplicate file stem: " + path.stem)
                result[path.stem] = path
        return result
    image_map, mask_map = index(images), index(masks)
    if not image_map or image_map.keys() != mask_map.keys():
        raise ValueError("Image and mask stems must match one-to-one, and must not be empty")
    image2label, label2image = {}, {}
    for stem, image in image_map.items():
        mask = mask_map[stem]
        image_key, mask_key = image.relative_to(site).as_posix(), mask.relative_to(site).as_posix()
        image2label[image_key] = [mask_key]
        label2image[mask_key] = image_key
    destinations = [(site / f"image2label_{options.split}.json", image2label),
                    (site / f"label2image_{options.split}.json", label2image)]
    for path, _ in destinations:
        if path.exists():
            raise FileExistsError("Manifest already exists: " + str(path))
    for path, content in destinations:
        path.write_text(json.dumps(content, indent=2) + "\n")
    print(f"Wrote {len(image2label)} pairs for {site.name}/{options.split}")


if __name__ == "__main__":
    main()
