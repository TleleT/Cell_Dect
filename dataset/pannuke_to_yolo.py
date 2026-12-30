"""Convert the original three-fold PanNuke arrays to YOLO detection data.

Default split follows the PanNuke paper's first published split:
Fold 1 -> train, Fold 2 -> val, Fold 3 -> test.
Each nonzero instance ID in one of the first five mask channels becomes
one YOLO bounding box. The source arrays are read-only and never modified.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


CLASS_NAMES = ["Neoplastic", "Inflammatory", "Connective", "Dead", "Epithelial"]
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = Path("/data/txl/datasets/PanNuke/extracted")
DEFAULT_OUTPUT = PROJECT_ROOT / "datasets" / "PanNuke"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE,
                        help="Directory containing fold_1, fold_2 and fold_3 (default: %(default)s)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="Output dataset directory (default: %(default)s)")
    parser.add_argument("--jpeg-quality", type=int, default=95,
                        help="JPEG quality from 1 to 100; use --image-format png for lossless output")
    parser.add_argument("--image-format", choices=("jpg", "png"), default="jpg",
                        help="Converted image format (default: jpg)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate source arrays and report counts without writing images or labels")
    return parser.parse_args()


def fold_paths(source: Path, fold: int) -> tuple[Path, Path, Path]:
    base = source / f"fold_{fold}" / f"Fold {fold}"
    return (
        base / f"images/fold{fold}/images.npy",
        base / f"masks/fold{fold}/masks.npy",
        base / f"images/fold{fold}/types.npy",
    )


def image_to_uint8(array: np.ndarray) -> np.ndarray:
    """Convert a PanNuke RGB image to uint8 without changing its range silently."""
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"Expected HxWx3 RGB image, got shape {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("Image contains NaN or infinite values")
    if array.min() < 0 or array.max() > 255:
        raise ValueError(f"Image values outside [0, 255]: min={array.min()}, max={array.max()}")
    if array.max() <= 1:
        array = array * 255
    return np.rint(array).astype(np.uint8)


def instance_boxes(mask: np.ndarray) -> tuple[list[str], list[int]]:
    """Return normalized YOLO rows and per-class instance counts for HxWx6 mask."""
    if mask.ndim != 3 or mask.shape[-1] < 5:
        raise ValueError(f"Expected HxWx6 PanNuke mask, got shape {mask.shape}")
    height, width = mask.shape[:2]
    rows: list[str] = []
    counts = [0] * len(CLASS_NAMES)
    for class_id in range(len(CLASS_NAMES)):
        channel = mask[:, :, class_id]
        ids = np.unique(channel)
        ids = ids[ids != 0]
        counts[class_id] = len(ids)
        for instance_id in ids:
            ys, xs = np.nonzero(channel == instance_id)
            if not len(xs):
                continue
            # Pixel coordinates are converted to continuous box edges. Clamp
            # to the image bounds, then normalize as YOLO xywh.
            x1, x2 = int(xs.min()), int(xs.max()) + 1
            y1, y2 = int(ys.min()), int(ys.max()) + 1
            xc = ((x1 + x2) / 2) / width
            yc = ((y1 + y2) / 2) / height
            bw = (x2 - x1) / width
            bh = (y2 - y1) / height
            rows.append(f"{class_id} {xc:.8f} {yc:.8f} {bw:.8f} {bh:.8f}")
    return rows, counts


def yaml_text(output: Path, image_format: str) -> str:
    # Use relative paths so the dataset can be moved with the repository.
    names = ", ".join(f"{i}: {name}" for i, name in enumerate(CLASS_NAMES))
    return (
        f"path: {output.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        f"nc: {len(CLASS_NAMES)}\n"
        f"names: {{{names}}}\n"
        f"# Images are {image_format.upper()}; labels are YOLO normalized xywh.\n"
    )


def main() -> None:
    args = parse_args()
    if not 1 <= args.jpeg_quality <= 100:
        raise SystemExit("--jpeg-quality must be between 1 and 100")
    source = args.source.resolve()
    output = args.output.resolve()
    if source == output or source in output.parents:
        # Output nested under source is intentional (default); only forbid
        # replacing a source fold or writing output over the source root.
        if output == source:
            raise SystemExit("Output directory must not be the source directory")
    splits = {1: "train", 2: "val", 3: "test"}
    summary: dict[str, object] = {
        "source": str(source), "output": str(output), "classes": CLASS_NAMES,
        "split_rule": "fold1=train, fold2=val, fold3=test",
        "image_format": args.image_format, "folds": {},
    }
    for fold, split in splits.items():
        image_path, mask_path, types_path = fold_paths(source, fold)
        for path in (image_path, mask_path, types_path):
            if not path.is_file():
                raise FileNotFoundError(f"Missing PanNuke array: {path}")
        images = np.load(image_path, mmap_mode="r")
        masks = np.load(mask_path, mmap_mode="r")
        tissue_types = np.load(types_path, mmap_mode="r")
        if len(images) != len(masks) or len(images) != len(tissue_types):
            raise ValueError(f"Fold {fold}: image/mask/type counts differ")
        if images.ndim != 4 or images.shape[-1] != 3:
            raise ValueError(f"Fold {fold}: unexpected image shape {images.shape}")
        if masks.ndim != 4 or masks.shape[-1] < 5 or masks.shape[:3] != images.shape[:3]:
            raise ValueError(f"Fold {fold}: unexpected mask shape {masks.shape}")

        class_totals = np.zeros(5, dtype=np.int64)
        empty_images = 0
        image_dir = output / "images" / split
        label_dir = output / "labels" / split
        if not args.dry_run:
            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)
        ext = "jpg" if args.image_format == "jpg" else "png"
        for index in range(len(images)):
            rows, counts = instance_boxes(masks[index])
            class_totals += counts
            empty_images += not rows
            if args.dry_run:
                continue
            stem = f"fold{fold}_{index:04d}"
            rgb = image_to_uint8(np.asarray(images[index]))
            image = Image.fromarray(rgb, mode="RGB")
            if ext == "jpg":
                image.save(image_dir / f"{stem}.jpg", quality=args.jpeg_quality, subsampling=0)
            else:
                image.save(image_dir / f"{stem}.png")
            # Empty label files are required for negative images.
            (label_dir / f"{stem}.txt").write_text("\n".join(rows), encoding="utf-8")
        summary["folds"][split] = {
            "fold": fold, "images": len(images), "instances_per_class": {
                name: int(class_totals[i]) for i, name in enumerate(CLASS_NAMES)
            },
            "empty_images": int(empty_images),
        }
        print(f"Fold {fold} -> {split}: {len(images)} images, "
              f"{int(class_totals.sum())} boxes, {empty_images} empty labels")
    if not args.dry_run:
        output.mkdir(parents=True, exist_ok=True)
        (output / "pannuke.yaml").write_text(yaml_text(output, args.image_format), encoding="utf-8")
        (output / "conversion_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"Dataset YAML: {output / 'pannuke.yaml'}")
    else:
        print("Dry run complete; no files written.")


if __name__ == "__main__":
    main()
