"""Export semantic GT connected-component boxes, not instance annotations."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

CLASSES = ["background", "person", "cable", "tube", "indicator",
           "electrical equipment", "electronic equipment", "mining equipment",
           "rail area", "support equipment", "door", "tools and materials",
           "rescue equipment", "container", "metal fixture", "anchoring equipment"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root, out = args.root.resolve(), args.out
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    (out / "per_image").mkdir(parents=True)
    (out / "visualizations").mkdir()
    split = root / "ImageSets/Segmentation/train.txt"
    ids = split.read_text().split()
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate training IDs")
    val_ids = set((root / "ImageSets/Segmentation/val.txt").read_text().split())
    if set(ids) & val_ids:
        raise ValueError("Training/validation overlap")
    coco = {"info": {"description": "GT-derived semantic region boxes; not instance boxes",
                     "bbox_format": "COCO xywh; per-image xyxy uses exclusive upper bounds"},
            "images": [], "annotations": [],
            "categories": [{"id": i, "name": name} for i, name in enumerate(CLASSES) if i]}
    skipped, counts, image_counts, rows = [], Counter(), Counter(), []
    for image_id, name in enumerate(ids, 1):
        mask_path = root / "SegmentationClass" / f"{name}.png"
        rgb_path = next((root / "JPEGImages" / f"{name}{ext}" for ext in
                         (".jpg", ".jpeg", ".png", ".JPG")
                         if (root / "JPEGImages" / f"{name}{ext}").exists()), None)
        if not mask_path.exists() or rgb_path is None:
            skipped.append({"id": name, "reason": "missing RGB or GT",
                            "rgb_found": rgb_path is not None, "gt_found": mask_path.exists()})
            continue
        mask = np.asarray(Image.open(mask_path))
        rgb = Image.open(rgb_path).convert("RGB")
        if mask.ndim != 2 or rgb.size != (mask.shape[1], mask.shape[0]):
            raise ValueError(f"Invalid mask or unaligned dimensions: {name}")
        if not set(np.unique(mask)).issubset(set(range(16)) | {255}):
            raise ValueError(f"Unexpected label IDs: {name}")
        width, height = rgb.size
        coco["images"].append({"id": image_id, "file_name": rgb_path.name,
                               "width": width, "height": height})
        boxes = []
        draw = ImageDraw.Draw(rgb)
        for cls in range(1, 16):
            binary = (mask == cls).astype(np.uint8)
            if not binary.any():
                continue
            image_counts[cls] += 1
            n, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
            color = tuple(80 + ((cls * m) % 176) for m in (37, 71, 109))
            for component in range(1, n):
                x, y, w, h, area = map(int, stats[component])
                annotation_id = len(coco["annotations"]) + 1
                box = {"annotation_id": annotation_id, "category_id": cls,
                       "category": CLASSES[cls], "component_id": component,
                       "xyxy": [x, y, x + w, y + h], "bbox": [x, y, w, h],
                       "mask_area": area, "box_area": w * h,
                       "fill_ratio": area / (w * h)}
                boxes.append(box)
                counts[cls] += 1
                coco["annotations"].append({"id": annotation_id, "image_id": image_id,
                    "category_id": cls, "bbox": box["bbox"], "area": area,
                    "iscrowd": 0, "component_id": component, "box_area": w * h,
                    "fill_ratio": box["fill_ratio"]})
                rows.append({"image": name, **{k: box[k] for k in
                    ("category_id", "category", "component_id", "mask_area", "fill_ratio")},
                    "xmin": x, "ymin": y, "xmax_exclusive": x + w,
                    "ymax_exclusive": y + h})
                draw.rectangle((x, y, x + w - 1, y + h - 1), outline=color, width=2)
                if area >= 20:
                    label = f"{cls}: {CLASSES[cls]}"
                    pos = (x, max(0, y - 13))
                    draw.rectangle(draw.textbbox(pos, label), fill=(0, 0, 0))
                    draw.text(pos, label, fill=color)
        (out / "per_image" / f"{name}.json").write_text(json.dumps({
            "image": str(rgb_path), "gt": str(mask_path), "width": width,
            "height": height, "boxes": boxes}, indent=2))
        rgb.save(out / "visualizations" / f"{name}.jpg", quality=85)
        if image_id % 100 == 0:
            print(f"Processed {image_id}/{len(ids)}; boxes={len(rows)}", flush=True)
    (out / "boxes_coco.json").write_text(json.dumps(coco))
    fields = ["image", "category_id", "category", "component_id", "mask_area",
              "fill_ratio", "xmin", "ymin", "xmax_exclusive", "ymax_exclusive"]
    with (out / "boxes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = {"status": "complete", "source_root": str(root), "split": str(split),
               "listed_images": len(ids), "processed_images": len(coco["images"]),
               "total_boxes": len(rows), "skipped": skipped, "connectivity": 8,
               "minimum_component_area": 1, "exclude_labels": [0, 255],
               "annotation_type": "GT-derived semantic connected-component boxes, not instances",
               "per_class": {CLASSES[c]: {"images": image_counts[c], "boxes": counts[c]}
                             for c in range(1, 16)}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
