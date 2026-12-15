"""Ghi dataset: YOLO (detect/segment), COCO 1.0 (nhập thẳng vào CVAT) và ảnh cắt cho OCR."""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .scene import Sample, SceneConfig, generate_sample, rectify

CLASS_NAMES = ["plate"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class SplitWriter:
    root: Path
    split: str
    task: str = "detect"  # detect | segment
    images: list = field(default_factory=list)
    annotations: list = field(default_factory=list)
    ocr_rows: list = field(default_factory=list)
    stats: Counter = field(default_factory=Counter)

    def __post_init__(self):
        for sub in ("images", "labels", "ocr"):
            (self.root / sub / self.split).mkdir(parents=True, exist_ok=True)

    def add(self, name: str, sample: Sample) -> None:
        h, w = sample.image.shape[:2]
        cv2.imwrite(str(self.root / "images" / self.split / f"{name}.jpg"), sample.image,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        image_id = len(self.images) + 1
        self.images.append({"id": image_id, "file_name": f"{name}.jpg", "width": w, "height": h})

        lines = []
        for k, plate in enumerate(sample.plates):
            x0, y0, x1, y1 = plate.bbox
            if self.task == "segment":
                coords = " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in plate.polygon)
                lines.append(f"0 {coords}")
            else:
                lines.append(f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} "
                             f"{(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}")

            self.annotations.append({
                "id": len(self.annotations) + 1,
                "image_id": image_id,
                "category_id": 1,
                "bbox": [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)],
                "area": round(float(cv2.contourArea(plate.polygon.astype(np.float32))), 2),
                "segmentation": [[round(float(v), 2) for v in plate.polygon.reshape(-1)]],
                "iscrowd": 0,
                # CVAT đọc trường attributes khi nhập COCO 1.0
                "attributes": {"text": plate.text, "layout": plate.layout, "color": plate.color,
                               "occluded": False},
            })

            crop_name = f"{name}_{k}.png"
            cv2.imwrite(str(self.root / "ocr" / self.split / crop_name), rectify(sample.image, plate))
            self.ocr_rows.append(f"{crop_name}\t{plate.text}")
            self.stats[f"layout:{plate.layout}"] += 1
            self.stats[f"color:{plate.color}"] += 1

        (self.root / "labels" / self.split / f"{name}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        self.stats["images"] += 1
        self.stats["plates"] += len(sample.plates)
        self.stats["empty_images"] += int(not sample.plates)

    def close(self) -> None:
        ann_dir = self.root / "annotations"
        ann_dir.mkdir(exist_ok=True)
        coco = {
            "info": {"description": f"PlateSynth {self.split}"},
            "licenses": [],
            "categories": [{"id": 1, "name": "plate", "supercategory": ""}],
            "images": self.images,
            "annotations": self.annotations,
        }
        (ann_dir / f"instances_{self.split}.json").write_text(
            json.dumps(coco, ensure_ascii=False), encoding="utf-8")
        (self.root / "ocr" / self.split / "labels.tsv").write_text(
            "\n".join(self.ocr_rows) + "\n", encoding="utf-8")


def generate_dataset(out: Path, n: int, val_ratio: float = 0.2, seed: int = 0,
                     task: str = "detect", hard: bool = False, backgrounds: Path | None = None,
                     size: tuple[int, int] = (640, 480), progress: bool = False) -> dict:
    """Sinh n ảnh, chia train/val, ghi mọi định dạng. Trả về thống kê."""
    out = Path(out)
    cfg = SceneConfig(width=size[0], height=size[1], hard=hard)
    bg_files = None
    if backgrounds:
        bg_files = sorted(p for p in Path(backgrounds).rglob("*") if p.suffix.lower() in IMAGE_EXTS)

    n_val = int(round(n * val_ratio))
    writers = {"train": SplitWriter(out, "train", task), "val": SplitWriter(out, "val", task)}
    for i in range(n):
        split = "val" if i >= n - n_val else "train"
        # Mỗi ảnh có seed riêng: sinh lại đúng ảnh i mà không phải sinh lại cả bộ
        rng = np.random.default_rng([seed, i])
        writers[split].add(f"{split}_{i:06d}", generate_sample(rng, cfg, bg_files))
        if progress and (i + 1) % 200 == 0:
            print(f"  {i + 1}/{n} ảnh")
    for wr in writers.values():
        wr.close()

    data_yaml = (f"# Sinh bởi PlateSynth (seed={seed}, hard={hard})\n"
                 f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
                 f"names:\n  0: plate\n")
    (out / "data.yaml").write_text(data_yaml, encoding="utf-8")
    stats = {split: dict(wr.stats) for split, wr in writers.items()}
    (out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return stats
