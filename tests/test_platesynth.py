import json
import re
from pathlib import Path

import cv2
import numpy as np

from platesynth.export import generate_dataset
from platesynth.plates import random_plate, render_plate
from platesynth.qa import check_dataset

PLATE_RE = re.compile(r"^\d{2}[A-Z]{1,2}-(\d{3}\.\d{2}|\d{4})$"            # dài 1 dòng
                      r"|^\d{2}[A-Z]{1,2} (\d{3}\.\d{2}|\d{4})$"          # ô tô 2 dòng
                      r"|^\d{2}-[A-Z]\d (\d{3}\.\d{2}|\d{4})$")           # xe máy


def test_random_plates_follow_vietnamese_formats():
    rng = np.random.default_rng(0)
    for _ in range(500):
        spec = random_plate(rng)
        assert PLATE_RE.match(spec.text), spec.text


def test_rendered_char_boxes_inside_plate():
    rng = np.random.default_rng(1)
    for _ in range(30):
        plate = render_plate(random_plate(rng), rng)
        w, h = plate.image.size
        expected = sum(c.isalnum() for c in plate.spec.text)
        assert len(plate.chars) == expected
        for _, (x0, y0, x1, y1) in plate.chars:
            assert 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h


def test_generated_dataset_is_consistent(tmp_path: Path):
    stats = generate_dataset(tmp_path, n=10, val_ratio=0.2, seed=3, size=(320, 240))
    assert stats["train"]["images"] == 8 and stats["val"]["images"] == 2

    report = check_dataset(tmp_path)
    assert report.errors == [], report.errors

    for split in ("train", "val"):
        coco = json.loads((tmp_path / "annotations" / f"instances_{split}.json").read_text(encoding="utf-8"))
        assert len(coco["images"]) == stats[split]["images"]
        assert len(coco["annotations"]) == stats[split].get("plates", 0)
        for ann in coco["annotations"]:
            x, y, w, h = ann["bbox"]
            assert w > 0 and h > 0 and len(ann["segmentation"][0]) == 8
            assert ann["attributes"]["text"]
        ocr = (tmp_path / "ocr" / split / "labels.tsv").read_text(encoding="utf-8").split("\n")
        assert len([r for r in ocr if r]) == stats[split].get("plates", 0)


def test_same_seed_gives_same_data(tmp_path: Path):
    generate_dataset(tmp_path / "a", n=3, seed=7, size=(320, 240))
    generate_dataset(tmp_path / "b", n=3, seed=7, size=(320, 240))
    for f in (tmp_path / "a" / "labels").rglob("*.txt"):
        assert f.read_text() == (tmp_path / "b" / f.relative_to(tmp_path / "a")).read_text()


def _write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_qa_finds_broken_labels(tmp_path: Path):
    _write(tmp_path / "data.yaml", "names:\n  0: plate\n")
    rng = np.random.default_rng(0)
    imgs = {}
    for split, name in [("train", "a"), ("train", "b"), ("train", "c"), ("val", "d")]:
        img = rng.integers(0, 255, (100, 200, 3), dtype=np.uint8)
        imgs[name] = img
        (tmp_path / "images" / split).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(tmp_path / "images" / split / f"{name}.png"), img)
    # d (val) là bản sao của a (train) -> rò rỉ dữ liệu
    cv2.imwrite(str(tmp_path / "images" / "val" / "d.png"), imgs["a"])

    _write(tmp_path / "labels/train/a.txt", "0 0.5 0.5 0.2 0.2\n0 0.5 0.5 0.2 0.2\n3 0.5 0.5 0.1 0.1\n")
    _write(tmp_path / "labels/train/b.txt", "0 0.95 0.5 0.2 0.2\n0 0.5 0.5 0 0.2\nabc\n0 0.5 0.5 0.01 0.01\n")
    # c không có nhãn; e là nhãn mồ côi
    _write(tmp_path / "labels/train/e.txt", "0 0.5 0.5 0.2 0.2\n")
    _write(tmp_path / "labels/val/d.txt", "0 0.5 0.5 0.2 0.2\n")

    kinds = check_dataset(tmp_path).counts()
    for kind in ["duplicate_box", "bad_class", "out_of_bounds", "zero_size", "bad_format",
                 "tiny_box", "missing_label", "orphan_label", "split_leak"]:
        assert kinds[kind] >= 1, (kind, kinds)
