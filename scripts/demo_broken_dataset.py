"""Tạo bản sao dataset có cài sẵn các lỗi gán nhãn thường gặp, để minh hoạ công cụ kiểm tra.

  python scripts/demo_broken_dataset.py data/synth data/broken
  python -m platesynth check data/broken --report docs/qa_report_broken.html
"""
import shutil
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
if dst.exists():
    shutil.rmtree(dst)
rng = np.random.default_rng(0)
shutil.copy(src / "data.yaml", dst.mkdir(parents=True) or dst / "data.yaml")
for split, n in [("train", 160), ("val", 40)]:
    (dst / "images" / split).mkdir(parents=True)
    (dst / "labels" / split).mkdir(parents=True)
    for img in sorted((src / "images" / split).glob("*.jpg"))[:n]:
        shutil.copy(img, dst / "images" / split / img.name)
        shutil.copy(src / "labels" / split / f"{img.stem}.txt", dst / "labels" / split / f"{img.stem}.txt")

labels = sorted((dst / "labels" / "train").glob("*.txt"))
def edit(path, fn):
    lines = [l for l in path.read_text().splitlines() if l]
    if lines:
        path.write_text("\n".join(fn(lines)) + "\n")

for p in labels[0:5]:    # nhầm lớp
    edit(p, lambda ls: ["1" + ls[0][1:]] + ls[1:])
for p in labels[5:10]:   # hộp lệch ra ngoài ảnh
    edit(p, lambda ls: [f"0 0.98 {ls[0].split()[2]} 0.2 {ls[0].split()[4]}"] + ls[1:])
for p in labels[10:14]:  # gán nhãn 2 lần cùng một biển
    edit(p, lambda ls: ls + [ls[0]])
for p in labels[14:17]:  # bấm nhầm tạo hộp siêu nhỏ
    edit(p, lambda ls: ls + ["0 0.5 0.5 0.004 0.006"])
for p in labels[17:20]:  # quên lưu nhãn
    p.unlink()
# Ảnh train bị copy nhầm sang val -> rò rỉ dữ liệu, điểm val bị "đẹp giả"
for img in sorted((dst / "images" / "train").glob("*.jpg"))[30:33]:
    shutil.copy(img, dst / "images" / "val" / f"leak_{img.name}")
    shutil.copy(dst / "labels" / "train" / f"{img.stem}.txt", dst / "labels" / "val" / f"leak_{img.stem}.txt")
print("Đã tạo", dst)
