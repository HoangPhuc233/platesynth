"""Huấn luyện YOLOv8n phát hiện biển số chỉ bằng dữ liệu giả lập, rồi đánh giá trên tập val và tập khó.

Cần cài thêm: pip install ultralytics
Ví dụ:
  python scripts/train_yolo.py --data data/synth/data.yaml --hard data/hard_test/data.yaml --epochs 20
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "1")  # không gửi thống kê, không tự tải gì


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--hard", help="data.yaml của tập kiểm thử khó (tuỳ chọn)")
    p.add_argument("--model", default="yolov8n.yaml", help="yolov8n.yaml = học từ đầu; yolov8n.pt = dùng trọng số có sẵn")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--imgsz", type=int, default=416)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="docs/metrics.json")
    args = p.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=args.device, workers=4, plots=False, project="runs", name="plate",
                exist_ok=True, seed=0, verbose=False)
    best = Path(model.trainer.best)
    model = YOLO(best)

    results = {"model": args.model, "epochs": args.epochs, "imgsz": args.imgsz, "weights": str(best)}
    for name, data in [("val", args.data), ("hard_test", args.hard)]:
        if not data:
            continue
        m = model.val(data=data, split="val", imgsz=args.imgsz, device=args.device, plots=False,
                      verbose=False)
        results[name] = {
            "precision": round(float(m.box.mp), 4),
            "recall": round(float(m.box.mr), 4),
            "mAP50": round(float(m.box.map50), 4),
            "mAP50_95": round(float(m.box.map), 4),
            "inference_ms_per_image": round(float(m.speed["inference"]), 2),
        }
        print(name, results[name])

    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Đã lưu {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
