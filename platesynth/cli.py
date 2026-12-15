"""Dòng lệnh: python -m platesynth generate | check | preview"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np


def cmd_generate(args) -> int:
    from .export import generate_dataset

    start = time.perf_counter()
    stats = generate_dataset(Path(args.out), args.n, args.val, args.seed, args.task, args.hard,
                             Path(args.backgrounds) if args.backgrounds else None,
                             (args.width, args.height), progress=True)
    took = time.perf_counter() - start
    for split, s in stats.items():
        print(f"{split}: {s.get('images', 0)} ảnh, {s.get('plates', 0)} biển số")
    print(f"Xong trong {took:.1f} s -> {args.out}")
    return 0


def cmd_check(args) -> int:
    from .qa import KIND_TEXT, SEVERITY, check_dataset, write_html

    report = check_dataset(Path(args.dataset), min_box_px=args.min_box_px)
    for split, s in report.summary().items():
        print(f"{split}: {s.get('images', 0)} ảnh, {s.get('boxes', 0)} hộp")
    for kind, n in sorted(report.counts().items()):
        print(f"  [{'LỖI' if SEVERITY[kind] == 'error' else 'cảnh báo'}] {KIND_TEXT[kind]}: {n}")
    print(f"{len(report.errors)} lỗi, {len(report.warnings)} cảnh báo")
    if args.report:
        write_html(report, Path(args.report))
        print(f"Báo cáo: {args.report}")
    return 1 if (args.strict and report.errors) else 0


def cmd_preview(args) -> int:
    """Ghép vài ảnh mẫu (có vẽ nhãn) thành một ảnh lưới để xem nhanh."""
    from .scene import SceneConfig, generate_sample

    tiles = []
    for i in range(args.n):
        s = generate_sample(np.random.default_rng([args.seed, i]), SceneConfig(hard=args.hard))
        img = s.image.copy()
        for p in s.plates:
            cv2.polylines(img, [p.polygon.astype(np.int32)], True, (0, 255, 0), 2)
            x0, y0, _, _ = p.bbox
            cv2.putText(img, p.text, (int(x0), max(14, int(y0) - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 255, 0), 2)
        tiles.append(cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA))
    cols = 3
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])
    cv2.imwrite(args.out, grid)
    print(f"Đã lưu {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="platesynth", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="Sinh dataset biển số giả lập")
    g.add_argument("--out", required=True)
    g.add_argument("--n", type=int, default=1000)
    g.add_argument("--val", type=float, default=0.2)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--task", choices=["detect", "segment"], default="detect")
    g.add_argument("--hard", action="store_true", help="Nhiễu/mờ mạnh, biển nhỏ: làm tập kiểm thử khó")
    g.add_argument("--backgrounds", help="Thư mục ảnh nền thật (tuỳ chọn)")
    g.add_argument("--width", type=int, default=640)
    g.add_argument("--height", type=int, default=480)
    g.set_defaults(func=cmd_generate)

    c = sub.add_parser("check", help="Kiểm tra chất lượng một dataset YOLO")
    c.add_argument("dataset")
    c.add_argument("--report", help="Đường dẫn file HTML báo cáo")
    c.add_argument("--min-box-px", type=float, default=6)
    c.add_argument("--strict", action="store_true", help="Thoát mã 1 nếu có lỗi (dùng trong CI)")
    c.set_defaults(func=cmd_check)

    v = sub.add_parser("preview", help="Xuất ảnh lưới các mẫu có vẽ nhãn")
    v.add_argument("--out", default="preview.jpg")
    v.add_argument("--n", type=int, default=6)
    v.add_argument("--seed", type=int, default=0)
    v.add_argument("--hard", action="store_true")
    v.set_defaults(func=cmd_preview)

    args = p.parse_args(argv)
    return args.func(args)
