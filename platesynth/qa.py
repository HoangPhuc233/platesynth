"""Kiểm tra chất lượng dataset YOLO trước khi huấn luyện, xuất báo cáo HTML.

Dùng được cho mọi dataset YOLO (kể cả export từ CVAT), không chỉ dữ liệu do PlateSynth sinh ra.
"""
from __future__ import annotations

import base64
import hashlib
import html
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Mức độ: error = phải sửa trước khi huấn luyện, warning = nên xem lại
KIND_TEXT = {
    "unreadable_image": "Không đọc được ảnh",
    "orphan_label": "File nhãn không có ảnh tương ứng",
    "missing_label": "Ảnh không có file nhãn",
    "bad_format": "Dòng nhãn sai định dạng",
    "bad_class": "Mã lớp không tồn tại",
    "out_of_bounds": "Toạ độ nằm ngoài ảnh",
    "zero_size": "Hộp có kích thước bằng 0",
    "tiny_box": "Hộp quá nhỏ",
    "duplicate_box": "Hai hộp gần như trùng nhau",
    "duplicate_image": "Ảnh trùng lặp",
    "split_leak": "Ảnh trùng giữa train và val (rò rỉ dữ liệu)",
}
SEVERITY = {
    "unreadable_image": "error", "orphan_label": "error", "bad_format": "error",
    "bad_class": "error", "out_of_bounds": "error", "zero_size": "error",
    "missing_label": "warning", "tiny_box": "warning", "duplicate_box": "warning",
    "duplicate_image": "warning", "split_leak": "error",
}


@dataclass
class Issue:
    kind: str
    file: str
    detail: str = ""

    @property
    def severity(self) -> str:
        return SEVERITY[self.kind]


@dataclass
class Box:
    cls: int
    xyxy: tuple[float, float, float, float]  # chuẩn hoá 0–1


@dataclass
class ImageRecord:
    path: Path
    split: str
    width: int = 0
    height: int = 0
    boxes: list[Box] = field(default_factory=list)


@dataclass
class Report:
    root: Path
    names: dict[int, str]
    records: list[ImageRecord]
    issues: list[Issue]

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "warning"]

    def counts(self) -> Counter:
        return Counter(i.kind for i in self.issues)

    def summary(self) -> dict:
        per_split = defaultdict(lambda: Counter())
        for r in self.records:
            per_split[r.split]["images"] += 1
            per_split[r.split]["boxes"] += len(r.boxes)
            per_split[r.split]["empty"] += int(not r.boxes)
            for b in r.boxes:
                per_split[r.split][f"class:{self.names.get(b.cls, b.cls)}"] += 1
        return {s: dict(c) for s, c in per_split.items()}


def _parse_label_line(line: str) -> tuple[int, list[float]] | None:
    parts = line.split()
    try:
        cls = int(parts[0])
        values = [float(v) for v in parts[1:]]
    except (ValueError, IndexError):
        return None
    if len(values) == 4 or (len(values) >= 6 and len(values) % 2 == 0):
        return cls, values
    return None


def _to_xyxy(values: list[float]) -> tuple[float, float, float, float]:
    if len(values) == 4:  # cx cy w h
        cx, cy, w, h = values
        return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    xs, ys = values[0::2], values[1::2]  # đa giác (segment)
    return min(xs), min(ys), max(xs), max(ys)


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _dhash(img: np.ndarray) -> int:
    """Difference hash 64 bit: ảnh giống nhau (kể cả khác nén/kích thước) cho hash gần nhau."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def _find_splits(root: Path) -> dict[str, Path]:
    images = root / "images"
    if images.is_dir():
        subdirs = {p.name: p for p in images.iterdir() if p.is_dir()}
        return subdirs or {"all": images}
    return {"all": root}


def _load_names(root: Path) -> dict[int, str]:
    for candidate in (root / "data.yaml", root / "dataset.yaml"):
        if candidate.exists():
            data = yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}
            names = data.get("names", {})
            if isinstance(names, list):
                return dict(enumerate(names))
            return {int(k): v for k, v in names.items()}
    classes = root / "classes.txt"  # định dạng YOLO 1.1 của CVAT
    if classes.exists():
        return dict(enumerate(l.strip() for l in classes.read_text(encoding="utf-8").splitlines() if l.strip()))
    return {}


def _label_dir(image_dir: Path) -> Path:
    parts = list(image_dir.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts)
    return image_dir


def check_dataset(root: Path, min_box_px: float = 6, dup_iou: float = 0.9,
                  near_dup_bits: int = 2) -> Report:
    root = Path(root)
    names = _load_names(root)
    issues: list[Issue] = []
    records: list[ImageRecord] = []
    hashes: list[tuple[int, str, ImageRecord]] = []

    for split, image_dir in sorted(_find_splits(root).items()):
        label_dir = _label_dir(image_dir)
        image_paths = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        stems = {p.stem for p in image_paths}

        if label_dir.is_dir():
            for lab in sorted(label_dir.glob("*.txt")):
                if lab.stem not in stems and lab.name != "classes.txt":
                    issues.append(Issue("orphan_label", str(lab.relative_to(root))))

        for img_path in image_paths:
            rel = str(img_path.relative_to(root))
            img = cv2.imread(str(img_path))
            if img is None:
                issues.append(Issue("unreadable_image", rel))
                continue
            rec = ImageRecord(img_path, split, img.shape[1], img.shape[0])
            records.append(rec)
            hashes.append((_dhash(img), hashlib.md5(img_path.read_bytes()).hexdigest(), rec))

            lab = label_dir / f"{img_path.stem}.txt"
            if not lab.exists():
                issues.append(Issue("missing_label", rel))
                continue
            for n, line in enumerate(lab.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                parsed = _parse_label_line(line)
                where = f"{lab.relative_to(root)}:{n}"
                if parsed is None:
                    issues.append(Issue("bad_format", where, line.strip()[:60]))
                    continue
                cls, values = parsed
                if names and cls not in names or cls < 0:
                    issues.append(Issue("bad_class", where, f"lớp {cls}"))
                box = _to_xyxy(values)
                # Kiểm tra cả cạnh hộp: tâm nằm trong ảnh nhưng hộp vẫn có thể lòi ra ngoài
                if any(v < -1e-3 or v > 1 + 1e-3 for v in (*values, *box)):
                    issues.append(Issue("out_of_bounds", where,
                                        "x0,y0,x1,y1 = " + ", ".join(f"{v:.3f}" for v in box)))
                bw, bh = (box[2] - box[0]) * rec.width, (box[3] - box[1]) * rec.height
                if bw <= 0 or bh <= 0:
                    issues.append(Issue("zero_size", where))
                elif min(bw, bh) < min_box_px:
                    issues.append(Issue("tiny_box", where, f"{bw:.1f}x{bh:.1f} px"))
                rec.boxes.append(Box(cls, box))

            for i in range(len(rec.boxes)):
                for j in range(i + 1, len(rec.boxes)):
                    a, b = rec.boxes[i], rec.boxes[j]
                    if a.cls == b.cls and _iou(a.xyxy, b.xyxy) > dup_iou:
                        issues.append(Issue("duplicate_box", rel, f"hộp {i + 1} và {j + 1}"))

    # Ảnh trùng: cùng md5, hoặc dhash lệch <= near_dup_bits
    if hashes:
        h = np.array([x[0] for x in hashes], dtype=np.uint64)
        for i in range(len(hashes) - 1):
            dist = np.bitwise_count(h[i] ^ h[i + 1:])
            for j in np.nonzero(dist <= near_dup_bits)[0] + i + 1:
                a, b = hashes[i][2], hashes[j][2]
                same_file = hashes[i][1] == hashes[j][1]
                kind = "split_leak" if a.split != b.split else "duplicate_image"
                detail = f"{'giống hệt' if same_file else 'gần giống'}: {b.path.relative_to(root)}"
                issues.append(Issue(kind, str(a.path.relative_to(root)), detail))

    return Report(root, names, records, issues)


# ---------------- báo cáo HTML ----------------

def _thumb(rec: ImageRecord, names: dict[int, str], width: int = 300) -> str:
    img = cv2.imread(str(rec.path))
    for b in rec.boxes:
        x0, y0, x1, y1 = b.xyxy
        p0 = (int(x0 * rec.width), int(y0 * rec.height))
        p1 = (int(x1 * rec.width), int(y1 * rec.height))
        cv2.rectangle(img, p0, p1, (0, 255, 0), 2)
        cv2.putText(img, str(names.get(b.cls, b.cls)), (p0[0], max(12, p0[1] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    scale = width / img.shape[1]
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buf).decode()


def write_html(report: Report, out: Path, n_samples: int = 12) -> None:
    root = report.root
    summary = report.summary()
    counts = report.counts()
    esc = html.escape

    rows = "".join(
        f"<tr><td>{esc(s)}</td><td>{c.get('images', 0)}</td><td>{c.get('boxes', 0)}</td>"
        f"<td>{c.get('empty', 0)}</td><td>{c.get('boxes', 0) / max(c.get('images', 1), 1):.2f}</td></tr>"
        for s, c in summary.items())
    cls_rows = "".join(
        f"<tr><td>{esc(s)}</td><td>{esc(k[6:])}</td><td>{v}</td></tr>"
        for s, c in summary.items() for k, v in sorted(c.items()) if k.startswith("class:"))
    issue_rows = "".join(
        f"<tr class='{SEVERITY[k]}'><td>{'Lỗi' if SEVERITY[k] == 'error' else 'Cảnh báo'}</td>"
        f"<td>{esc(KIND_TEXT[k])}</td><td>{n}</td></tr>"
        for k, n in sorted(counts.items(), key=lambda kv: (SEVERITY[kv[0]] != "error", -kv[1])))
    details = "".join(
        f"<tr class='{i.severity}'><td>{esc(KIND_TEXT[i.kind])}</td><td><code>{esc(i.file)}</code></td>"
        f"<td>{esc(i.detail)}</td></tr>" for i in report.issues[:300])

    # Kích thước hộp (tỉ lệ cạnh ngắn theo pixel) để biết dataset có nhiều vật nhỏ không
    sizes = [min((b.xyxy[2] - b.xyxy[0]) * r.width, (b.xyxy[3] - b.xyxy[1]) * r.height)
             for r in report.records for b in r.boxes]
    buckets = [(0, 16), (16, 32), (32, 64), (64, 128), (128, 10_000)]
    size_rows = "".join(
        f"<tr><td>{lo}–{hi if hi < 10_000 else '∞'} px</td><td>{sum(lo <= s < hi for s in sizes)}</td></tr>"
        for lo, hi in buckets)

    bad_files = {i.file for i in report.issues}
    flagged = [r for r in report.records if str(r.path.relative_to(root)) in bad_files]
    rng = np.random.default_rng(0)
    others = [r for r in report.records if r not in flagged]
    picks = flagged[: n_samples // 2]
    if others:
        picks += [others[i] for i in rng.choice(len(others), min(len(others), n_samples - len(picks)), replace=False)]
    gallery = "".join(
        f"<figure><img src='data:image/jpeg;base64,{_thumb(r, report.names)}'>"
        f"<figcaption>{esc(str(r.path.relative_to(root)))} · {len(r.boxes)} hộp</figcaption></figure>"
        for r in picks)

    status = ("<p class='bad'>Có lỗi cần sửa trước khi huấn luyện.</p>" if report.errors
              else "<p class='good'>Không có lỗi nghiêm trọng.</p>")
    page = f"""<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8">
<title>Báo cáo chất lượng dataset</title><style>
body{{font-family:Segoe UI,Arial,sans-serif;margin:24px auto;max-width:1100px;color:#222}}
table{{border-collapse:collapse;margin:8px 0 20px}}td,th{{border:1px solid #ddd;padding:4px 10px;text-align:left}}
th{{background:#f3f3f3}}tr.error td:first-child{{color:#b00020;font-weight:600}}tr.warning td:first-child{{color:#a15c00}}
.good{{color:#11722b;font-weight:600}}.bad{{color:#b00020;font-weight:600}}
.gallery{{display:flex;flex-wrap:wrap;gap:10px}}figure{{margin:0;width:300px}}figure img{{width:300px}}
figcaption{{font-size:12px;color:#555}}code{{font-size:12px}}</style></head><body>
<h1>Báo cáo chất lượng dataset</h1><p><code>{esc(str(root))}</code></p>{status}
<h2>Tổng quan</h2><table><tr><th>Tập</th><th>Số ảnh</th><th>Số hộp</th><th>Ảnh không có nhãn</th><th>Hộp/ảnh</th></tr>{rows}</table>
<h2>Phân bố lớp</h2><table><tr><th>Tập</th><th>Lớp</th><th>Số hộp</th></tr>{cls_rows}</table>
<h2>Kích thước hộp (cạnh ngắn)</h2><table><tr><th>Khoảng</th><th>Số hộp</th></tr>{size_rows}</table>
<h2>Vấn đề phát hiện</h2><table><tr><th>Mức</th><th>Loại</th><th>Số lượng</th></tr>{issue_rows or '<tr><td colspan=3>Không có</td></tr>'}</table>
<details><summary>Chi tiết (tối đa 300 dòng)</summary><table><tr><th>Loại</th><th>File</th><th>Chi tiết</th></tr>{details}</table></details>
<h2>Ảnh mẫu</h2><div class="gallery">{gallery}</div></body></html>"""
    Path(out).write_text(page, encoding="utf-8")
