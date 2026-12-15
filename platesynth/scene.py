"""Ghép biển số vào ảnh nền: biến dạng phối cảnh, nhiễu, mờ, đổ bóng — kèm nhãn chính xác."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .plates import RenderedPlate, load_font, random_plate, render_plate


@dataclass
class PlateObject:
    polygon: np.ndarray  # 4x2, toạ độ pixel: trên-trái, trên-phải, dưới-phải, dưới-trái
    text: str
    layout: str
    color: str
    chars: list[tuple[str, tuple[float, float, float, float]]]  # bbox từng ký tự trên ảnh

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        x0, y0 = self.polygon.min(axis=0)
        x1, y1 = self.polygon.max(axis=0)
        return float(x0), float(y0), float(x1), float(y1)


@dataclass
class Sample:
    image: np.ndarray  # BGR uint8
    plates: list[PlateObject]


@dataclass
class SceneConfig:
    width: int = 640
    height: int = 480
    max_plates: int = 3
    hard: bool = False  # nhiễu, mờ mạnh hơn, biển nhỏ hơn: dùng làm tập kiểm thử khó


# ---------- ảnh nền ----------

def _random_color(rng: np.random.Generator) -> tuple[int, int, int]:
    return tuple(int(c) for c in rng.integers(0, 256, 3))


DISTRACTOR_WORDS = ["TAXI", "STOP", "SALE 50%", "HOTLINE 1900", "PHO 24", "GARA OTO", "XE KHACH", "BUS"]


def procedural_background(rng: np.random.Generator, w: int, h: int) -> np.ndarray:
    """Nền tự sinh: dải màu + khối hình (thân xe, cửa kính, đường) + chữ gây nhiễu."""
    c1, c2 = np.array(_random_color(rng)), np.array(_random_color(rng))
    t = np.linspace(0, 1, h)[:, None, None]
    img = (c1 * (1 - t) + c2 * t).astype(np.uint8).repeat(w, axis=1)

    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil, "RGBA")
    for _ in range(rng.integers(4, 10)):
        x0, y0 = rng.integers(-w // 4, w), rng.integers(-h // 4, h)
        x1, y1 = x0 + rng.integers(w // 10, w // 1.5), y0 + rng.integers(h // 10, h // 1.5)
        fill = (*_random_color(rng), int(rng.integers(120, 256)))
        kind = rng.integers(3)
        if kind == 0:
            draw.rounded_rectangle([x0, y0, x1, y1], radius=int(rng.integers(0, 40)), fill=fill)
        elif kind == 1:
            draw.ellipse([x0, y0, x1, y1], fill=fill)
        else:
            pts = [(int(rng.integers(0, w)), int(rng.integers(0, h))) for _ in range(rng.integers(3, 6))]
            draw.polygon(pts, fill=fill)
    for _ in range(rng.integers(0, 5)):  # vạch kẻ đường, khe tản nhiệt
        y = int(rng.integers(0, h))
        draw.line([(0, y), (w, y + int(rng.integers(-60, 60)))], fill=(*_random_color(rng), 200),
                  width=int(rng.integers(1, 6)))
    if rng.random() < 0.5:  # chữ không phải biển số, để mô hình học cách bỏ qua
        word = DISTRACTOR_WORDS[rng.integers(len(DISTRACTOR_WORDS))]
        font = load_font(int(rng.integers(18, 48)))
        draw.text((int(rng.integers(0, w - 100)), int(rng.integers(0, h - 50))), word, font=font,
                  fill=(*_random_color(rng), 255))

    out = np.asarray(pil, dtype=np.float32)
    out += rng.normal(0, rng.uniform(3, 12), out.shape)
    out = cv2.GaussianBlur(np.clip(out, 0, 255).astype(np.uint8), (0, 0), rng.uniform(0.5, 2.0))
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)


def load_background(path: Path, w: int, h: int, rng: np.random.Generator) -> np.ndarray:
    """Cắt ngẫu nhiên một ảnh nền thật (nếu người dùng cung cấp thư mục ảnh)."""
    img = cv2.imread(str(path))
    if img is None:
        return procedural_background(rng, w, h)
    scale = max(w / img.shape[1], h / img.shape[0]) * rng.uniform(1.0, 1.5)
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    y = rng.integers(0, img.shape[0] - h + 1)
    x = rng.integers(0, img.shape[1] - w + 1)
    return img[y:y + h, x:x + w].copy()


# ---------- đặt biển số ----------

def _target_quad(rng, w, h, pw, ph, cfg: SceneConfig) -> np.ndarray | None:
    """Chọn vị trí + biến dạng phối cảnh cho tấm biển. Trả về None nếu lọt ra ngoài ảnh."""
    long_plate = pw / ph > 3
    lo, hi = ((0.12, 0.45) if long_plate else (0.07, 0.25))
    if cfg.hard:
        lo, hi = lo * 0.6, hi * 0.6
    tw = w * rng.uniform(lo, hi)
    th = tw * ph / pw
    cx, cy = rng.uniform(tw / 2, w - tw / 2), rng.uniform(th / 2, h - th / 2)
    quad = np.array([[-tw / 2, -th / 2], [tw / 2, -th / 2], [tw / 2, th / 2], [-tw / 2, th / 2]])
    angle = np.deg2rad(rng.uniform(-15, 15) if cfg.hard else rng.uniform(-8, 8))
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    quad = quad @ rot.T
    # Nhìn xiên: một cạnh đứng ngắn lại
    if rng.random() < 0.6:
        side = rng.integers(2)
        shrink = rng.uniform(0, 0.25 if cfg.hard else 0.15) * th / 2
        idx = [0, 3] if side == 0 else [1, 2]
        quad[idx[0], 1] += shrink
        quad[idx[1], 1] -= shrink
    quad += rng.normal(0, 0.03 * th, quad.shape)
    quad += [cx, cy]
    if quad.min() < 1 or quad[:, 0].max() > w - 2 or quad[:, 1].max() > h - 2:
        return None
    return quad.astype(np.float32)


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _paste(canvas: np.ndarray, plate: RenderedPlate, quad: np.ndarray, rng) -> list:
    h, w = canvas.shape[:2]
    rgba = np.asarray(plate.image, dtype=np.uint8)
    pw, ph = plate.image.size
    src = np.array([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, quad)
    warped = cv2.warpPerspective(rgba, H, (w, h), flags=cv2.INTER_LINEAR)
    alpha = warped[:, :, 3:4].astype(np.float32) / 255.0
    color = cv2.cvtColor(warped[:, :, :3], cv2.COLOR_RGB2BGR).astype(np.float32)
    # Ánh sáng chiếu lên biển khác nhau
    color *= rng.uniform(0.6, 1.15)
    canvas[:] = np.clip(canvas * (1 - alpha) + color * alpha, 0, 255).astype(np.uint8)

    chars = []
    for ch, (x0, y0, x1, y1) in plate.chars:
        pts = np.array([[[x0, y0]], [[x1, y0]], [[x1, y1]], [[x0, y1]]], dtype=np.float32)
        p = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
        chars.append((ch, (float(p[:, 0].min()), float(p[:, 1].min()),
                           float(p[:, 0].max()), float(p[:, 1].max()))))
    return chars


# ---------- tăng cường dữ liệu toàn ảnh ----------

def augment(img: np.ndarray, rng: np.random.Generator, hard: bool) -> np.ndarray:
    out = img.astype(np.float32)
    # Bóng đổ: một vùng đa giác tối đi
    if rng.random() < (0.5 if hard else 0.3):
        h, w = img.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        pts = np.array([[rng.integers(0, w), rng.integers(0, h)] for _ in range(4)], np.int32)
        cv2.fillPoly(mask, [cv2.convexHull(pts)], 255)
        mask = cv2.GaussianBlur(mask, (0, 0), 15).astype(np.float32)[..., None] / 255
        out *= 1 - mask * rng.uniform(0.3, 0.6)
    # Độ sáng / tương phản
    out = out * rng.uniform(0.6, 1.3) + rng.uniform(-40, 40)
    # Mờ (lấy nét sai) hoặc nhoè chuyển động
    r = rng.random()
    if r < (0.4 if hard else 0.25):
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.8, 2.5 if hard else 1.6))
    elif r < (0.6 if hard else 0.35):
        k = int(rng.integers(5, 13 if hard else 9))
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1 / k
        M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), float(rng.uniform(0, 180)), 1)
        kernel = cv2.warpAffine(kernel, M, (k, k))
        kernel /= max(kernel.sum(), 1e-6)
        out = cv2.filter2D(out, -1, kernel)
    # Nhiễu cảm biến
    out += rng.normal(0, rng.uniform(2, 18 if hard else 10), out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    # Nén JPEG chất lượng thấp (camera giám sát, ảnh gửi qua mạng)
    q = int(rng.integers(20 if hard else 40, 95))
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else out


# ---------- sinh một mẫu ----------

def generate_sample(rng: np.random.Generator, cfg: SceneConfig,
                    backgrounds: list[Path] | None = None) -> Sample:
    w, h = cfg.width, cfg.height
    if backgrounds and rng.random() < 0.8:
        canvas = load_background(backgrounds[rng.integers(len(backgrounds))], w, h, rng)
    else:
        canvas = procedural_background(rng, w, h)

    plates: list[PlateObject] = []
    # ~5% ảnh không có biển: dạy mô hình không báo nhầm
    n_plates = 0 if rng.random() < 0.05 else int(rng.integers(1, cfg.max_plates + 1))
    for _ in range(n_plates):
        rendered = render_plate(random_plate(rng), rng)
        pw, ph = rendered.image.size
        for _attempt in range(20):
            quad = _target_quad(rng, w, h, pw, ph, cfg)
            if quad is None:
                continue
            box = (quad[:, 0].min(), quad[:, 1].min(), quad[:, 0].max(), quad[:, 1].max())
            if any(_iou(box, p.bbox) > 0 for p in plates):
                continue
            chars = _paste(canvas, rendered, quad, rng)
            spec = rendered.spec
            plates.append(PlateObject(quad, spec.text, spec.layout, spec.color, chars))
            break

    return Sample(augment(canvas, rng, cfg.hard), plates)


def rectify(image: np.ndarray, plate: PlateObject, height: int = 64) -> np.ndarray:
    """Cắt và nắn thẳng tấm biển (dùng làm dữ liệu OCR)."""
    top = np.linalg.norm(plate.polygon[1] - plate.polygon[0])
    left = np.linalg.norm(plate.polygon[3] - plate.polygon[0])
    ratio = top / max(left, 1e-6)
    width = max(8, int(round(height * ratio)))
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32)
    H = cv2.getPerspectiveTransform(plate.polygon.astype(np.float32), dst)
    return cv2.warpPerspective(image, H, (width, height))

