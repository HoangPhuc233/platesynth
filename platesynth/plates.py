"""Sinh chuỗi biển số xe Việt Nam và vẽ tấm biển (kèm vị trí từng ký tự)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Mã tỉnh/thành đang dùng trên biển số (11–99, bỏ các mã không cấp).
PROVINCES = [
    11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33,
    34, 35, 36, 37, 38, 43, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62,
    63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 81, 82, 83, 84, 85,
    86, 88, 89, 90, 92, 93, 94, 95, 97, 98, 99,
]
SERIES = "ABCDEFGHKLMNPSTUVXYZ"

# Kích thước thật (mm) của từng loại biển: dài 1 dòng, vuông 2 dòng (ô tô), xe máy 2 dòng.
LAYOUT_MM = {"long": (520, 110), "square": (330, 165), "moto": (190, 140)}
PX_PER_MM = 2

# Màu nền / màu chữ: trắng (xe cá nhân), vàng (kinh doanh vận tải), xanh (cơ quan nhà nước).
COLORS = {
    "white": ((242, 242, 238), (25, 25, 25)),
    "yellow": ((242, 196, 32), (25, 25, 25)),
    "blue": ((24, 64, 160), (245, 245, 245)),
}
COLOR_WEIGHTS = {"white": 0.6, "yellow": 0.25, "blue": 0.15}

FONT_CANDIDATES = [
    "C:/Windows/Fonts/bahnschrift.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
]


@dataclass
class PlateSpec:
    lines: list[str]
    layout: str  # long | square | moto
    color: str  # white | yellow | blue

    @property
    def text(self) -> str:
        """Nhãn OCR: các dòng nối bằng dấu cách, ví dụ '59-X1 123.45'."""
        return " ".join(self.lines)


@dataclass
class RenderedPlate:
    image: Image.Image  # RGBA, nền trong suốt ngoài góc bo
    spec: PlateSpec
    # (ký tự, (x0, y0, x1, y1)) theo toạ độ của tấm biển, chỉ chữ và số
    chars: list[tuple[str, tuple[float, float, float, float]]] = field(default_factory=list)


def _digits(rng: np.random.Generator, n: int) -> str:
    return "".join(str(d) for d in rng.integers(0, 10, n))


def random_plate(rng: np.random.Generator) -> PlateSpec:
    """Chọn ngẫu nhiên một biển số hợp lệ về định dạng."""
    province = f"{rng.choice(PROVINCES):02d}"
    letter = SERIES[rng.integers(len(SERIES))]
    colors = list(COLOR_WEIGHTS)
    color = str(rng.choice(colors, p=list(COLOR_WEIGHTS.values())))
    layout = str(rng.choice(["long", "square", "moto"], p=[0.5, 0.2, 0.3]))

    if layout == "moto":
        # Xe máy: 59-X1 / 123.45 hoặc 29-B1 / 1234
        top = f"{province}-{letter}{rng.integers(1, 10)}"
        bottom = f"{_digits(rng, 3)}.{_digits(rng, 2)}" if rng.random() < 0.8 else _digits(rng, 4)
        return PlateSpec([top, bottom], layout, "white")

    series = letter + (SERIES[rng.integers(len(SERIES))] if rng.random() < 0.1 else "")
    number = f"{_digits(rng, 3)}.{_digits(rng, 2)}" if rng.random() < 0.85 else _digits(rng, 4)
    if layout == "long":
        return PlateSpec([f"{province}{series}-{number}"], layout, color)
    return PlateSpec([f"{province}{series}", number], layout, color)


@lru_cache(maxsize=1)
def font_path() -> str | None:
    env = os.environ.get("PLATESYNTH_FONT")
    for path in [env, *FONT_CANDIDATES]:
        if path and Path(path).exists():
            return path
    return None


@lru_cache(maxsize=256)
def load_font(size: int) -> ImageFont.FreeTypeFont:
    path = font_path()
    if path is None:
        return ImageFont.load_default(size=size)
    font = ImageFont.truetype(path, size)
    try:  # Bahnschrift có kiểu chữ hẹp, đậm, gần giống font biển số
        font.set_variation_by_name("Bold Condensed")
    except (OSError, ValueError, AttributeError):
        pass
    return font


def _fit_font(text: str, max_w: float, max_h: float) -> ImageFont.FreeTypeFont:
    """Cỡ chữ lớn nhất để dòng chữ vừa khung max_w x max_h."""
    lo, hi = 8, int(max_h * 2)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        l, t, r, b = load_font(mid).getbbox(text, anchor="ls")
        if r - l <= max_w and b - t <= max_h:
            lo = mid
        else:
            hi = mid - 1
    return load_font(lo)


def render_plate(spec: PlateSpec, rng: np.random.Generator) -> RenderedPlate:
    w_mm, h_mm = LAYOUT_MM[spec.layout]
    w, h = w_mm * PX_PER_MM, h_mm * PX_PER_MM
    bg, fg = COLORS[spec.color]
    # Lệch màu nhẹ cho giống biển thật (cũ, bẩn, ánh sáng khác nhau)
    tint = rng.integers(-18, 10, 3)
    bg = tuple(int(np.clip(c + d, 0, 255)) for c, d in zip(bg, tint))

    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    radius = int(h * 0.08)
    border = max(2, int(h * 0.025))
    draw.rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, fill=(*bg, 255))
    inset = border * 2
    draw.rounded_rectangle(
        [inset, inset, w - 1 - inset, h - 1 - inset], radius=radius, outline=(*fg, 255), width=border
    )

    chars: list[tuple[str, tuple[float, float, float, float]]] = []
    n = len(spec.lines)
    pad_x, pad_y = w * 0.07, h * 0.12
    line_h = (h - 2 * pad_y) / n
    for i, line in enumerate(spec.lines):
        font = _fit_font(line, w - 2 * pad_x, line_h * 0.82)
        spacing = font.size * 0.04
        advances = [font.getlength(ch) for ch in line]
        total = sum(advances) + spacing * (len(line) - 1)
        l, t, r, b = font.getbbox(line, anchor="ls")
        x = (w - total) / 2
        center_y = pad_y + line_h * (i + 0.5)
        baseline = center_y - (t + b) / 2
        for ch, adv in zip(line, advances):
            draw.text((x, baseline), ch, font=font, fill=(*fg, 255), anchor="ls")
            if ch.isalnum():
                chars.append((ch, draw.textbbox((x, baseline), ch, font=font, anchor="ls")))
            x += adv + spacing
    return RenderedPlate(img, spec, chars)
