"""Generate a crisp macOS .icns application icon for LQR-CBF-RRT* Studio."""

from __future__ import annotations

from pathlib import Path
import subprocess

from PIL import Image, ImageDraw


def render_icon_png(size: int = 1024) -> Image.Image:
    """Draw a modern rounded-squircle robotics icon with obstacles and glowing trajectory."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Rounded dark-slate app background (macOS Big Sur+ proportions)
    pad = int(size * 0.08)
    radius = int(size * 0.21)
    draw.rounded_rectangle(
        [pad, pad, size - pad, size - pad],
        radius=radius,
        fill=(15, 23, 42, 255),
        outline=(51, 65, 85, 255),
        width=max(2, size // 96),
    )

    # Subtle grid lines inside
    grid_col = (30, 41, 59, 180)
    step = (size - 2 * pad) // 6
    for i in range(1, 6):
        pos = pad + i * step
        draw.line([(pos, pad + radius // 3), (pos, size - pad - radius // 3)], fill=grid_col, width=max(1, size // 256))
        draw.line([(pad + radius // 3, pos), (size - pad - radius // 3, pos)], fill=grid_col, width=max(1, size // 256))

    def circle(cx_f: float, cy_f: float, r_f: float, fill, outline=None, width=0):
        cx, cy, r = cx_f * size, cy_f * size, r_f * size
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill, outline=outline, width=width)

    # Obstacles with amber CBF safety halo
    for ox, oy, rad in [(0.38, 0.36, 0.115), (0.63, 0.62, 0.125)]:
        circle(ox, oy, rad + 0.032, fill=(245, 158, 11, 55), outline=(251, 191, 36, 210), width=max(2, size // 128))
        circle(ox, oy, rad, fill=(51, 65, 85, 255), outline=(148, 163, 184, 255), width=max(2, size // 140))

    # Glowing curved safe trajectory from bottom-left to top-right
    pts = [
        (0.22 * size, 0.78 * size),
        (0.32 * size, 0.62 * size),
        (0.46 * size, 0.52 * size),
        (0.56 * size, 0.38 * size),
        (0.76 * size, 0.24 * size),
    ]
    draw.line(pts, fill=(14, 165, 233, 95), width=max(6, size // 20), joint="curve")
    draw.line(pts, fill=(56, 189, 248, 255), width=max(4, size // 42), joint="curve")

    # Start (emerald) & Goal (rose bullseye)
    circle(0.22, 0.78, 0.055, fill=(52, 211, 153, 255), outline=(241, 245, 249, 255), width=max(2, size // 96))
    circle(0.76, 0.24, 0.062, fill=(251, 113, 133, 255), outline=(241, 245, 249, 255), width=max(2, size // 96))
    circle(0.76, 0.24, 0.022, fill=(15, 23, 42, 255))

    return img


def build_icns(output_icns: Path) -> Path:
    master = render_icon_png(1024)
    output_icns.parent.mkdir(parents=True, exist_ok=True)
    master.save(
        output_icns,
        format="ICNS",
        sizes=[(16, 16), (32, 32), (64, 64), (128, 128), (256, 256), (512, 512), (1024, 1024)],
    )
    return output_icns


if __name__ == "__main__":
    out = Path(__file__).parent / "app_icon.icns"
    build_icns(out)
    print(f"Generated {out}")
