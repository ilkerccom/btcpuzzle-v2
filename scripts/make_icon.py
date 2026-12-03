#!/usr/bin/env python3
"""
Converts assets/icon.png into assets/icon.ico (16..256 px) for the Windows
executables. Run it again whenever the PNG changes:

    python scripts/make_icon.py

Requires Pillow (pip install pillow).
"""

from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "assets" / "icon.png"
DST = ROOT / "assets" / "icon.ico"
SIZES = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]


def main():
    img = Image.open(SRC).convert("RGBA")
    # Square canvas (transparent padding) so nothing is stretched.
    side = max(img.size)
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    canvas.save(DST, format="ICO", sizes=SIZES)
    print(f"wrote {DST} ({', '.join(f'{w}px' for w, _ in SIZES)})")


if __name__ == "__main__":
    main()
