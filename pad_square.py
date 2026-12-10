"""Make every PharmaVision image square by padding (no stretching), and save a prepared copy.

  python pad_square.py
Reads  DATA            (e.g. dataset/pv_ad)
Writes DATA + "_square" (e.g. dataset/pv_ad_square), same folders and file names, plus labels.csv.

For each image:
  1. The phone's rotation tag (EXIF) is applied, so every program sees the image the same way up.
  2. If width != height, the image is centred on a square canvas filled with the colour of its own border
     (the median of the outermost pixels), so the tablet is not stretched.
  3. Every image (padded or not) is saved the same way (JPEG quality 95), so all images get identical processing.
Afterwards set DATA = Path("dataset/pv_ad_square") in config.py and run check_data.py again.
"""
import csv
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

import config as C
from common import IMG_EXT


def border_colour(img, width=3):
    a = np.asarray(img)
    edge = np.concatenate([a[:width].reshape(-1, 3), a[-width:].reshape(-1, 3),
                           a[:, :width].reshape(-1, 3), a[:, -width:].reshape(-1, 3)])
    return tuple(int(v) for v in np.median(edge, axis=0))


def main():
    src = Path(C.DATA)
    dst = src.with_name(src.name + "_square")
    if dst.exists():
        raise SystemExit(f"{dst} already exists. Delete it first if you want to rebuild it.")
    stats = Counter()
    log = []
    for p in sorted(src.rglob("*")):
        if p.is_dir():
            continue
        out = dst / p.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix.lower() not in IMG_EXT:
            shutil.copy2(p, out)                                  # labels.csv and other files
            continue
        folder = str(p.parent.relative_to(src))
        with Image.open(p) as im:
            rotated = im.getexif().get(0x0112, 1) not in (1, None)
            img = ImageOps.exif_transpose(im).convert("RGB")
        w, h = img.size
        if w != h:
            side = max(w, h)
            canvas = Image.new("RGB", (side, side), border_colour(img))
            canvas.paste(img, ((side - w) // 2, (side - h) // 2))
            img = canvas
            stats[(folder, "padded")] += 1
            log.append({"file": f"{folder}/{p.name}", "original_size": f"{w}x{h}", "exif_rotated": rotated})
        else:
            stats[(folder, "already square")] += 1
        if rotated:
            stats[(folder, "rotation tag applied")] += 1
        img.save(out, format="JPEG" if p.suffix.lower() in (".jpg", ".jpeg") else None, quality=95)

    with open(dst / "padding_log.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "original_size", "exif_rotated"])
        w.writeheader()
        w.writerows(log)
    print(f"Wrote {dst}")
    for folder in sorted({f for f, _ in stats}):
        parts = ", ".join(f"{k}: {stats[(folder, k)]}" for k in ("already square", "padded", "rotation tag applied")
                          if stats[(folder, k)])
        print(f"  {folder:30s} {parts}")
    print(f'Next: set DATA = Path("{dst.as_posix()}") in config.py, then run python check_data.py')


if __name__ == "__main__":
    main()
