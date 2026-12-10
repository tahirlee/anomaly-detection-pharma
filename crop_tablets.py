"""Optional: crop each tablet out of its background.

  python crop_tablets.py --src pv_ad --dst pv_ad_cropped

Copies the whole folder tree from --src to --dst, cropping every image to a square around the tablet
(found with Otsu thresholding). If no clear tablet is found, the original image is copied and listed in
crop_log.csv. A contact sheet per folder (contact_<folder>.jpg) lets you check the crops by eye.
To use the cropped images, set DATA = Path("pv_ad_cropped") in config.py.
Always look at the contact sheets: varied backgrounds can make the automatic crop fail.
"""
import argparse
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np

from common import IMG_EXT

MARGIN = 0.08          # extra border around the tablet (fraction of its size)
MIN_AREA, MAX_AREA = 0.02, 0.95


def find_box(img):
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    h, w = gray.shape
    best = None
    for flag in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV):        # tablet may be lighter or darker
        _, m = cv2.threshold(gray, 0, 255, flag + cv2.THRESH_OTSU)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            frac = area / (h * w)
            touches = x == 0 or y == 0 or x + bw == w or y + bh == h
            if not (MIN_AREA < frac < MAX_AREA) or touches:
                continue
            dist = np.hypot(cent[i][0] - w / 2, cent[i][1] - h / 2) / np.hypot(w / 2, h / 2)
            score = frac * (1 - dist)                                 # large and central wins
            if best is None or score > best[0]:
                best = (score, x, y, bw, bh)
    return None if best is None else best[1:]


def square_crop(img, box):
    h, w = img.shape[:2]
    x, y, bw, bh = box
    side = int(max(bw, bh) * (1 + 2 * MARGIN))
    cx, cy = x + bw // 2, y + bh // 2
    x0, y0 = max(0, cx - side // 2), max(0, cy - side // 2)
    x1, y1 = min(w, x0 + side), min(h, y0 + side)
    return img[y0:y1, x0:x1]


def contact_sheet(paths, out, n=48, size=96):
    tiles = [cv2.resize(cv2.imread(str(p)), (size, size)) for p in paths[:n]]
    if not tiles:
        return
    cols = 8
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(out), np.vstack(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="pv_ad")
    ap.add_argument("--dst", default="pv_ad_cropped")
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    log = []
    for p in sorted(src.rglob("*")):
        rel = p.relative_to(src)
        if p.is_dir():
            continue
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix.lower() not in IMG_EXT:
            shutil.copy2(p, out)                                      # e.g. labels.csv
            continue
        img = cv2.imread(str(p))
        box = find_box(img) if img is not None else None
        if box is None:
            shutil.copy2(p, out)
            log.append({"file": str(rel), "status": "not cropped (no clear tablet found)"})
            continue
        crop = cv2.resize(square_crop(img, box), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(out), crop)
    for d in sorted({p.parent for p in dst.rglob("*") if p.suffix.lower() in IMG_EXT}):
        imgs = sorted(q for q in d.iterdir() if q.suffix.lower() in IMG_EXT)
        contact_sheet(imgs, dst / f"contact_{'_'.join(d.relative_to(dst).parts)}.jpg")
    with open(dst / "crop_log.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "status"])
        w.writeheader()
        w.writerows(log)
    print(f"Done. {len(log)} image(s) could not be cropped (see {dst / 'crop_log.csv'}). "
          f"Check the contact_*.jpg sheets in {dst}.")


if __name__ == "__main__":
    main()
