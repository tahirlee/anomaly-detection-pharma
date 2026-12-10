"""Step 0: check that the PV-AD data is complete, readable and correctly split.

  python check_data.py
Writes data_check/report.txt, data_check/near_duplicates.csv and data_check/near_duplicates.jpg.

Checks
  1. Every folder exists and has the expected number of images.
  2. Every image opens, and its size and colour mode are reported.
  3. No identical files (MD5) appear in two different splits.
  4. No near-identical images (same photo re-saved, resized or flipped) appear in two splits.
     Pairs are found by comparing small colour versions of the images; check every pair listed by eye.
  5. test1/defective is exactly the "test" part of test1_alldefects/defective.
  6. labels.csv matches the files in test1_alldefects/defective (100 test, 190 Train, 30 Val).
"""
import csv
import hashlib
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

import config as C
from common import list_images

OUT = Path("data_check")
NEAR_DUP_CORR = 0.98       # correlation of small colour images (also flipped) above which two images are flagged
STRICT_CORR = 0.995        # above this, the two images are very likely the same photo

EXPECTED = {
    "train/normal": (C.TRAIN_DIR, 190),
    "validation/normal": (C.VAL_DIR, 30),
    "test1/normal": (C.DATA / "test1" / "normal", 100),
    "test1/defective": (C.DATA / "test1" / "defective", 100),
    "test1_alldefects/defective": (C.DEFECT_ALL_DIR, 320),
    **{f"pillQC/{d.name}": (d, None) for d, _ in C.class_folders(C.PILLQC)},
    "validation/defective": (C.VAL_DIR.parent / "defective", None),
    "test2/normal": (C.DATA / "test2" / "normal", None),
    "test2/defective": (C.DATA / "test2" / "defective", None),
}
# Splits whose images must never overlap (PharmaVision only; pillQC is a different dataset).
PV_SPLITS = ["train/normal", "validation/normal", "test1/normal", "test1/defective"]
EXPECTED_LABEL_SPLITS = {"test": 100, "train": 190, "val": 30}

report = []


def say(line=""):
    print(line)
    report.append(line)


def small_grey(img, size=48):
    """48x48 colour image, zero mean and unit length, so a dot product is a correlation.
    Colour is kept so that two different tablets on different backgrounds are not mistaken for one photo."""
    g = np.asarray(img.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.float32)
    g -= g.mean()
    return g / (np.linalg.norm(g) + 1e-8)


def max_corr(a, b):
    """Highest correlation between each image in a and each image in b, allowing flips of b."""
    A = np.stack([x.ravel() for x in a])                     # x has shape (size, size, 3)
    best = None
    for f in (lambda x: x, np.fliplr, np.flipud, lambda x: np.flipud(np.fliplr(x))):
        c = A @ np.stack([f(x).ravel() for x in b]).T
        best = c if best is None else np.maximum(best, c)
    return best


def save_pair_sheet(pairs, path, size=150):
    """One row per pair: image A, image B, and their names and correlation."""
    from PIL import ImageDraw
    rows = []
    for corr, na, nb, pa, pb in pairs:
        canvas = Image.new("RGB", (2 * size + 330, size + 6), "white")
        canvas.paste(Image.open(pa).convert("RGB").resize((size, size)), (0, 3))
        canvas.paste(Image.open(pb).convert("RGB").resize((size, size)), (size + 6, 3))
        d = ImageDraw.Draw(canvas)
        d.text((2 * size + 16, 20), f"correlation {corr}", fill="black")
        d.text((2 * size + 16, 50), f"A: {na}", fill="black")
        d.text((2 * size + 16, 75), f"B: {nb}", fill="black")
        rows.append(np.asarray(canvas))
    Image.fromarray(np.vstack(rows)).save(path, quality=90)


def main():
    if not Path(C.DATA).is_dir():
        raise SystemExit(f"Data folder not found: {C.DATA}\nSet DATA at the top of config.py to the folder that "
                         f"contains train, val, test1 and test1_alldefects.")
    say(f"Data folder:   {Path(C.DATA).resolve()}")
    say(f"pillQC folder: {Path(C.PILLQC).resolve()}{'' if Path(C.PILLQC).is_dir() else '  (not found)'}\n")
    say("0. Everything found under the data folders (images per folder)")
    for top in [Path(C.DATA), Path(C.PILLQC)]:
        for d in sorted([top] + [q for q in top.rglob("*") if q.is_dir()]) if top.is_dir() else []:
            n = len(list_images(d))
            if n:
                say(f"   {n:5d}  {d}")
    say("")
    OUT.mkdir(exist_ok=True)
    problems = 0
    info = {}                                   # split -> list of (path, md5, small grey image)

    say("1-2. Folders, counts and readability")
    for name, (folder, expected) in EXPECTED.items():
        paths = list_images(folder)
        if not Path(folder).is_dir():
            say(f"   {name:28s} missing{'' if expected is None else '  <-- PROBLEM'}  ({folder})")
            problems += expected is not None
            continue
        sizes, modes, bad, rows = Counter(), Counter(), [], []
        for p in paths:
            try:
                with Image.open(p) as im:
                    im.load()
                    sizes[im.size] += 1
                    modes[im.mode] += 1
                    rows.append((p, hashlib.md5(p.read_bytes()).hexdigest(), small_grey(im)))
            except Exception as e:                                    # unreadable or truncated file
                bad.append(f"{p.name} ({type(e).__name__})")
        info[name] = rows
        flag = "" if expected is None or len(paths) == expected else f"  <-- PROBLEM: expected {expected}"
        problems += bool(flag) + bool(bad)
        size_txt = ", ".join(f"{w}x{h}: {n}" for (w, h), n in sizes.most_common(3))
        non_sq = sum(n for (w, h), n in sizes.items() if abs(w - h) > 0.05 * max(w, h))
        sides = [min(w, h) for (w, h), n in sizes.items() for _ in range(n)]
        say(f"   {name:28s} {len(paths):4d} images{flag}")
        say(f"   {'':28s} sizes {size_txt}{' ...' if len(sizes) > 3 else ''}; modes {dict(modes)}")
        if sides:
            say(f"   {'':28s} shortest side {min(sides)}-{max(sides)} px; non-square images: {non_sq}")
        if bad:
            say(f"   {'':28s} UNREADABLE ({len(bad)}): {', '.join(bad[:10])}  <-- PROBLEM")
        others = [q.name for q in Path(folder).iterdir() if q.is_file() and q not in set(paths)
                  and q.name != "labels.csv"]
        if others:
            say(f"   {'':28s} non-image files ignored: {', '.join(others[:5])}")

    say("\n3. Identical files across PharmaVision splits (MD5)")
    by_md5 = defaultdict(list)
    for name in PV_SPLITS:
        for p, m, _ in info.get(name, []):
            by_md5[m].append(f"{name}/{p.name}")
    cross = [v for v in by_md5.values() if len({x.rsplit('/', 1)[0] for x in v}) > 1]
    within = [v for v in by_md5.values() if len(v) > 1 and v not in cross]
    if cross:
        problems += 1
        say(f"   {len(cross)} file(s) appear in more than one split  <-- PROBLEM")
        for v in cross[:20]:
            say(f"     {' = '.join(v)}")
    else:
        say("   none")
    if within:
        say(f"   note: {len(within)} identical pair(s) inside the same split, e.g. {within[0]}")

    say("\n4. Near-identical images across PharmaVision splits (same photo re-saved, resized or flipped)")
    pairs = []
    for a, b in combinations(PV_SPLITS, 2):
        ra, rb = info.get(a, []), info.get(b, [])
        if not ra or not rb:
            continue
        c = max_corr([x[2] for x in ra], [x[2] for x in rb])
        for i, j in zip(*np.where(c >= NEAR_DUP_CORR)):
            if ra[i][1] != rb[j][1]:                       # identical files are already reported in check 3
                pairs.append((round(float(c[i, j]), 4), f"{a}/{ra[i][0].name}", f"{b}/{rb[j][0].name}",
                              ra[i][0], rb[j][0]))
    pairs.sort(key=lambda x: -x[0])
    with open(OUT / "near_duplicates.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["correlation", "image_a", "image_b"])
        w.writerows([p[:3] for p in pairs])
    if pairs:
        strict = sum(p[0] >= STRICT_CORR for p in pairs)
        say(f"   {len(pairs)} pair(s) look nearly identical (correlation >= {NEAR_DUP_CORR}); "
            f"{strict} of them >= {STRICT_CORR} (most likely the same photo).")
        say("   Look at data_check/near_duplicates.jpg (highest first): the same photo in two splits is a PROBLEM;")
        say("   two different tablets that just look alike are fine.")
        save_pair_sheet(pairs[:60], OUT / "near_duplicates.jpg")
    else:
        say("   none")
    # Augmented copies (flips) mixed into the training folder would show up as near-identical pairs inside it.
    tr = info.get("train/normal", [])
    if len(tr) > 1:
        c = max_corr([x[2] for x in tr], [x[2] for x in tr])
        np.fill_diagonal(c, 0)
        ii, jj = np.where(np.triu(c) >= NEAR_DUP_CORR)
        inside = sorted(((round(float(c[i, j]), 4), f"train/{tr[i][0].name}", f"train/{tr[j][0].name}",
                          tr[i][0], tr[j][0]) for i, j in zip(ii, jj)), key=lambda x: -x[0])
        if inside:
            say(f"   inside train/normal: {len(inside)} near-identical pair(s), "
                f"{sum(p[0] >= STRICT_CORR for p in inside)} >= {STRICT_CORR}; see data_check/near_duplicates_train.jpg")
            save_pair_sheet(inside[:60], OUT / "near_duplicates_train.jpg")
            with open(OUT / "near_duplicates_train.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["correlation", "image_a", "image_b"])
                w.writerows([p[:3] for p in inside])
        else:
            say("   inside train/normal: none")

    say("\n5. test1/defective and validation/defective vs the rows of test1_alldefects/defective")
    t1 = {m for _, m, _ in info.get("test1/defective", [])}
    all_rows = {p.name: m for p, m, _ in info.get("test1_alldefects/defective", [])}
    labels = []
    if Path(C.LABELS).exists():
        with open(C.LABELS, newline="") as fh:
            labels = list(csv.DictReader(fh))
    test_md5 = {all_rows[r["file"]] for r in labels if r["original_split"].lower() == "test" and r["file"] in all_rows}
    if t1 and test_md5:
        if t1 == test_md5:
            say(f"   identical sets ({len(t1)} images)")
        else:
            problems += 1
            say(f"   differ: {len(t1 - test_md5)} only in test1/defective, {len(test_md5 - t1)} only in "
                f"test1_alldefects 'test' rows  <-- PROBLEM")
        vd = {m for _, m, _ in info.get("validation/defective", [])}
        val_md5 = {all_rows[r["file"]] for r in labels if r["original_split"].lower() == "val" and r["file"] in all_rows}
        if vd:
            if vd == val_md5:
                say(f"   validation/defective = the 'Val' rows of test1_alldefects ({len(vd)} images)")
            else:
                problems += 1
                say(f"   validation/defective differs from the 'Val' rows: {len(vd - val_md5)} only in "
                    f"validation/defective, {len(val_md5 - vd)} only in Val rows  <-- PROBLEM")
        trval = {all_rows[r["file"]] for r in labels
                 if r["original_split"].lower() in ("train", "val") and r["file"] in all_rows}
        if t1 & trval:
            problems += 1
            say(f"   {len(t1 & trval)} test1 defective image(s) are also Train/Val defects  <-- PROBLEM")
    else:
        say("   could not compare (folder or labels.csv missing)")

    say("\n6. labels.csv")
    if labels:
        files = set(all_rows)
        listed = [r["file"] for r in labels]
        counts = Counter(r["original_split"].lower() for r in labels)
        say(f"   rows: {len(labels)}; per split: {dict(counts)}")
        for s, n in EXPECTED_LABEL_SPLITS.items():
            if counts.get(s, 0) != n:
                problems += 1
                say(f"   '{s}' has {counts.get(s, 0)} rows, expected {n}  <-- PROBLEM")
        dup = [f for f, n in Counter(listed).items() if n > 1]
        missing = sorted(set(listed) - files)
        extra = sorted(files - set(listed))
        for txt, lst in [("listed twice", dup), ("listed but no image file", missing), ("image file not listed", extra)]:
            if lst:
                problems += 1
                say(f"   {len(lst)} {txt}: {', '.join(lst[:10])}  <-- PROBLEM")
        sess = Counter((r["original_split"].lower(), r.get("session", "")) for r in labels)
        say(f"   split/session pairs: {dict(sess)}")
    else:
        problems += 1
        say(f"   {C.LABELS} not found  <-- PROBLEM")

    say("\n" + ("ALL CHECKS PASSED" if problems == 0 else f"{problems} PROBLEM(S) FOUND - see lines marked PROBLEM")
        + (" (near-identical pairs still need a look by eye)" if pairs else ""))
    (OUT / "report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"\nReport saved to {OUT / 'report.txt'}")


if __name__ == "__main__":
    main()
