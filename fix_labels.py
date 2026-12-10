"""Rebuild labels.csv from the real file names in test1_alldefects/defective.

  python fix_labels.py

Uses the number in each file name (any extension: .jpg, .jpeg, .png ...):
    1 - 100   -> test  (session 2)
  201 - 390   -> Train (session 1)
  501 - 530   -> Val   (session 1)
The old file is kept as labels_old.csv. Any column you added (e.g. defect_type) is kept.
"""
import csv
import shutil
from collections import Counter
from pathlib import Path

import config as C
from common import list_images

RANGES = [(1, 100, "test", "2"), (201, 390, "Train", "1"), (501, 530, "Val", "1")]


def split_of(number):
    for lo, hi, split, session in RANGES:
        if lo <= number <= hi:
            return split, session
    return None, None


def main():
    labels = Path(C.LABELS)
    old = {}
    extra_cols = []
    if labels.exists():
        shutil.copy2(labels, labels.with_name("labels_old.csv"))
        with open(labels, newline="") as fh:
            reader = csv.DictReader(fh)
            extra_cols = [c for c in reader.fieldnames if c not in ("file", "original_split", "session")]
            old = {Path(r["file"]).stem: r for r in reader}

    rows, unknown = [], []
    for p in list_images(C.DEFECT_ALL_DIR):
        try:
            number = int(p.stem)
        except ValueError:
            unknown.append(p.name)
            continue
        split, session = split_of(number)
        if split is None:
            unknown.append(p.name)
            continue
        row = {"file": p.name, "original_split": split, "session": session}
        for c in extra_cols:                                  # keep defect_type etc. if already filled in
            row[c] = old.get(p.stem, {}).get(c, "")
        rows.append(row)
    rows.sort(key=lambda r: int(Path(r["file"]).stem))

    with open(labels, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "original_split", "session"] + extra_cols)
        w.writeheader()
        w.writerows(rows)

    counts = Counter(r["original_split"] for r in rows)
    exts = Counter(Path(r["file"]).suffix.lower() for r in rows)
    print(f"Wrote {labels} with {len(rows)} rows: {dict(counts)}; extensions {dict(exts)}")
    print("Expected: test 100, Train 190, Val 30")
    if unknown:
        print(f"WARNING: {len(unknown)} file(s) have no number in a known range and were left out: {unknown[:10]}")


if __name__ == "__main__":
    main()
