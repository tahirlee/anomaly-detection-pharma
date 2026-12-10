"""Step 1: check the folders and write the fixed few-shot and scarcity lists.

Run once:  python make_splits.py
Writes:    splits/fewshot/k{K}_run{R}.txt   (normal training images for few-shot runs)
           splits/scarcity/n{N}_run{R}.txt  (defective training images for the classifier)
           splits/folder_counts.csv
The lists use fixed seeds, so anyone can recreate exactly the same splits.
"""
import csv
import hashlib
import random
from collections import defaultdict
from pathlib import Path

import config as C
from common import list_images

SPLITS = Path("splits")


def check_folders():
    print("Folder check")
    rows = []
    folders = {"train/normal": C.TRAIN_DIR, "val/normal": C.VAL_DIR}
    for name, parts in C.EVAL_SETS.items():
        for f, _ in parts:
            if Path(f) not in folders.values():
                folders[f"{name}:{Path(f).name}"] = Path(f)
    for name, f in folders.items():
        n = len(list_images(f))
        rows.append({"folder": name, "path": str(f), "images": n})
        print(f"  {name:32s} {n:5d}  {f}")
    SPLITS.mkdir(exist_ok=True)
    with open(SPLITS / "folder_counts.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["folder", "path", "images"])
        w.writeheader()
        w.writerows(rows)


def check_duplicates():
    """Identical image files in different PharmaVision splits would leak information."""
    groups = {"train": C.TRAIN_DIR, "val": C.VAL_DIR,
              "test1_normal": C.DATA / "test1" / "normal", "test1_defective": C.DATA / "test1" / "defective"}
    seen = defaultdict(list)
    for g, f in groups.items():
        for p in list_images(f):
            seen[hashlib.md5(p.read_bytes()).hexdigest()].append(f"{g}/{p.name}")
    dup = [v for v in seen.values() if len({x.split('/')[0] for x in v}) > 1]
    if dup:
        print(f"WARNING: {len(dup)} identical image(s) found in more than one split, e.g. {dup[:3]}")
    else:
        print("Duplicate check: no identical images across train / val / test1.")


def check_labels():
    if not C.LABELS.exists():
        print(f"WARNING: {C.LABELS} not found; the classifier and session analysis need it.")
        return []
    with open(C.LABELS, newline="") as fh:
        rows = list(csv.DictReader(fh))
    present = {p.name for p in list_images(C.DEFECT_ALL_DIR)}
    missing = [r["file"] for r in rows if r["file"] not in present]
    print(f"labels.csv: {len(rows)} rows; {len(rows) - len(missing)} match files in {C.DEFECT_ALL_DIR}")
    if missing:
        print(f"WARNING: {len(missing)} file(s) listed in labels.csv are missing, e.g. {missing[:5]}")
    return rows


def write_fewshot():
    names = [p.name for p in list_images(C.TRAIN_DIR)]
    out = SPLITS / "fewshot"
    out.mkdir(parents=True, exist_ok=True)
    for k in C.FEWSHOT_K:
        for r in range(C.FEWSHOT_RUNS):
            pick = random.Random(1000 * k + r).sample(names, k)
            (out / f"k{k}_run{r}.txt").write_text("\n".join(sorted(pick)) + "\n", encoding="utf-8")
    print(f"Few-shot lists: k = {C.FEWSHOT_K}, {C.FEWSHOT_RUNS} lists each -> {out}")


def write_scarcity(label_rows):
    train_def = sorted(r["file"] for r in label_rows if r["original_split"].lower() == "train")
    if not train_def:
        print("No 'Train' rows in labels.csv; scarcity lists not written.")
        return
    out = SPLITS / "scarcity"
    out.mkdir(parents=True, exist_ok=True)
    for n in C.CLS_SCARCITY_N:
        for r in range(C.CLS_SCARCITY_RUNS):
            pick = random.Random(5000 + 100 * n + r).sample(train_def, n)
            (out / f"n{n}_run{r}.txt").write_text("\n".join(sorted(pick)) + "\n", encoding="utf-8")
    print(f"Scarcity lists: n = {C.CLS_SCARCITY_N} of {len(train_def)} training defects, "
          f"{C.CLS_SCARCITY_RUNS} lists each -> {out}")


if __name__ == "__main__":
    check_folders()
    check_duplicates()
    rows = check_labels()
    write_fewshot()
    write_scarcity(rows)
