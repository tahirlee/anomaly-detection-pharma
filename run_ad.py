"""Step 2: anomaly detection models (Anomalib), trained on normal PharmaVision images only.

Examples:
  python run_ad.py                         # all models: full training set, then few-shot / training-size curve
  python run_ad.py --models patchcore padim
  python run_ad.py --full-only             # skip few-shot
  python run_ad.py --fewshot-only
  python run_ad.py --list                  # show the models and their families
Finished runs are skipped, so you can stop and restart at any time.
Each run writes results/scores/<method>__<setting>__run<r>.csv with one score per image.
"""
import argparse
import shutil
import time
import traceback
from pathlib import Path

import config as C
from ad_core import CLASS_NAMES, fit, free, save_figure_maps, score_eval_sets
from common import (device, eval_sets, list_images, measure_speed, model_path, read_list, score_path, set_seed,
                    write_scores)


def run_one(name, setting, run, train_dir, k_shot=0, speed=False, maps=False):
    out_path = score_path(name, setting, run)
    if out_path.exists():
        print(f"[done] {out_path.name}")
        return
    print(f"\n=== {name} | {setting} | run {run} ===", flush=True)
    set_seed(run)
    t0 = time.time()
    run_dir = C.WORK / "anomalib" / f"{name}__{setting}__run{run}"
    model, engine = fit(name, train_dir, C.VAL_DIR, run, run_dir, k_shot=k_shot)
    fit_s = time.time() - t0
    write_scores(out_path, score_eval_sets(name, model, eval_sets(), setting, run))
    if maps and not (C.OUT / "maps" / f"{name}.npz").exists():
        save_figure_maps(name, model)
    if speed and not (C.OUT / "speed" / f"{name}.csv").exists():
        dev = device()
        model = model.to(dev).eval()
        measure_speed(name, lambda x: model(x), model, dev, extra={"fit_seconds": round(fit_s, 1)})
    keep_model_and_log(name, setting, run, model, run_dir)
    shutil.rmtree(run_dir, ignore_errors=True)      # the model and its log are kept in models/ and results/
    del model, engine
    free()


def keep_model_and_log(name, setting, run, model, run_dir):
    """Save the trained weights (models/anomaly_detection/...) and the epoch-wise training log
    (results/training_logs/...). Memory-bank models have no training curve; their weights hold the memory bank."""
    import torch
    if C.KEEP_MODELS and not setting.startswith("k"):    # few-shot runs: the image lists in splits/ define them
        torch.save(model.state_dict(), model_path("anomaly_detection", name, setting, run))
    logs = sorted(Path(run_dir).glob("logs/**/metrics.csv"))
    if logs:
        C.LOGS_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(logs[-1], C.LOGS_DIR / f"{name}__{setting}__run{run}.csv")


def fewshot_dir(k, r):
    """Copy the k listed training images into their own folder (copies work on Windows too)."""
    d = C.WORK / "fewshot" / f"k{k}_run{r}" / "normal"
    if not d.exists():
        d.mkdir(parents=True)
        for fname in read_list(Path("splits") / "fewshot" / f"k{k}_run{r}.txt"):
            shutil.copy2(C.TRAIN_DIR / fname, d / fname)
    return d


def safe(fn, *args, **kw):
    """Run one experiment; if it fails, log the error and continue with the next one."""
    try:
        fn(*args, **kw)
    except Exception as e:                                   # noqa: BLE001
        log = C.OUT / "errors.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(f"\n### {args[:3]}\n{traceback.format_exc()}")
        print(f"[ERROR] {args[:3]}: {type(e).__name__}: {e}  (details in {log}; continuing)")
        free()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=C.AD_MODELS, choices=list(CLASS_NAMES))
    ap.add_argument("--full-only", action="store_true")
    ap.add_argument("--fewshot-only", action="store_true")
    ap.add_argument("--no-speed", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=None,
                    help="seeds for trainable models (default: SEEDS_TRAINABLE in config.py), e.g. --seeds 0")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for m in C.AD_MODELS:
            print(f"  {m:22s} {C.FAMILY.get(m, '')}{'  (3 seeds)' if m in C.TRAINABLE else ''}")
        return
    print(f"Training folder: {C.TRAIN_DIR} ({len(list_images(C.TRAIN_DIR))} normal images)")

    if not a.fewshot_only:
        for name in a.models:
            seeds = (a.seeds or C.SEEDS_TRAINABLE) if name in C.TRAINABLE else [0]
            setting = "zeroshot" if name == "winclip" else "full"   # WinCLIP: no PharmaVision images at all
            for seed in seeds:
                safe(run_one, name, setting, seed, C.TRAIN_DIR, speed=not a.no_speed, maps=True)

    if not a.full_only:
        for name in [m for m in a.models if m in C.FEWSHOT_MODELS]:
            for k in C.FEWSHOT_K:
                if k < C.FEWSHOT_MIN_K.get(name, 1) or k > C.FEWSHOT_MAX_K.get(name, 10**6):
                    continue
                for r in range(C.FEWSHOT_RUNS):
                    safe(run_one, name, f"k{k}", r, fewshot_dir(k, r), k_shot=k)


if __name__ == "__main__":
    main()
