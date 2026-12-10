"""Shared helpers: image lists, score files, seeds and speed measurement."""
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch

import config as C

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SCORE_COLUMNS = ["method", "setting", "run", "eval_set", "group", "file", "label", "score"]


def list_images(folder):
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT)


def eval_sets(root=None):
    """Evaluation sets whose folders all exist, as {name: [(folder, label, group)]}."""
    sets = C.EVAL_SETS if root is None else C.make_eval_sets(root)
    out = {}
    for name, parts in sets.items():
        if name == "test2" and not C.RUN_TEST2:
            continue
        missing = [str(f) for f, _ in parts if not Path(f).is_dir()]
        if missing:
            if name != "test2":
                print(f"[skip] evaluation set '{name}': folder not found: {', '.join(missing)}")
            continue
        out[name] = [(Path(f), lab, Path(f).name) for f, lab in parts]
    return out


def score_path(method, setting, run):
    return C.OUT / "scores" / f"{method}__{setting}__run{run}.csv"


def write_scores(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SCORE_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"[saved] {path} ({len(rows)} rows)")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device():
    if C.ACCELERATOR == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def read_list(path):
    return [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


@torch.no_grad()
def _times_ms(fn, x, warmup, iters):
    """Wall-clock time of each forward pass (synchronised on GPU), in ms."""
    sync = torch.cuda.synchronize if x.is_cuda else (lambda: None)
    for _ in range(warmup):
        fn(x)
    sync()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn(x)
        sync()
        times.append((time.perf_counter() - t0) * 1000.0)
    return np.array(times)


def measure_speed(method, fn, module, dev, extra=None):
    """Median latency (batch 1, IQR) and throughput (batch SPEED_BATCH) of fn on random 224x224 images in [0, 1].
    The time includes each model's own resizing and normalisation."""
    h, w = C.SPEED_IMAGE_SIZE
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    t1 = _times_ms(fn, torch.rand(1, 3, h, w, device=dev), C.SPEED_WARMUP, C.SPEED_ITERS)
    tb = _times_ms(fn, torch.rand(C.SPEED_BATCH, 3, h, w, device=dev), 3, max(5, C.SPEED_ITERS // 20))
    params = sum(p.numel() for p in module.parameters()) / 1e6
    buffers = sum(b.numel() for b in module.buffers()) / 1e6
    q1, med, q3 = np.percentile(t1, [25, 50, 75])
    row = {
        "method": method,
        "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "latency_ms_batch1": round(float(med), 3),
        "latency_iqr_ms": f"{q1:.2f}-{q3:.2f}",
        "fps_batch1": round(1000.0 / float(med), 1),
        "throughput_img_per_s": round(C.SPEED_BATCH / (float(np.median(tb)) / 1000.0), 1),
        "params_M": round(params, 2),
        "buffers_M": round(buffers, 2),   # memory banks (PatchCore, AnomalyDINO, PaDiM) are stored as buffers
        "peak_gpu_mem_MB": round(torch.cuda.max_memory_allocated() / 2**20, 1) if dev.type == "cuda" else "",
    }
    row.update(extra or {})
    path = C.OUT / "speed" / f"{method}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        w.writeheader()
        w.writerow(row)
    print(f"[speed] {method}: {row['latency_ms_batch1']} ms/image (median), {row['throughput_img_per_s']} img/s (batch)")
    return row


def model_path(kind, method, setting, run, ext=".pt"):
    """Where the trained weights of one run are kept: models/<kind>/<method>__<setting>__run<r>.pt"""
    p = C.MODELS_DIR / kind / f"{method}__{setting}__run{run}{ext}"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save_training_log(method, setting, run, rows):
    """Epoch-wise training curve of one run -> results/training_logs/<method>__<setting>__run<r>.csv"""
    if not rows:
        return
    import pandas as pd
    C.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(C.LOGS_DIR / f"{method}__{setting}__run{run}.csv", index=False)
