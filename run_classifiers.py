"""Step 4: supervised classifiers trained on normal AND defective images (the comparison baseline).

The 12 architectures and the training protocol follow the PharmaVision paper:
  ImageNet weights, all layers fine-tuned, 224 x 224 input, Adam (lr 1e-4, weight decay 1e-4), batch 16,
  up to 100 epochs, 1-epoch linear warm-up then cosine decay to 1% of the base rate, cross-entropy loss,
  offline augmentation (2 augmented copies per training image: flips, rotation +/-12 deg, brightness and
  contrast +/-7%), checkpoint chosen by validation F2-score at threshold 0.40, early stopping after 15 epochs.
Differences: 3 seeds instead of 1, and padded (not stretched) images.
In the scarcity runs the classifiers still choose their checkpoint with all 30 validation defects. A factory with
only 5 defects would not have these, so this favours the classifiers: the comparison with anomaly detection is
conservative.

  python run_classifiers.py                      # all 12, full training set (190 defects), 3 seeds
  python run_classifiers.py --models efficientnet_v2_s swin_b
  python run_classifiers.py --scarcity           # defect scarcity: 50/20/10/5 defects (CLS_SCARCITY_MODELS)
  python run_classifiers.py --unseen             # unseen defect type (needs a defect_type column in labels.csv)

Score of an image = predicted probability of "defective". Classifiers are not scored on test1_alldefects
(220 of those defects were used for training or validation), except in the unseen-type experiment.
"""
import argparse
import copy
import csv
import math
import random
import time
import traceback

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T

import config as C
from common import (device, eval_sets, list_images, measure_speed, model_path, read_list, save_training_log,
                    score_path, set_seed, write_scores)

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
TORCHVISION = {"alexnet": "alexnet", "vgg19": "vgg19", "googlenet": "googlenet", "resnet50": "resnet50",
               "densenet169": "densenet169", "shufflenet_v2": "shufflenet_v2_x1_0",
               "mobilenet_v3_small": "mobilenet_v3_small", "efficientnet_v2_s": "efficientnet_v2_s",
               "vit_b_32": "vit_b_32", "swin_b": "swin_b"}
TIMM = {"xception": "legacy_xception", "dla34": "dla34"}


def build_classifier(name):
    """ImageNet-pretrained network with a 2-class head."""
    if name in TIMM:
        import timm
        return timm.create_model(TIMM[name], pretrained=True, num_classes=2)
    from torchvision import models
    m = models.get_model(TORCHVISION[name], weights="DEFAULT")
    if name == "googlenet":                  # drop the two auxiliary heads (used only for the original ImageNet training)
        m.aux_logits, m.aux1, m.aux2 = False, None, None
    if name in ("alexnet", "vgg19"):
        m.classifier[6] = nn.Linear(m.classifier[6].in_features, 2)
    elif name in ("googlenet", "resnet50", "shufflenet_v2"):
        m.fc = nn.Linear(m.fc.in_features, 2)
    elif name == "densenet169":
        m.classifier = nn.Linear(m.classifier.in_features, 2)
    elif name == "mobilenet_v3_small":
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, 2)
    elif name == "efficientnet_v2_s":
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
    elif name == "vit_b_32":
        m.heads.head = nn.Linear(m.heads.head.in_features, 2)
    elif name == "swin_b":
        m.head = nn.Linear(m.head.in_features, 2)
    return m


def load_rgb(path):
    return Image.open(path).convert("RGB").resize((C.CLS_IMAGE_SIZE, C.CLS_IMAGE_SIZE), Image.BILINEAR)


def augment(img, rng):
    """One offline augmentation: random flips, rotation +/-12 degrees, brightness and contrast +/-7%."""
    if rng.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if rng.random() < 0.5:
        img = img.transpose(Image.FLIP_TOP_BOTTOM)
    img = img.rotate(rng.uniform(-12, 12), resample=Image.BILINEAR, fillcolor=img.getpixel((0, 0)))
    img = T.functional.adjust_brightness(img, rng.uniform(0.93, 1.07))
    return T.functional.adjust_contrast(img, rng.uniform(0.93, 1.07))


class Items(Dataset):
    def __init__(self, images, labels, names):
        self.images, self.labels, self.names = images, labels, names
        self.tf = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.tf(self.images[i]), self.labels[i], self.names[i]


def training_set(normal_paths, defect_paths, seed):
    """Original images plus CLS_OFFLINE_COPIES augmented copies of each (fixed seed)."""
    rng = random.Random(seed)
    images, labels, names = [], [], []
    for paths, lab in ((normal_paths, 0), (defect_paths, 1)):
        for p in paths:
            img = load_rgb(p)
            images.append(img)
            labels.append(lab)
            names.append(p.name)
            for c in range(C.CLS_OFFLINE_COPIES):
                images.append(augment(img, rng))
                labels.append(lab)
                names.append(f"{p.stem}_aug{c}")
    return Items(images, labels, names)


def plain_set(paths, label):
    return Items([load_rgb(p) for p in paths], [label] * len(paths), [p.name for p in paths])


@torch.no_grad()
def probs(model, ds, dev):
    model.eval()
    out_p, out_n = [], []
    for x, _, n in DataLoader(ds, batch_size=C.EVAL_BATCH):
        out_p += torch.softmax(model(x.to(dev)), 1)[:, 1].float().cpu().tolist()
        out_n += list(n)
    return out_n, np.array(out_p)


def f2_score(y, p, thr):
    pred = p >= thr
    tp = np.sum(pred & (y == 1))
    fp = np.sum(pred & (y == 0))
    fn = np.sum(~pred & (y == 1))
    return 5 * tp / max(1, 5 * tp + 4 * fn + fp)


def labels_by_split():
    with open(C.LABELS, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def train(name, train_ds, val_ds, seed, balance):
    dev = device()
    set_seed(seed)
    g = torch.Generator().manual_seed(seed)
    if balance:
        y = np.array(train_ds.labels)
        w = np.where(y == 1, 1.0 / max(1, y.sum()), 1.0 / max(1, (y == 0).sum()))
        sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.double), len(y), replacement=True, generator=g)
        dl = DataLoader(train_ds, batch_size=C.CLS_BATCH, sampler=sampler, num_workers=0)
    else:
        dl = DataLoader(train_ds, batch_size=C.CLS_BATCH, shuffle=True, generator=g, num_workers=0)
    model = build_classifier(name).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=C.CLS_LR, weight_decay=C.CLS_WEIGHT_DECAY)
    steps_per_epoch, total = len(dl), len(dl) * C.CLS_EPOCHS

    def lr_factor(step):                      # 1-epoch linear warm-up, then cosine decay to 1% of the base rate
        if step < steps_per_epoch:
            return (step + 1) / steps_per_epoch
        t = (step - steps_per_epoch) / max(1, total - steps_per_epoch)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    loss_fn = nn.CrossEntropyLoss()
    y_val = np.array(val_ds.labels)
    best, best_state, best_epoch, wait = -1.0, None, 0, 0
    history = []
    for epoch in range(C.CLS_EPOCHS):
        model.train()
        tot, n_seen = 0.0, 0
        for x, y, _ in dl:
            loss = loss_fn(model(x.to(dev)), torch.as_tensor(y).to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(x)
            n_seen += len(x)
        _, p = probs(model, val_ds, dev)
        if C.CLS_SELECT == "auroc":
            from sklearn.metrics import roc_auc_score
            crit = roc_auc_score(y_val, p)
        else:
            crit = f2_score(y_val, p, C.CLS_THRESHOLD)
        history.append({"epoch": epoch + 1, "train_loss": tot / max(1, n_seen), f"val_{C.CLS_SELECT}": crit,
                        "lr": sched.get_last_lr()[0]})
        if crit > best:
            best, best_state, best_epoch, wait = crit, copy.deepcopy(model.state_dict()), epoch + 1, 0
        else:
            wait += 1
        print(f"  epoch {epoch + 1:3d}  loss {tot / max(1, n_seen):.4f}  val {C.CLS_SELECT} {crit:.4f}  "
              f"(best {best:.4f})", flush=True)
        if wait >= C.CLS_PATIENCE:
            break
    model.load_state_dict(best_state)
    model.history = [dict(h, best=(h["epoch"] == best_epoch)) for h in history]
    return model, best_epoch


def run(name, setting, run_id, defect_files, seed, speed=False, exclude_type=None):
    out_path = score_path(name, setting, run_id)
    if out_path.exists():
        print(f"[done] {out_path.name}")
        return
    print(f"\n=== {name} | {setting} | run {run_id} | {len(defect_files)} training defects ===", flush=True)
    rows_lab = labels_by_split()
    val_def = [r["file"] for r in rows_lab if r["original_split"].lower() == "val"
               and (exclude_type is None or r.get("defect_type") != exclude_type)]
    t0 = time.time()
    train_ds = training_set(list_images(C.TRAIN_DIR), [C.DEFECT_ALL_DIR / f for f in defect_files], seed)
    val_ds = Items(plain_set(list_images(C.VAL_DIR), 0).images + plain_set([C.DEFECT_ALL_DIR / f for f in val_def], 1).images,
                   [0] * len(list_images(C.VAL_DIR)) + [1] * len(val_def), [""] * (len(list_images(C.VAL_DIR)) + len(val_def)))
    balance = C.CLS_SCARCITY_BALANCE and len(defect_files) < len(list_images(C.TRAIN_DIR))
    model, best_epoch = train(name, train_ds, val_ds, seed, balance)
    fit_s = time.time() - t0
    dev = device()
    rows = []
    for set_name, parts in eval_sets().items():
        if set_name == "test1_alldefects" and exclude_type is None:
            continue
        for folder, label, group in parts:
            names, p = probs(model, plain_set(list_images(folder), label), dev)
            rows += [{"method": name, "setting": setting, "run": run_id, "eval_set": set_name, "group": group,
                      "file": n, "label": label, "score": float(s)} for n, s in zip(names, p)]
    write_scores(out_path, rows)
    save_training_log(name, setting, run_id, model.history)
    if C.KEEP_MODELS:
        torch.save(model.state_dict(), model_path("classifiers", name, setting, run_id))
    print(f"  best epoch {best_epoch}, {fit_s / 60:.1f} min")
    if speed and not (C.OUT / "speed" / f"{name}.csv").exists():
        model.eval()
        norm = T.Normalize(MEAN, STD)
        measure_speed(name, lambda x: torch.softmax(model(norm(x)), 1)[:, 1], model, dev,
                      extra={"fit_seconds": round(fit_s, 1), "best_epoch": best_epoch})
    del model
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def safe(*args, **kw):
    try:
        run(*args, **kw)
    except Exception as e:                                   # noqa: BLE001
        log = C.OUT / "errors.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(f"\n### {args[:3]}\n{traceback.format_exc()}")
        print(f"[ERROR] {args[:3]}: {type(e).__name__}: {e}  (details in {log}; continuing)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=None, choices=C.CLASSIFIERS)
    ap.add_argument("--scarcity", action="store_true", help="only the defect-scarcity runs")
    ap.add_argument("--unseen", action="store_true", help="only the unseen-defect-type runs")
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="e.g. --seeds 7 (default: CLS_SEEDS_FULL)")
    ap.add_argument("--noaug", action="store_true", help="ablation: no offline augmentation (setting 'noaug')")
    a = ap.parse_args()
    rows_lab = labels_by_split()
    train_def = sorted(r["file"] for r in rows_lab if r["original_split"].lower() == "train")
    print(f"Training defects available: {len(train_def)}")

    if a.unseen:
        if "defect_type" not in rows_lab[0]:
            raise SystemExit("labels.csv has no defect_type column; label the defect types first (see README).")
        types = sorted({r["defect_type"] for r in rows_lab if r.get("defect_type")})
        for name in a.models or C.CLS_SCARCITY_MODELS[:1]:
            for t in types:
                keep = sorted(r["file"] for r in rows_lab if r["original_split"].lower() == "train"
                              and r.get("defect_type") != t)
                if len(keep) < len(train_def):
                    safe(name, f"unseen_{t}", 0, keep, C.CLS_SEEDS_FULL[0], exclude_type=t)
        return
    if a.scarcity:
        for name in a.models or C.CLS_SCARCITY_MODELS:
            for n in C.CLS_SCARCITY_N:
                for r in range(C.CLS_SCARCITY_RUNS):
                    safe(name, f"n{n}", r, read_list(f"splits/scarcity/n{n}_run{r}.txt"), C.CLS_SEEDS_FULL[0] + r)
        return
    if a.noaug:
        C.CLS_OFFLINE_COPIES = 0
        for name in a.models or C.CLS_SCARCITY_MODELS[:1]:
            safe(name, "noaug", C.CLS_SEEDS_FULL[0], train_def, C.CLS_SEEDS_FULL[0])
        return
    seeds = a.seeds or C.CLS_SEEDS_FULL
    for name in a.models or C.CLASSIFIERS:
        for seed in seeds:
            safe(name, "full", seed, train_def, seed, speed=True)


if __name__ == "__main__":
    main()
