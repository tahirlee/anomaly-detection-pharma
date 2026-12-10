"""Shared code for the anomaly detection models (Anomalib 2.8.0): build, fit and score."""
import gc
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image

import config as C
from common import device, list_images

CLASS_NAMES = {
    "patchcore": "Patchcore", "padim": "Padim", "cfa": "Cfa", "dfkde": "Dfkde", "dfm": "Dfm",
    "fastflow": "Fastflow", "cflow": "Cflow", "csflow": "Csflow", "uflow": "Uflow",
    "stfpm": "Stfpm", "reverse_distillation": "ReverseDistillation", "efficient_ad": "EfficientAd",
    "uninet": "UniNet", "ganomaly": "Ganomaly", "draem": "Draem", "dsr": "Dsr",
    "supersimplenet": "Supersimplenet", "glass": "Glass",
    "dinomaly": "Dinomaly", "inp_former": "InpFormer", "anomaly_dino": "AnomalyDINO", "winclip": "WinClip",
}
VIT14 = {"dinomaly", "inp_former", "anomaly_dino"}      # DINOv2 ViT-*/14: sizes must be multiples of 14


def _round14(size):
    return int(round(size / 14) * 14)


def make_pre_processor(name, cls, image_size):
    """Pre-processor at a given square size, without centre cropping (our tablets reach the image border)."""
    if name in ("dinomaly", "inp_former"):
        s = _round14(image_size)
        return cls.configure_pre_processor(image_size=(s, s), crop_size=s)
    if name == "anomaly_dino":
        s = _round14(image_size)
        return cls.configure_pre_processor(image_size=(s, s))
    return cls.configure_pre_processor(image_size=(image_size, image_size))


def build_model(name, k_shot=0, image_size=None, overrides=None):
    from anomalib import models as M
    cls = getattr(M, CLASS_NAMES[name])
    kw = dict(C.MODEL_KWARGS.get(name, {}))
    kw.update(overrides or {})
    if name == "winclip":
        # Few-shot WinCLIP takes its k reference images from the training folder of the datamodule,
        # which for few-shot runs contains exactly the k listed images.
        kw["k_shot"] = k_shot
    if image_size is not None:
        kw["pre_processor"] = make_pre_processor(name, cls, image_size)
    elif name in ("dinomaly", "inp_former"):
        # Their default resizes to 448 and crops the centre to 392, cutting off the image border, where
        # chips on tightly cropped tablets are. Resize to 392 with no crop instead.
        kw["pre_processor"] = cls.configure_pre_processor(image_size=(392, 392), crop_size=392)
    # post_processor=False keeps the raw anomaly score (no normalisation, no Anomalib threshold);
    # thresholds are set later in evaluate.py from validation-normal images only.
    return cls(post_processor=False, evaluator=False, visualizer=False, **kw)


def make_engine(name, run_dir, callbacks=None):
    from anomalib.engine import Engine
    from lightning.pytorch.loggers import CSVLogger
    extra = {"callbacks": callbacks} if callbacks else {}
    logger = CSVLogger(save_dir=str(run_dir), name="logs", version=0)   # epoch-wise training curves
    return Engine(default_root_dir=str(run_dir), accelerator=C.ACCELERATOR, devices=1,
                  logger=logger, **C.TRAIN_ARGS.get(name, {}), **extra)


def _patchcore_low_memory_callback():
    """PatchCore keeps every training patch feature on the GPU and then copies them all once more before
    coreset selection. With many training images (rotation ablation, x4) that needs about 10 GB.
    This keeps the features in CPU memory and fills one GPU tensor for the coreset selection.
    The memory bank and the scores are the same; only the GPU memory use is lower (about half)."""
    from lightning.pytorch.callbacks import Callback
    from anomalib.models.components import KCenterGreedy
    from anomalib.models.image.patchcore.torch_model import PatchcoreModel

    def subsample_low_memory(self, sampling_ratio, embeddings=None):
        store = self.embedding_store
        dev = next(self.feature_extractor.parameters()).device
        n = sum(e.shape[0] for e in store)
        bank = torch.empty((n, store[0].shape[1]), dtype=store[0].dtype, device=dev)
        i = 0
        while store:
            e = store.pop(0)
            bank[i:i + e.shape[0]] = e.to(dev)
            i += e.shape[0]
        self.memory_bank = KCenterGreedy(embedding=bank, sampling_ratio=sampling_ratio).sample_coreset()
        del bank

    PatchcoreModel.subsample_embedding = subsample_low_memory

    class OffloadEmbeddings(Callback):
        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            st = pl_module.model.embedding_store
            if st and st[-1].is_cuda:
                st[-1] = st[-1].cpu()

    return OffloadEmbeddings()


def make_datamodule(name, train_dir, val_dir, seed):
    from anomalib.data import Folder
    return Folder(
        name="pv_ad", root=None,
        normal_dir=str(Path(train_dir).resolve()),
        # Anomalib's own validation/test sets point to a folder of normal images. They are not used for
        # any result: all scores are computed in score_files(), and thresholds in evaluate.py.
        normal_test_dir=str(Path(val_dir).resolve()),
        abnormal_dir=None,
        train_batch_size=C.TRAIN_BATCH.get(name, C.DEFAULT_TRAIN_BATCH),
        eval_batch_size=C.EVAL_BATCH_MODEL.get(name, C.EVAL_BATCH), num_workers=C.NUM_WORKERS,
        test_split_mode="from_dir", val_split_mode="same_as_test", seed=seed,
    )


def fit(name, train_dir, val_dir, seed, run_dir, k_shot=0, image_size=None, overrides=None,
        low_memory=False):
    """Build and fit one model. For WinCLIP, fit() only sets the model up (prompts, reference images).
    low_memory=True (PatchCore only): keep training features in CPU memory, see above."""
    from lightning.pytorch import seed_everything
    seed_everything(seed, workers=True)
    model = build_model(name, k_shot=k_shot, image_size=image_size, overrides=overrides)
    callbacks = [_patchcore_low_memory_callback()] if (low_memory and name == "patchcore") else None
    engine = make_engine(name, run_dir, callbacks=callbacks)
    engine.fit(model=model, datamodule=make_datamodule(name, train_dir, val_dir, seed))
    return model, engine


def _load(path):
    return TF.to_tensor(Image.open(path).convert("RGB"))


@torch.no_grad()
def score_files(model, paths, batch_size, dev, map_size=None):
    """Raw anomaly score (and optionally the anomaly map, resized to map_size) for every image.

    Uses the model's forward pass (Anomalib pre-processing -> model, no post-processing), the same path
    that is timed in the speed test. Images of different sizes are processed in separate batches.
    """
    model = model.to(dev).eval()
    scores, maps = {}, {}
    batch, names = [], []

    def flush():
        if not batch:
            return
        pred = model(torch.stack(batch).to(dev))
        for n, s in zip(names, pred.pred_score.detach().float().reshape(-1).cpu().tolist()):
            scores[n] = s
        if map_size is not None and getattr(pred, "anomaly_map", None) is not None:
            m = pred.anomaly_map.detach().float()
            m = m.unsqueeze(1) if m.dim() == 3 else m
            m = F.interpolate(m, size=(map_size, map_size), mode="bilinear", align_corners=False)
            for n, a in zip(names, m[:, 0].cpu().numpy()):
                maps[n] = a.astype(np.float32)   # float32: some models (e.g. CS-Flow) exceed the float16 range
        batch.clear()
        names.clear()

    for p in paths:
        x = _load(p)
        if batch and (x.shape != batch[0].shape or len(batch) == batch_size):
            flush()
        batch.append(x)
        names.append(Path(p).name)
    flush()
    return scores, maps


def score_folder(model, folder, batch_size, dev):
    return score_files(model, list_images(folder), batch_size, dev)[0]


def eval_batch(name):
    return C.EVAL_BATCH_MODEL.get(name, C.EVAL_BATCH)


def score_eval_sets(name, model, sets, setting, run):
    """Score every evaluation set; returns rows for the score file."""
    dev = device()
    rows = []
    for set_name, parts in sets.items():
        for folder, label, group in parts:
            print(f"  scoring {set_name}/{group} ...", flush=True)
            for fname, s in score_folder(model, folder, eval_batch(name), dev).items():
                rows.append({"method": name, "setting": setting, "run": run, "eval_set": set_name,
                             "group": group, "file": fname, "label": label, "score": s})
    return rows


def save_figure_maps(name, model, root=None):
    """Anomaly maps of the figure images (first N files of selected folders), for the heatmap figure."""
    root = Path(root or C.DATA)
    files, arrays = [], []
    for sub, n in C.FIGURE_IMAGES.items():            # one folder at a time: file names can repeat across folders
        paths = list_images(root / sub)[:n]
        _, maps = score_files(model, paths, eval_batch(name), device(), map_size=128)
        for p in paths:
            if p.name in maps:
                files.append(f"{sub}/{p.name}")
                arrays.append(maps[p.name])
    if not arrays:
        print(f"  ({name} gives no anomaly maps; the heatmap figure will skip it)")
        return
    out = C.OUT / "maps" / f"{name}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, files=np.array(files), maps=np.stack(arrays))


def free(*objs):
    for o in objs:
        del o
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
