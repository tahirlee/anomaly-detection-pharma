"""Step 3: convolutional autoencoder baseline, trained on normal images only.

  python run_autoencoder.py
Score of an image = mean of the top 1% pixel reconstruction errors.
"""
import gc
import time

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

import config as C
from common import (device, eval_sets, list_images, measure_speed, model_path, save_training_log, score_path,
                    set_seed, write_scores)


class CAE(nn.Module):
    def __init__(self, z=128):
        super().__init__()

        def down(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.LeakyReLU(0.2))

        def up(i, o):
            return nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.ReLU())

        self.enc = nn.Sequential(down(3, 32), down(32, 64), down(64, 128), down(128, z))          # 224 -> 14
        self.dec = nn.Sequential(up(z, 128), up(128, 64), up(64, 32),
                                 nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid())               # 14 -> 224

    def forward(self, x):
        return self.dec(self.enc(x))


def error_map(model, x):
    return ((model(x) - x) ** 2).mean(1)                      # per-pixel squared error, shape (B, H, W)


def image_score(model, x):
    err = error_map(model, x).flatten(1)
    k = max(1, int(err.shape[1] * C.AE_TOP_PERCENT / 100))
    return err.topk(k, dim=1).values.mean(1)


class Images(Dataset):
    def __init__(self, paths):
        self.paths = paths
        self.tf = T.Compose([T.Resize((C.AE_IMAGE_SIZE, C.AE_IMAGE_SIZE)), T.ToTensor()])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), self.paths[i].name


def train_ae(train_dir, seed):
    set_seed(seed)
    dev = device()
    model = CAE().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=C.AE_LR)
    dl = DataLoader(Images(list_images(train_dir)), batch_size=C.AE_BATCH, shuffle=True,
                    num_workers=C.NUM_WORKERS, drop_last=False)
    model.train()
    history = []
    for epoch in range(C.AE_EPOCHS):
        total = 0.0
        for x, _ in dl:
            x = x.to(dev)
            loss = ((model(x) - x) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(x)
        history.append({"epoch": epoch + 1, "train_loss": total / len(dl.dataset)})
        if epoch % 20 == 0 or epoch == C.AE_EPOCHS - 1:
            print(f"  epoch {epoch + 1}/{C.AE_EPOCHS}  loss {total / len(dl.dataset):.5f}")
    model.history = history
    return model.eval()


@torch.no_grad()
def ae_score_files(model, paths, map_size=None):
    """Scores (and optionally error maps resized to map_size) for a list of image paths."""
    import numpy as np
    import torch.nn.functional as F
    dev = device()
    scores, maps = {}, {}
    for x, names in DataLoader(Images(list(paths)), batch_size=C.EVAL_BATCH):
        x = x.to(dev)
        for n, sc in zip(names, image_score(model, x).cpu().tolist()):
            scores[n] = sc
        if map_size is not None:
            m = F.interpolate(error_map(model, x).unsqueeze(1), size=(map_size, map_size), mode="bilinear",
                              align_corners=False)[:, 0].cpu().numpy()
            for n, a in zip(names, m):
                maps[n] = a.astype(np.float32)   # float32: some models (e.g. CS-Flow) exceed the float16 range
    return scores, maps


def run(seed, speed):
    out_path = score_path("autoencoder", "full", seed)
    if out_path.exists():
        print(f"[done] {out_path.name}")
        return
    print(f"\n=== autoencoder | full | run {seed} ===")
    t0 = time.time()
    model = train_ae(C.TRAIN_DIR, seed)
    fit_s = time.time() - t0
    rows = []
    for set_name, parts in eval_sets().items():
        for folder, label, group in parts:
            for n, sc in ae_score_files(model, list_images(folder))[0].items():
                rows.append({"method": "autoencoder", "setting": "full", "run": seed, "eval_set": set_name,
                             "group": group, "file": n, "label": label, "score": sc})
    write_scores(out_path, rows)
    save_training_log("autoencoder", "full", seed, model.history)
    if C.KEEP_MODELS:
        torch.save(model.state_dict(), model_path("anomaly_detection", "autoencoder", "full", seed))
    if speed:
        save_ae_maps(model)
        measure_speed("autoencoder", lambda x: image_score(model, x), model, device(),
                      extra={"fit_seconds": round(fit_s, 1)})
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def save_ae_maps(model):
    """Error maps of the figure images, for the heatmap figure (same format as ad_core.save_figure_maps)."""
    import numpy as np
    files, arrays = [], []
    for sub, n in C.FIGURE_IMAGES.items():
        paths = list_images(C.DATA / sub)[:n]
        _, maps = ae_score_files(model, paths, map_size=128)
        for p in paths:
            files.append(f"{sub}/{p.name}")
            arrays.append(maps[p.name])
    if arrays:
        out = C.OUT / "maps" / "autoencoder.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, files=np.array(files), maps=np.stack(arrays))


if __name__ == "__main__":
    for i, s in enumerate(C.AE_SEEDS):
        run(s, speed=(i == 0))
