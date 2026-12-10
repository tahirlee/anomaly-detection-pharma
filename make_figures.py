"""Step 8: publication figures (PNG 300 dpi + PDF) in results/figures/. Run after evaluate.py.

  python make_figures.py

Fig 1  ROC curves on Test 1: best model of each family
Fig 2  Defect scarcity: classifier AUROC vs number of defective training images, with the best
       anomaly detection models (0 defects) for reference
Fig 3  Training-set size: AUROC vs number of normal training images (few-shot curve)
Fig 4  Accuracy vs speed: Test 1 AUROC vs latency, every model
Fig 5  AUROC of every model on Test 1, grouped by family
Fig 6  Score distributions of the best anomaly detection model and the best classifier, with reject limits
Fig 7  Anomaly heatmaps of the best models on test images
"""
import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

import config as C  # noqa: E402

FIG = C.OUT / "figures"
TABLES = C.OUT / "tables"
# Validated categorical palette, fixed order (one hue per family; never cycled).
FAMILY_NAME = {"Distillation": "Teacher–student"}


def FN(fam):
    """family name as written in the paper"""
    return FAMILY_NAME.get(fam, fam)


FAMILY_STYLE = {
    "Memory bank": ("#257de0", "o"), "Normalizing flow": ("#f47230", "s"), "Distillation": ("#00b894", "^"),
    "Reconstruction": ("#f2a600", "D"), "Synthetic anomaly": ("#ee7fac", "v"), "Foundation model": ("#008a17", "P"),
    "Vision-language": ("#6a4ce2", "X"), "Supervised CNN": ("#ec4647", "p"), "Supervised transformer": ("#ec4647", "h"),
}
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MAIN = ["full", "zeroshot"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 9, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight", "lines.linewidth": 1.6,
})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    print(f"[figure] {FIG / name}.png")


def style(method):
    return FAMILY_STYLE.get(C.FAMILY.get(method, ""), ("#999999", "o"))


NAMES = {"efficientnet_v2_s": "EfficientNetV2-S", "xception": "Xception", "swin_b": "Swin-B", "resnet50": "ResNet-50",
         "densenet169": "DenseNet-169", "vgg19": "VGG-19", "googlenet": "GoogLeNet", "shufflenet_v2": "ShuffleNetV2",
         "dla34": "DLA-34", "mobilenet_v3_small": "MobileNetV3-S", "alexnet": "AlexNet", "vit_b_32": "ViT-B/32",
         "anomaly_dino": "AnomalyDINO", "inp_former": "INP-Former", "dinomaly": "Dinomaly", "winclip": "WinCLIP",
         "uflow": "U-Flow", "csflow": "CS-Flow", "fastflow": "FastFlow", "cflow": "CFLOW-AD",
         "reverse_distillation": "Reverse Distillation", "stfpm": "STFPM", "efficient_ad": "EfficientAD",
         "uninet": "UniNet", "patchcore": "PatchCore", "cfa": "CFA", "dfm": "DFM", "padim": "PaDiM", "dfkde": "DFKDE",
         "supersimplenet": "SuperSimpleNet", "glass": "GLASS", "draem": "DRAEM", "ganomaly": "GANomaly", "dsr": "DSR",
         "autoencoder": "Autoencoder"}


def N(m):
    return NAMES.get(m, m)


def load():
    m = pd.read_csv(TABLES / "per_run_metrics.csv", encoding="utf-8-sig")
    files = sorted(glob.glob(str(C.OUT / "scores" / "*.csv")))
    s = pd.concat([pd.read_csv(f, encoding="utf-8") for f in files], ignore_index=True)
    s = s[[C.in_paper(a, b) for a, b in zip(s.method, s.setting)]]          # paper set only
    sp = sorted(glob.glob(str(C.OUT / "speed" / "*.csv")))
    speed = pd.concat([pd.read_csv(f, encoding="utf-8") for f in sp]) if sp else pd.DataFrame(columns=["method"])
    speed = speed[speed.method.isin(C.PAPER_METHODS)]
    return m, s, speed


def test1_auroc(m):
    t = m[(m.eval_set == "test1") & m.setting.isin(MAIN)]
    return t.groupby("method").AUROC.agg(["mean", "std"]).reset_index().sort_values("mean", ascending=False)


def median_run(m, method):
    """Run with the median AUROC on the PVAD test set (the only run for single-run methods)."""
    t = m[(m.method == method) & (m.eval_set == "test1") & m.setting.isin(MAIN)].sort_values("AUROC")
    return t.run.iloc[(len(t) - 1) // 2]


def fig1_roc(m, s):
    rank = test1_auroc(m)
    rank["family"] = rank.method.map(C.FAMILY)
    best = rank.groupby("family").first().reset_index().sort_values("mean", ascending=False)
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    for _, r in best.iterrows():
        d = s[(s.method == r.method) & s.setting.isin(MAIN) & (s.eval_set == "test1")]
        d = d[d.run == median_run(m, r.method)]                 # classifiers: run with the median AUROC
        fpr, tpr, _ = roc_curve(d.label, d.score)
        c, _ = style(r.method)
        ls = {"Supervised CNN": "--", "Supervised transformer": ":"}.get(r.family, "-")
        ax.plot(fpr, tpr, color=c, ls=ls, label=f"{N(r.method)} ({FN(r.family)}) {r['mean']:.3f}")
    ax.plot([0, 1], [0, 1], color=GRID, lw=1)
    ax.set(xlabel="False reject rate (normal tablets rejected)", ylabel="Detection rate (defects caught)",
           xlim=(0, 1), ylim=(0, 1.01))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=9, title="Model (family) AUROC",
              title_fontsize=9)
    save(fig, "Figure2_roc")


def fig2_scarcity(m):
    sc = m[(m.eval_set == "test1") & m.method.isin(C.CLS_SCARCITY_MODELS) &
           (m.setting.str.match(r"^n\d+$") | (m.setting == "full"))].copy()
    if sc.empty:
        return
    n_full = len(list(Path(C.TRAIN_DIR).glob("*"))) if Path(C.TRAIN_DIR).is_dir() else 190
    sc["n"] = sc.setting.map(lambda x: n_full if x == "full" else int(x[1:]))
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for i, meth in enumerate(C.CLS_SCARCITY_MODELS):
        d = sc[sc.method == meth].groupby("n").AUROC.agg(["mean", "std"]).reset_index().sort_values("n")
        if d.empty:
            continue
        ax.plot(d.n, d["mean"], color=SLOTS[i], marker="o", ms=4, label=f"{N(meth)} (supervised)")
        ax.fill_between(d.n, d["mean"] - d["std"].fillna(0), d["mean"] + d["std"].fillna(0), color=SLOTS[i],
                        alpha=0.15, lw=0)
    ad = test1_auroc(m)
    ad = ad[~ad.method.isin(C.CLASSIFIERS)].head(3)
    for j, (_, r) in enumerate(ad.iterrows()):
        ax.axhline(r["mean"], color=INK2, ls=[":", "--", "-."][j], lw=1, label=f"{N(r.method)} (anomaly detection, 0 defects)")
    ax.set_xscale("log")
    ax.set_xticks(sorted(sc.n.unique()))
    ax.set_xticklabels([str(v) for v in sorted(sc.n.unique())])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set(xlabel="Defective images used for training (log scale)", ylabel="AUROC on the PVAD test set")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9)
    save(fig, "Figure5_defect_scarcity")


def fig3_fewshot(m):
    fs = m[(m.eval_set == "test1") & m.method.isin(C.FEWSHOT_MODELS) &
           (m.setting.str.match(r"^k\d+$") | (m.setting == "full"))].copy()
    if fs.empty or not fs.setting.str.match(r"^k\d+$").any():
        return
    n_full = len(list(Path(C.TRAIN_DIR).glob("*"))) if Path(C.TRAIN_DIR).is_dir() else 190
    fs["k"] = fs.setting.map(lambda x: n_full if x == "full" else int(x[1:]))
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for i, meth in enumerate([x for x in C.FEWSHOT_MODELS if x in fs.method.unique()]):
        d = fs[fs.method == meth].groupby("k").AUROC.agg(["mean", "std"]).reset_index().sort_values("k")
        ax.plot(d.k, d["mean"], color=SLOTS[i], marker=style(meth)[1], ms=4, label=N(meth))
        ax.fill_between(d.k, d["mean"] - d["std"].fillna(0), d["mean"] + d["std"].fillna(0), color=SLOTS[i],
                        alpha=0.12, lw=0)
    zs = m[(m.eval_set == "test1") & (m.setting == "zeroshot")]
    if len(zs):                                   # WinCLIP with text prompts only (0 images): a reference line
        ax.axhline(zs.AUROC.mean(), color=INK2, lw=1, ls="--", label="WinCLIP zero-shot (0 images)")
    ax.set_xscale("log", base=2)
    ks = sorted(fs.k.unique())
    ax.set_xticks(ks)
    ax.set_xticklabels(["" if k == 128 and 190 in ks else str(k) for k in ks])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set(xlabel="Normal training images (log scale)", ylabel="AUROC on the PVAD test set")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9)
    save(fig, "Figure6_normal_training_images")


def fig4_speed(m, speed):
    if speed.empty:
        return
    a = test1_auroc(m).merge(speed[["method", "latency_ms_batch1"]], on="method")
    if a.empty:
        return
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for fam, (c, mk) in FAMILY_STYLE.items():
        d = a[a.method.map(C.FAMILY) == fam]
        if len(d):
            ax.scatter(d.latency_ms_batch1, d["mean"], s=32, color=c, marker=mk, label=FN(fam),
                       edgecolor="white", linewidth=0.8, zorder=3)
    # label only the best trade-offs (no faster model is more accurate) and the best classifier
    front, best_so_far = [], -1.0
    for _, r in a.sort_values("latency_ms_batch1").iterrows():
        if r["mean"] > best_so_far:
            front.append(r.method)
            best_so_far = r["mean"]
    cls = a[a.method.isin(C.CLASSIFIERS)].head(1).method.tolist()
    ad = a[~a.method.isin(C.CLASSIFIERS)].head(1).method.tolist()        # best anomaly detection method
    lab = a[a.method.isin(front + cls + ad)].sort_values("latency_ms_batch1")
    ax.plot(a.set_index("method").loc[front].latency_ms_batch1, a.set_index("method").loc[front]["mean"],
            color=INK2, lw=0.8, ls=":", zorder=2, label="best trade-offs")
    prev = None
    for _, r in lab.iterrows():
        off = (4, 2)
        if prev is not None and abs(r["mean"] - prev[1]) < 0.02 and r.latency_ms_batch1 / prev[0] < 1.5:
            off = (4, -11)                       # two labelled points close together: put this label below
        if r.method in ad:                       # crowded area: label below, with a short line
            ax.annotate(N(r.method), (r.latency_ms_batch1, r["mean"]), xytext=(12, -48), textcoords="offset points",
                        fontsize=9, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
            continue
        ax.annotate(N(r.method), (r.latency_ms_batch1, r["mean"]), xytext=off, textcoords="offset points",
                    fontsize=9, color=INK, ha="right" if off[0] < 0 else "left")
        prev = (r.latency_ms_batch1, r["mean"]) if off == (4, 2) else None
    ax.set_xscale("log")
    ax.set(xlabel="Latency per image on GPU, ms (log scale)", ylabel="AUROC on the PVAD test set")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9)
    save(fig, "Figure7_accuracy_vs_speed")


def fig5_families(m):
    a = test1_auroc(m)
    if a.empty:
        return
    a["family"] = a.method.map(C.FAMILY)
    order = a.groupby("family")["mean"].max().sort_values(ascending=False).index.tolist()
    a = a.sort_values(["family", "mean"])
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x, ticks, labels = 0, [], []
    for fam in order:
        d = a[a.family == fam].sort_values("mean", ascending=False)
        c, mk = FAMILY_STYLE.get(fam, ("#999", "o"))
        for _, r in d.iterrows():
            ax.errorbar(x, r["mean"], yerr=0 if pd.isna(r["std"]) else r["std"], fmt=mk, color=c, ms=5,
                        ecolor=c, elinewidth=1, capsize=2)
            ticks.append(x)
            labels.append(N(r.method))
            x += 1
        x += 0.8
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=9)
    ax.set_ylabel("AUROC on the PVAD test set")
    ax.grid(axis="x", visible=False)
    handles = [Line2D([], [], color=FAMILY_STYLE[f][0], marker=FAMILY_STYLE[f][1], ls="", ms=5, label=FN(f))
               for f in order if f in FAMILY_STYLE]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9)
    save(fig, "Figure3_auroc_by_family")


def fig6_distributions(m, s):
    a = test1_auroc(m)
    ad = a[~a.method.isin(C.CLASSIFIERS)].head(1).method.tolist()
    cl = a[a.method.isin(C.CLASSIFIERS)].head(1).method.tolist()
    meths = ad + cl
    if not meths:
        return
    fig, axes = plt.subplots(1, len(meths), figsize=(4.6 * len(meths), 3.8), squeeze=False)
    for ax, meth in zip(axes[0], meths):
        d = s[(s.method == meth) & s.setting.isin(MAIN)]
        d = d[d.run == median_run(m, meth)]
        val = d[d.eval_set == "val_normal"].score
        limit = np.percentile(val, C.REJECT_PERCENTILE)
        t = d[d.eval_set == "test1"]
        bins = np.linspace(t.score.min(), t.score.max(), 30)
        ax.hist(t[t.label == 0].score, bins=bins, color="#257de0", alpha=0.75, label="normal")
        ax.hist(t[t.label == 1].score, bins=bins, color="#f47230", alpha=0.75, label="defective")
        ax.axvline(limit, color=INK, ls="--", lw=1)
        ax.text(limit, ax.get_ylim()[1] * 0.95, " reject limit", fontsize=9, color=INK, va="top")
        ax.set(title=f"{N(meth)} ({FN(C.FAMILY.get(meth, ''))})", xlabel="Score", ylabel="PVAD test images")
        ax.legend(fontsize=9, loc="upper left", bbox_to_anchor=(0.0, -0.18), ncol=2, frameon=False)
    save(fig, "Figure4_score_distributions")


def fig7_heatmaps(m):
    a = test1_auroc(m)
    have = {Path(f).stem for f in glob.glob(str(C.OUT / "maps" / "*.npz"))} & C.PAPER_METHODS
    meths = [x for x in a.method if x in have][:4]
    if not meths:
        return
    first = np.load(C.OUT / "maps" / f"{meths[0]}.npz")
    files = [str(f) for f in first["files"]]
    cols = [f for f in files if f.startswith("test1/defective")][:6] + [f for f in files if f.startswith("test1/normal")][:2]
    cmap = LinearSegmentedColormap.from_list("defect", [(0.93, 0.27, 0.28, 0.0), (0.93, 0.27, 0.28, 0.85)])
    fig, axes = plt.subplots(len(meths) + 1, len(cols), figsize=(1.5 * len(cols), 1.6 * (len(meths) + 1)))
    imgs = [np.asarray(Image.open(C.DATA / f).convert("RGB").resize((128, 128))) for f in cols]
    for j, im in enumerate(imgs):
        axes[0, j].imshow(im)
        axes[0, j].set_title("defective" if "defective" in cols[j] else "normal", fontsize=9, color=INK2)
    axes[0, 0].set_ylabel("image", fontsize=9)
    for i, meth in enumerate(meths, start=1):
        z = np.load(C.OUT / "maps" / f"{meth}.npz")
        arr = z["maps"].astype(np.float32)
        if not np.isfinite(arr).all():                                   # older float16 files can hold inf
            fin = arr[np.isfinite(arr)]
            arr = np.nan_to_num(arr, nan=fin.min(), posinf=fin.max(), neginf=fin.min())
        mp = dict(zip([str(f) for f in z["files"]], arr))
        stack = np.stack([mp[f] for f in cols if f in mp])
        lo, hi = np.percentile(stack, 1), np.percentile(stack, 99.5)     # one scale per model, across images
        for j, f in enumerate(cols):
            axes[i, j].imshow(imgs[j])
            if f in mp:
                axes[i, j].imshow(np.clip((mp[f] - lo) / (hi - lo + 1e-8), 0, 1), cmap=cmap, vmin=0, vmax=1)
        axes[i, 0].set_ylabel(N(meth), fontsize=9)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    save(fig, "extra_heatmaps")


def main():
    if not (TABLES / "per_run_metrics.csv").exists():
        raise SystemExit("Run evaluate.py first.")
    m, s, speed = load()
    for fn, args in [(fig1_roc, (m, s)), (fig2_scarcity, (m,)), (fig3_fewshot, (m,)), (fig4_speed, (m, speed)),
                     (fig5_families, (m,)), (fig6_distributions, (m, s)), (fig7_heatmaps, (m,))]:
        try:
            fn(*args)
        except Exception as e:                               # noqa: BLE001
            print(f"[skip] {fn.__name__}: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
