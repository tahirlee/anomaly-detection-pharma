"""Settings for the PV-AD experiments. Edit the paths in section 1 before running."""
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Paths (edit these)
# ---------------------------------------------------------------------------
DATA = Path("dataset/pv_ad")            # PharmaVision anomaly-detection folders (padded to square)
PILLQC = Path("dataset/pillQC/test")    # pillQC: one subfolder per class (normal, chip, dirt, defective, ...)
OUT = Path("results")                   # scores, tables, figures and speed files go here
WORK = Path("work")                     # temporary files (few-shot copies, Anomalib run folders)
MODELS_DIR = Path("models")             # every trained model is kept here (evidence for reviewers)
LOGS_DIR = OUT / "training_logs"       # epoch-wise training curves, one CSV per run
KEEP_MODELS = True                      # save the trained weights of every run
DOWNLOADS = Path("datasets")            # ImageNette (EfficientAD) and DTD (DRAEM, GLASS) are downloaded here


def pv_paths(root):
    """Standard PV-AD folders below a data root."""
    root = Path(root)
    return {
        "train": root / "train" / "normal",
        "val": root / "validation" / "normal",
        "val_defective": root / "validation" / "defective",
        "test1_normal": root / "test1" / "normal",
        "test1_defective": root / "test1" / "defective",
        "all_defective": root / "test1_alldefects" / "defective",
        "labels": root / "test1_alldefects" / "labels.csv",
        "test2_normal": root / "test2" / "normal",
        "test2_defective": root / "test2" / "defective",
    }


P = pv_paths(DATA)
TRAIN_DIR, VAL_DIR, DEFECT_ALL_DIR, LABELS = P["train"], P["val"], P["all_defective"], P["labels"]


def class_folders(root):
    """Every subfolder of root: folders whose name starts with 'normal' or 'good' are label 0, all others 1."""
    root = Path(root)
    if not root.is_dir():
        return [(root / "normal", 0)]
    return [(d, 0 if d.name.lower().startswith(("normal", "good")) else 1)
            for d in sorted(root.iterdir()) if d.is_dir()]


def make_eval_sets(root):
    """Evaluation sets: name -> list of (folder, label). label 0 = normal, 1 = defective.
    The folder name (e.g. "chip", "dirt") is kept as the "group" column in the score files."""
    p = pv_paths(root)
    return {
        "val_normal": [(p["val"], 0)],
        "test1": [(p["test1_normal"], 0), (p["test1_defective"], 1)],
        "test1_alldefects": [(p["test1_normal"], 0), (p["all_defective"], 1)],
        "pillqc": class_folders(PILLQC),
        "test2": [(p["test2_normal"], 0), (p["test2_defective"], 1)],
    }


EVAL_SETS = make_eval_sets(DATA)

# Test 2 stays locked until every method and setting is final. Then set True and run once.
RUN_TEST2 = True   # scored only if dataset/pv_ad/test2/normal and /defective exist

# ---------------------------------------------------------------------------
# 2. Hardware
# ---------------------------------------------------------------------------
ACCELERATOR = "auto"   # "gpu", "cpu" or "auto"
NUM_WORKERS = 0 if os.name == "nt" else 4
# Windows starts new loader processes every epoch (~25 s each time), which made training ~10x slower.
# With 0, images are loaded in the main process: a few seconds per epoch for 190 images.
EVAL_BATCH = 32
# Large models: smaller batches to fit a 12 GB GPU.
EVAL_BATCH_MODEL = {"draem": 8, "dsr": 8, "dinomaly": 8, "inp_former": 8, "winclip": 8, "uflow": 8,
                    "csflow": 8, "glass": 8, "cflow": 8}

# ---------------------------------------------------------------------------
# 3. Anomaly detection models (Anomalib 2.8.0), grouped by family
# ---------------------------------------------------------------------------
FAMILY = {
    # memory bank / feature statistics
    "patchcore": "Memory bank", "padim": "Memory bank", "cfa": "Memory bank",
    "dfkde": "Memory bank", "dfm": "Memory bank",
    # normalizing flows
    "fastflow": "Normalizing flow", "cflow": "Normalizing flow", "csflow": "Normalizing flow",
    "uflow": "Normalizing flow",
    # teacher-student distillation
    "stfpm": "Distillation", "reverse_distillation": "Distillation", "efficient_ad": "Distillation",
    "uninet": "Distillation",
    # reconstruction
    "autoencoder": "Reconstruction", "ganomaly": "Reconstruction", "draem": "Reconstruction",
    "dsr": "Reconstruction",
    # synthetic anomalies + discriminator
    "supersimplenet": "Synthetic anomaly", "glass": "Synthetic anomaly",
    # foundation-model features (DINOv2 vision transformers)
    "dinomaly": "Foundation model", "inp_former": "Foundation model", "anomaly_dino": "Foundation model",
    # vision-language, zero-/few-shot
    "winclip": "Vision-language",
    # supervised classifiers (trained on normal + defective)
    "alexnet": "Supervised CNN", "vgg19": "Supervised CNN", "googlenet": "Supervised CNN",
    "resnet50": "Supervised CNN", "densenet169": "Supervised CNN", "xception": "Supervised CNN",
    "dla34": "Supervised CNN", "shufflenet_v2": "Supervised CNN", "mobilenet_v3_small": "Supervised CNN",
    "efficientnet_v2_s": "Supervised CNN", "vit_b_32": "Supervised transformer", "swin_b": "Supervised transformer",
}

# 22 Anomalib models + the convolutional autoencoder (run_autoencoder.py) = 23 anomaly detection methods
AD_MODELS = [
    "patchcore", "padim", "cfa", "dfkde", "dfm",
    "fastflow", "cflow", "csflow", "uflow",
    "stfpm", "reverse_distillation", "efficient_ad", "uninet",
    "ganomaly", "draem", "dsr",
    "supersimplenet", "glass",
    "dinomaly", "inp_former", "anomaly_dino",
    "winclip",
]
# Models that learn weights get several seeds; the others are deterministic (one run).
TRAINABLE = {"cfa", "fastflow", "cflow", "csflow", "uflow", "stfpm", "reverse_distillation", "efficient_ad",
             "uninet", "ganomaly", "draem", "dsr", "supersimplenet", "glass", "dinomaly", "inp_former"}
SEEDS_TRAINABLE = [0, 1, 2]

# Extra arguments for each model's constructor (Anomalib defaults are used for anything not listed).
MODEL_KWARGS = {
    "patchcore": {"backbone": "wide_resnet50_2", "coreset_sampling_ratio": 0.1},
    "padim": {"backbone": "resnet18"},
    "efficient_ad": {"model_size": "small", "imagenet_dir": str(DOWNLOADS / "imagenette")},
    "draem": {"dtd_dir": str(DOWNLOADS / "dtd")},
    "glass": {"anomaly_source_path": str(DOWNLOADS / "dtd")},
    "ganomaly": {"batch_size": 32},
    "winclip": {"class_name": "pill"},
}
# Training length for models that learn weights (passed to the Lightning trainer). The original papers
# train on ~200-400 normal images per product, similar in size to the 190 PVAD training images.
TRAIN_ARGS = {
    "cfa": {"max_epochs": 30},
    "fastflow": {"max_epochs": 200},
    "cflow": {"max_epochs": 50},
    "csflow": {"max_epochs": 100},
    "uflow": {"max_epochs": 100},
    "stfpm": {"max_epochs": 100},
    "reverse_distillation": {"max_epochs": 200},
    "efficient_ad": {"max_epochs": 70},      # batch size 1 -> about 13,000 steps with 190 images
    "uninet": {"max_epochs": 100},
    "ganomaly": {"max_epochs": 100},
    "draem": {"max_epochs": 200},
    "dsr": {"max_epochs": 100},
    "supersimplenet": {"max_epochs": 300},
    "glass": {"max_epochs": 200},
    "dinomaly": {"max_steps": 5000},         # Anomalib 2.8.0 drops Dinomaly's own 5,000-step default,
                                             # so without this Lightning trains 1,000 epochs (~24,000 steps)
    "inp_former": {"max_steps": 5000},
}
TRAIN_BATCH = {"efficient_ad": 1, "draem": 8, "dsr": 8, "dinomaly": 8, "inp_former": 8, "glass": 8,
               "csflow": 8, "uflow": 8, "ganomaly": 32}
DEFAULT_TRAIN_BATCH = 16

# Anomaly maps of these images are saved (first run of each method) for the heatmap figure.
FIGURE_IMAGES = {"test1/defective": 8, "test1/normal": 4}    # first N files (sorted) of each folder

# ---------------------------------------------------------------------------
# 4. Few-shot and training-set size (normal images only)
# ---------------------------------------------------------------------------
FEWSHOT_MODELS = ["patchcore", "padim", "dfm", "dfkde", "anomaly_dino", "winclip"]
FEWSHOT_K = [1, 2, 4, 8, 16, 32, 64, 128]
FEWSHOT_RUNS = 5
FEWSHOT_MIN_K = {"padim": 2, "dfm": 8, "dfkde": 32}   # these need enough images to fit their statistics
FEWSHOT_MAX_K = {"winclip": 16}                       # WinCLIP is a few-shot method; more references add little

# ---------------------------------------------------------------------------
# 5. Supervised classifiers (same 12 architectures and protocol as the PharmaVision paper)
# ---------------------------------------------------------------------------
CLASSIFIERS = ["alexnet", "vgg19", "googlenet", "resnet50", "densenet169", "xception", "dla34",
               "shufflenet_v2", "mobilenet_v3_small", "efficientnet_v2_s", "vit_b_32", "swin_b"]
CLS_SEEDS_FULL = [7, 8, 9]              # seed 7 = the seed used in the PharmaVision paper
CLS_SCARCITY_MODELS = ["efficientnet_v2_s", "xception", "swin_b"]   # top 3 in the PharmaVision paper
CLS_SCARCITY_N = [50, 20, 10, 5]        # numbers of defective training images
CLS_SCARCITY_RUNS = 5
CLS_SCARCITY_BALANCE = True             # oversample defects when they are scarce (gives classifiers their best chance)
CLS_IMAGE_SIZE = 224
CLS_EPOCHS = 100
CLS_PATIENCE = 15
CLS_LR = 1e-4
CLS_WEIGHT_DECAY = 1e-4
CLS_BATCH = 16
CLS_THRESHOLD = 0.40                    # decision threshold used in the PharmaVision paper
CLS_SELECT = "f2"                       # checkpoint selection: "f2" (paper) or "auroc"
CLS_OFFLINE_COPIES = 2                  # augmented copies per training image (paper: 190 -> 570 per class)

# ---------------------------------------------------------------------------
# 6. Convolutional autoencoder baseline
# ---------------------------------------------------------------------------
AE_SEEDS = [0]
AE_EPOCHS = 200
AE_LR = 1e-3
AE_BATCH = 16
AE_IMAGE_SIZE = 224
AE_TOP_PERCENT = 1.0     # image score = mean of the top 1% pixel errors

# ---------------------------------------------------------------------------
# 8. Ablations
# ---------------------------------------------------------------------------
# Two ablations, PatchCore only: input image size and backbone network.
ABL_SIZE_MODELS = ["patchcore"]
ABL_IMAGE_SIZES = [224, 256, 320, 384]
ABL_PATCHCORE_BACKBONES = ["resnet18", "resnet50", "wide_resnet50_2"]

# ---------------------------------------------------------------------------
# 9. Speed measurement (same protocol as the PharmaVision paper)
# ---------------------------------------------------------------------------
SPEED_IMAGE_SIZE = (224, 224)
SPEED_WARMUP = 50
SPEED_ITERS = 500
SPEED_BATCH = 32

# ---------------------------------------------------------------------------
# 10. Evaluation
# ---------------------------------------------------------------------------
REJECT_PERCENTILE = 95   # reject limit = 95th percentile of validation-normal scores
FRR_POINTS = [0.05, 0.10]
PREVALENCE = [0.01, 0.05]   # defect rates for the expected-precision estimate
BOOTSTRAP = 2000
BOOTSTRAP_TEST = 10000      # paired comparisons against the best classifier


# ---------------------------------------------------------------------------
# Methods and settings reported in the paper. evaluate.py and make_figures.py ignore every other score file
# (for example results of models that were dropped from the study).
PAPER_METHODS = set(AD_MODELS) | {"autoencoder"} | set(CLASSIFIERS)
ABL_SETTINGS = {f"size{s}" for s in ABL_IMAGE_SIZES} | {f"bb_{b}" for b in ABL_PATCHCORE_BACKBONES}


def in_paper(method, setting):
    import re
    if method not in PAPER_METHODS:
        return False
    if re.match(r"^(size\d+|bb_|coreset|rotbank|noaug|unpadded)", str(setting)):
        return method in ABL_SIZE_MODELS and setting in ABL_SETTINGS
    if re.fullmatch(r"k\d+", str(setting)):
        return method in FEWSHOT_MODELS
    return True
