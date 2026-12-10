"""Step 7: compute every metric from the saved score files, the same way for every method.

  python evaluate.py
Reads results/scores/*.csv (plus results/speed) and writes all tables to results/tables/
(CSV, Excel-friendly) and results/tables/summary.md (all tables in one file).

Definitions (defective = positive class):
  AUROC, AUPR        threshold-free ranking quality (AUROC 0.5 = guessing, 1.0 = perfect)
  reject limit       95th percentile of the method's scores on validation-normal images (normal images only)
  detected           share of defective images above the reject limit (recall / sensitivity)
  false_reject       share of normal test images above the reject limit
  PPV@1%             expected share of rejected tablets that are truly defective if 1% of tablets are defective
                     (from detected and false_reject at the reject limit)
  recall@FRR5/10     defects detected when exactly 5% / 10% of normal test images are rejected
                     (limit taken from the test normals; shows the trade-off, not a deployable limit)
  @0.40 metrics      classifiers only: accuracy, precision, recall, F1 at the 0.40 probability threshold
                     used in the PharmaVision paper (for comparison with the published results)
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

import config as C
from common import list_images

TABLES = C.OUT / "tables"
MAIN = ["full", "zeroshot"]


# ---------------------------------------------------------------------------------------------- helpers
def to_md(df):
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join("" if (not isinstance(v, str) and pd.isna(v))
                                       else (f"{v:.3f}" if isinstance(v, float) else str(v)) for v in row) + " |")
    return "\n".join(lines)


def auc(y, s):
    """AUROC by the rank (Mann-Whitney) formula; ties count one half."""
    r = rankdata(s)
    n1 = int((y == 1).sum())
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def boot_auc(y, s, n, seed=0):
    """Stratified bootstrap distribution of the AUROC (vectorised)."""
    rng = np.random.default_rng(seed)
    pos, neg = s[y == 1], s[y == 0]
    P = pos[rng.integers(0, len(pos), (n, len(pos)))]
    N = neg[rng.integers(0, len(neg), (n, len(neg)))]
    r = rankdata(np.concatenate([P, N], 1), axis=1)
    n1, n0 = len(pos), len(neg)
    return (r[:, :n1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def boot_auc_runs(y, S, n, seed=0):
    """Stratified bootstrap of the mean AUROC over several runs scored on the same images (rows of S).
    The same resampled images are used for every run; with one run this equals boot_auc."""
    rng = np.random.default_rng(seed)
    S = np.atleast_2d(np.asarray(S, float))
    ip, ineg = np.where(y == 1)[0], np.where(y == 0)[0]
    P = rng.integers(0, len(ip), (n, len(ip)))
    N = rng.integers(0, len(ineg), (n, len(ineg)))
    n1, n0 = len(ip), len(ineg)
    out = np.zeros(n)
    for s in S:
        r = rankdata(np.concatenate([s[ip][P], s[ineg][N]], 1), axis=1)
        out += (r[:, :n1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
    return out / len(S)


def paired_boot(y, s1, s2, n, seed=0):
    """Paired stratified bootstrap of AUROC(s1) - AUROC(s2) on the same images: CI and two-sided p-value.
    s2 may hold several runs (one per row); then the mean AUROC over those runs is used."""
    rng = np.random.default_rng(seed)
    ip, ineg = np.where(y == 1)[0], np.where(y == 0)[0]
    bp = ip[rng.integers(0, len(ip), (n, len(ip)))]
    bn = ineg[rng.integers(0, len(ineg), (n, len(ineg)))]
    idx = np.concatenate([bp, bn], 1)
    n1, n0 = len(ip), len(ineg)

    def aucs(s):
        r = rankdata(s[idx], axis=1)
        return (r[:, :n1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
    s2 = np.atleast_2d(np.asarray(s2, float))
    d = aucs(s1) - np.mean([aucs(s) for s in s2], axis=0)
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return auc(y, s1) - float(np.mean([auc(y, s) for s in s2])), np.percentile(d, 2.5), np.percentile(d, 97.5), p


def runs_matrix(df, method, es, settings=None):
    """Scores of every run of a method on one test set, aligned by image: (labels, runs x images)."""
    d = df[(df.method == method) & df.setting.isin(settings or MAIN) & (df.eval_set == es)]
    if d.empty:
        return None, None
    w = d.pivot_table(index=["group", "file", "label"], columns="run", values="score").dropna()
    return w.index.get_level_values("label").to_numpy(), w.to_numpy().T.astype(float)


def runs_ci(df, es):
    """95% CI of the mean AUROC over runs (stratified bootstrap over test images)."""
    rows = []
    for meth in df[(df.eval_set == es) & df.setting.isin(MAIN)].method.unique():
        y, S = runs_matrix(df, meth, es)
        if y is None or len(set(y)) < 2:
            continue
        lo, hi = np.percentile(boot_auc_runs(y, S, C.BOOTSTRAP), [2.5, 97.5])
        rows.append({"method": meth, "AUROC_CI_low": lo, "AUROC_CI_high": hi})
    return pd.DataFrame(rows, columns=["method", "AUROC_CI_low", "AUROC_CI_high"])


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for i, j in enumerate(order):
        running = max(running, min(1.0, (len(p) - i) * p[j]))
        adj[j] = running
    return adj


def ppv(r, f, prev):
    den = r * prev + f * (1 - prev)
    return r * prev / den if den > 0 else np.nan


def threshold_metrics(y, s, thr):
    pred = s > thr
    tp, fp = np.sum(pred & (y == 1)), np.sum(pred & (y == 0))
    fn, tn = np.sum(~pred & (y == 1)), np.sum(~pred & (y == 0))
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan
    return {"accuracy": (tp + tn) / len(y), "precision": prec, "recall": rec, "F1": f1}


def family(m):
    return C.FAMILY.get(m, "Other")


def kind(m):
    return "Supervised" if m in C.CLASSIFIERS else "Anomaly detection"


# ------------------------------------------------------------------------------------------ per-run metrics
def per_run(df, labels):
    main, groups, session = [], [], []
    ci_wanted = set()
    for (method, setting, run), g in df.groupby(["method", "setting", "run"]):
        val = g[g.eval_set == "val_normal"].score.to_numpy()
        if len(val) == 0:
            continue
        limit = np.percentile(val, C.REJECT_PERCENTILE)
        key = {"method": method, "family": family(method), "kind": kind(method), "setting": setting, "run": run}
        for es, h in g[g.eval_set != "val_normal"].groupby("eval_set"):
            if setting.startswith("unseen_") and es == "test1_alldefects" and labels is not None:
                t = setting[len("unseen_"):]
                keep = set(labels.loc[labels.get("defect_type", pd.Series(dtype=str)) == t, "file"])
                h = h[(h.label == 0) | h.file.isin(keep)]
            y, s = h.label.to_numpy(), h.score.to_numpy().astype(float)
            if len(set(y)) < 2:
                continue
            pos, neg = s[y == 1], s[y == 0]
            r, f = float((pos > limit).mean()), float((neg > limit).mean())
            row = {**key, "eval_set": es, "n_normal": len(neg), "n_defective": len(pos),
                   "AUROC": auc(y, s), "AUPR": average_precision_score(y, s), "detected": r, "false_reject": f}
            for prev in C.PREVALENCE:
                row[f"PPV@{prev:.0%}"] = ppv(r, f, prev)
            for frr in C.FRR_POINTS:
                row[f"recall@FRR{int(frr * 100)}"] = float((pos > np.quantile(neg, 1 - frr)).mean())
            row.update({f"{k}@limit": v for k, v in threshold_metrics(y, s, limit).items()})
            if method in C.CLASSIFIERS:
                row.update({f"{k}@0.40": v for k, v in threshold_metrics(y, s, C.CLS_THRESHOLD - 1e-12).items()})
            if setting in MAIN and es in ("test1", "pillqc", "test2"):
                lo, hi = np.percentile(boot_auc(y, s, C.BOOTSTRAP), [2.5, 97.5])
                row.update({"AUROC_CI_low": lo, "AUROC_CI_high": hi})
            main.append(row)
            # detection per defective group when there is more than one (e.g. pillQC chip / dirt)
            pos_groups = h[h.label == 1].groupby("group")
            for grp, d in (pos_groups if pos_groups.ngroups > 1 else []):
                groups.append({**key, "eval_set": es, "subset": f"group={grp}", "n": len(d),
                               "detected": float((d.score.to_numpy() > limit).mean())})
            if es == "test1_alldefects" and labels is not None:
                d = h[h.label == 1].merge(labels, on="file", how="left")
                for col in [c for c in ("session", "defect_type", "origin") if c in d.columns]:
                    for v, dd in d.groupby(col):
                        groups.append({**key, "eval_set": es, "subset": f"{col}={v}", "n": len(dd),
                                       "detected": float((dd.score.to_numpy() > limit).mean())})
        t_norm = g[(g.eval_set == "test1") & (g.label == 0)].score.to_numpy()
        if len(t_norm):
            y = np.r_[np.zeros(len(val)), np.ones(len(t_norm))]
            session.append({**key, "AUROC_session1_vs_session2_normals": auc(y, np.r_[val, t_norm])})
    return pd.DataFrame(main), pd.DataFrame(groups), pd.DataFrame(session)


def mean_sd(df, keys, cols, digits=3):
    agg = df.groupby(keys)[cols].agg(["mean", "std", "count"])
    out = pd.DataFrame(index=agg.index)
    for c in cols:
        m, sd, n = agg[(c, "mean")], agg[(c, "std")], agg[(c, "count")]
        out[c] = [("" if pd.isna(a) else f"{a:.{digits}f}") if (k <= 1 or pd.isna(b)) else f"{a:.{digits}f} ± {b:.{digits}f}"
                  for a, b, k in zip(m, sd, n)]
        out[f"_{c}_mean"] = m.values
    out["runs"] = agg[(cols[0], "count")].values
    return out.reset_index()


def clean(t):
    return t[[c for c in t.columns if not c.startswith("_")]]


# ------------------------------------------------------------------------------------------------- main
def main():
    files = sorted(glob.glob(str(C.OUT / "scores" / "*.csv")))
    if not files:
        raise SystemExit("No score files found in results/scores/. Run the model scripts first.")
    df = pd.concat([pd.read_csv(f, encoding="utf-8") for f in files], ignore_index=True)
    df["file"] = df["file"].astype(str)
    df = df[[C.in_paper(a, b) for a, b in zip(df.method, df.setting)]].reset_index(drop=True)  # paper set only
    labels = pd.read_csv(C.LABELS, encoding="utf-8", dtype=str) if Path(C.LABELS).exists() else None
    print(f"{len(files)} score files, {df.method.nunique()} methods. Computing metrics ...", flush=True)
    m, g, sess = per_run(df, labels)
    TABLES.mkdir(parents=True, exist_ok=True)
    m.to_csv(TABLES / "per_run_metrics.csv", index=False, encoding="utf-8-sig")
    g.to_csv(TABLES / "per_run_groups.csv", index=False, encoding="utf-8-sig")
    speed = (pd.concat([pd.read_csv(f, encoding="utf-8") for f in sorted(glob.glob(str(C.OUT / "speed" / "*.csv")))])
             if glob.glob(str(C.OUT / "speed" / "*.csv")) else pd.DataFrame(columns=["method"]))
    speed = speed[speed.method.isin(C.PAPER_METHODS)]
    md = ["# PV-AD results\n", "Values are mean ± SD over runs (seeds or sampled subsets); "
          "95% CI = stratified bootstrap over test images (of the mean AUROC when a method has several runs).\n"]

    def save(name, table, title, note=""):
        t = clean(table)
        t.to_csv(TABLES / f"{name}.csv", index=False, encoding="utf-8-sig")
        md.append(f"## {title}\n\n{note}\n\n" + to_md(t) + "\n")

    core = ["AUROC", "AUPR", "detected", "false_reject", "PPV@1%", "recall@FRR5", "recall@FRR10"]

    # Table 1: main comparison on Test 1
    t1 = m[(m.eval_set == "test1") & m.setting.isin(MAIN)]
    best_cls = None
    if len(t1):
        tab = mean_sd(t1, ["method", "family", "kind", "setting"], core)
        tab = tab.merge(runs_ci(df, "test1"), on="method", how="left")
        tab["AUROC 95% CI"] = [f"{a:.3f}–{b:.3f}" if pd.notna(a) else "" for a, b in
                               zip(tab.AUROC_CI_low, tab.AUROC_CI_high)]
        tab = tab.drop(columns=["AUROC_CI_low", "AUROC_CI_high"])
        if len(speed):
            tab = tab.merge(speed[["method", "latency_ms_batch1", "params_M"]], on="method", how="left")
        tab = tab.sort_values("_AUROC_mean", ascending=False)
        save("table1_main_test1", tab, "Table 1. All methods on Test 1 (100 normal / 100 defective)",
             "Anomaly detection models are trained on 190 normal images only; supervised classifiers on 190 normal "
             "+ 190 defective images. Reject limit for 'detected' and 'false_reject' = 95th percentile of "
             "validation-normal scores.")
        fam = tab.groupby(["family", "kind"]).agg(models=("method", "count"), best_AUROC=("_AUROC_mean", "max"),
                                                  mean_AUROC=("_AUROC_mean", "mean")).reset_index()
        fam["best_model"] = [tab[tab.family == f].sort_values("_AUROC_mean").method.iloc[-1] for f in fam.family]
        save("table1b_families", fam.sort_values("best_AUROC", ascending=False),
             "Table 1b. Summary by method family (Test 1 AUROC)")
        cls = tab[tab.kind == "Supervised"]
        if len(cls):
            best_cls = cls.sort_values("_AUROC_mean").method.iloc[-1]

    # Table 2: classifiers at the paper's 0.40 threshold (reproduction of the PharmaVision paper)
    c40 = m[m.method.isin(C.CLASSIFIERS) & (m.setting == "full") & m.eval_set.isin(["test1", "pillqc"])]
    if len(c40):
        cols = ["accuracy@0.40", "precision@0.40", "recall@0.40", "F1@0.40", "AUROC"]
        tab = mean_sd(c40, ["method", "eval_set"], cols)
        save("table2_classifiers_paper_protocol", tab.sort_values(["eval_set", "_F1@0.40_mean"], ascending=[True, False]),
             "Table 2. Supervised classifiers at the 0.40 threshold of the PharmaVision paper",
             "Compare with Tables 7 and 8 of the PharmaVision paper (single seed there and here).")

    # Table 3: statistical comparison of every anomaly detection model with the best classifier
    if best_cls is not None:
        ref = df[(df.method == best_cls) & (df.setting == "full") & (df.eval_set == "test1")]
        ref = ref.pivot_table(index=["group", "file"], columns="run", values="score").dropna()
        ref.columns = [f"ref{c}" for c in ref.columns]          # every run of the best classifier
        rows = []
        for meth in t1[t1.kind == "Anomaly detection"].method.unique():
            d = df[(df.method == meth) & df.setting.isin(MAIN) & (df.eval_set == "test1")]
            d = d[d.run == d.run.min()].set_index(["group", "file"])
            j = d.join(ref, how="inner")
            if j.label.nunique() < 2:
                continue
            diff, lo, hi, p = paired_boot(j.label.to_numpy(), j.score.to_numpy().astype(float),
                                          j[list(ref.columns)].to_numpy().T.astype(float), C.BOOTSTRAP_TEST)
            rows.append({"method": meth, "family": family(meth), "vs": best_cls, "AUROC_difference": diff,
                         "CI_low": lo, "CI_high": hi, "p": p})
        if rows:
            st = pd.DataFrame(rows)
            st["p_Holm"] = holm(st.p)
            st["significant (Holm, 0.05)"] = np.where(st.p_Holm < 0.05, "yes", "no")
            save("table3_tests_vs_best_classifier", st.sort_values("AUROC_difference", ascending=False),
                 f"Table 3. Paired bootstrap comparison with the best classifier ({best_cls}) on Test 1",
                 f"Difference = AUROC(model) − mean AUROC of the {ref.shape[1]} run(s) of {best_cls}, "
                 f"{C.BOOTSTRAP_TEST} stratified paired resamples; p-values Holm-adjusted.")

    # Table 4: defect scarcity
    sc = m[(m.eval_set == "test1") & m.method.isin(C.CLS_SCARCITY_MODELS) &
           (m.setting.str.match(r"^n\d+$") | (m.setting == "full"))].copy()
    if len(sc):
        n_full = int((labels.original_split.str.lower() == "train").sum()) if labels is not None else 190
        sc["training_defects"] = sc.setting.map(lambda s: n_full if s == "full" else int(s[1:]))
        tab = mean_sd(sc, ["method", "training_defects"], ["AUROC", "detected", "false_reject"])
        piv = tab.pivot(index="method", columns="training_defects", values="AUROC")
        piv = piv[sorted(piv.columns, reverse=True)].reset_index()
        piv.columns = ["method"] + [f"{c} defects" for c in piv.columns[1:]]
        if len(t1):
            top = clean(mean_sd(t1[t1.kind == "Anomaly detection"], ["method"], ["AUROC"])).sort_values(
                "AUROC", ascending=False).head(5)
            note = "For reference, best anomaly detection models (0 defects): " + "; ".join(
                f"{a} {b}" for a, b in zip(top.method, top.AUROC))
        else:
            note = ""
        save("table4_scarcity", piv, "Table 4. Classifier AUROC on Test 1 as defective training images become scarce",
             note + f". Each scarcity level: mean ± SD over {C.CLS_SCARCITY_RUNS} random subsets; "
             "the first column is the full training set (mean ± SD over seeds).")

    # Table 5: few-shot / training-set size curve (WinCLIP zero-shot = 0 images)
    fs = m[(m.eval_set == "test1") & (m.setting.str.match(r"^k\d+$") | (m.setting == "zeroshot") |
                                      ((m.setting == "full") & m.method.isin(C.FEWSHOT_MODELS)))].copy()
    if len(fs):
        n_train = len(list_images(C.TRAIN_DIR)) if Path(C.TRAIN_DIR).is_dir() else 190
        fs["k"] = fs.setting.map(lambda s: n_train if s == "full" else 0 if s == "zeroshot" else int(s[1:]))
        tab = mean_sd(fs, ["method", "k"], ["AUROC"])
        piv = tab.pivot(index="method", columns="k", values="AUROC").reset_index()
        piv.columns = ["method"] + [f"k={c}" for c in piv.columns[1:]]
        save("table5_fewshot", piv, "Table 5. AUROC on Test 1 with k normal training images",
             f"Mean ± SD over {C.FEWSHOT_RUNS} random subsets for each k; k={n_train} is the full training set; "
             "k=0 is WinCLIP zero-shot (text prompts only).")

    # Table 6: other test sets (pillQC, all PV defects, Test 2)
    for es, name, title in [("pillqc", "table6a_pillqc", "Table 6a. pillQC, external (no pillQC training)"),
                            ("test1_alldefects", "table6b_all_defects", "Table 6b. All 320 PVAD defects "
                             "(100 normal / 320 defective; anomaly detection only)"),
                            ("test2", "table6c_test2", "Table 6c. Test 2 (new images)")]:
        d = m[(m.eval_set == es) & m.setting.isin(MAIN)]
        if len(d):
            external = es == "pillqc"
            cols = core + (["F1@0.40", "recall@0.40"] if external and d.method.isin(C.CLASSIFIERS).any() else [])
            cols = [c for c in cols if c in d.columns]
            tab = mean_sd(d, ["method", "family", "kind"], cols)
            save(name, tab.sort_values("_AUROC_mean", ascending=False), title,
                 "Detection uses the reject limit set on PVAD validation normals (no adaptation)."
                 if external else "")

    # Table 7: detection by group (session, defect type, origin, pillQC chip/dirt)
    gd = g[g.setting.isin(MAIN)] if len(g) else g
    if len(gd):
        tab = mean_sd(gd, ["method", "eval_set", "subset"], ["detected"])
        save("table7_groups", tab.pivot_table(index=["eval_set", "subset"], columns="method", values="detected",
                                              aggfunc="first").reset_index(),
             "Table 7. Share of defective images detected at the reject limit, by group")
    sd = sess[sess.setting.isin(MAIN)] if len(sess) else sess
    if len(sd):
        save("table7b_session_check", mean_sd(sd, ["method"], ["AUROC_session1_vs_session2_normals"]),
             "Table 7b. Session check", "0.5 = the model scores normal tablets from both sessions alike.")

    # Table 8: unseen defect type (classifier trained without one type vs anomaly detection)
    un = m[m.setting.str.startswith("unseen_") & (m.eval_set == "test1_alldefects")]
    if len(un):
        tab = un.groupby(["method", "setting"])[["n_defective", "AUROC", "detected"]].mean().reset_index()
        tab["n_defective"] = tab.n_defective.astype(int)
        tab["defect_type"] = tab.setting.str[len("unseen_"):]
        tab = tab.rename(columns={"method": "classifier", "AUROC": "classifier_AUROC",
                                  "detected": "classifier_detected"}).drop(columns="setting")
        ad_t1 = t1[t1.kind == "Anomaly detection"] if len(t1) else t1
        if len(ad_t1) and labels is not None and "defect_type" in labels.columns:
            # one FIXED anomaly detection model (the best on Test 1), not the best per type, to avoid cherry-picking
            top = ad_t1.groupby("method").AUROC.mean().idxmax()
            d = df[(df.method == top) & df.setting.isin(MAIN)]
            d = d[d.run == d.run.min()]
            limit = np.percentile(d[d.eval_set == "val_normal"].score, C.REJECT_PERCENTILE)
            h = d[d.eval_set == "test1_alldefects"].merge(labels[["file", "defect_type"]], on="file", how="left")
            rows = []
            for t in tab.defect_type.unique():
                hh = h[(h.label == 0) | (h.defect_type == t)]
                y, sc_ = hh.label.to_numpy(), hh.score.to_numpy().astype(float)
                if len(set(y)) == 2:
                    rows.append({"defect_type": t, f"{top}_AUROC": auc(y, sc_),
                                 f"{top}_detected": float((sc_[y == 1] > limit).mean())})
            if rows:
                tab = tab.merge(pd.DataFrame(rows), on="defect_type", how="left")
        tab = tab[["defect_type"] + [c for c in tab.columns if c != "defect_type"]]
        save("table8_unseen_types", tab.sort_values(["defect_type", "classifier"]), "Table 8. Unseen defect types",
             "Classifier trained without one defect type (all its training and validation images removed), "
             "tested on all PharmaVision defects of that type plus the 100 Test 1 normals. The anomaly detection "
             "model (the best one on Test 1, fixed for all types) never sees any defect.")

    # Table 10: ablations
    abl = m[(m.eval_set.isin(["test1", "pillqc"])) &
            m.setting.str.match(r"^(size\d+|bb_)")]
    if len(abl):
        base = m[(m.eval_set.isin(["test1", "pillqc"])) & (m.setting == "full") & m.method.isin(abl.method.unique())]
        both = pd.concat([abl, base])
        tab = both.pivot_table(index=["method", "setting"], columns="eval_set", values="AUROC").reset_index()
        tab.columns = [c if c in ("method", "setting") else f"AUROC {c}" for c in tab.columns]
        save("table10_ablations", tab.sort_values(["method", "setting"]), "Table 10. Ablations (AUROC)",
             "PatchCore. full = default settings (256 x 256 pixels, WideResNet-50 backbone). "
             "size<N> = input size N x N pixels; bb_<name> = backbone network.")

    # Table 11: speed
    if len(speed):
        sp = speed.copy()
        sp["family"] = sp.method.map(family)
        if len(t1):
            sp = sp.merge(clean(mean_sd(t1, ["method"], ["AUROC"])).rename(columns={"AUROC": "Test1_AUROC"}),
                          on="method", how="left")
        save("table11_speed", sp.sort_values("latency_ms_batch1"), "Table 11. Speed on the same GPU",
             "Median latency over 500 single-image passes after 50 warm-up passes (IQR in brackets); "
             "includes each model's own resizing and normalisation.")

    (TABLES / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Tables written to {TABLES}/ (open summary.md with Notepad for all tables)")


if __name__ == "__main__":
    main()
