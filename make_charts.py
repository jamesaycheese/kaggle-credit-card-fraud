"""
Turn the cached out-of-fold predictions in preds/ into results + charts for the
README and the website. Run it after fraud_advance.py (or fraud_blend.py) finishes.

    python make_charts.py                    # writes reports/
    python make_charts.py --lb-v3 0.94900    # override the stored v3 public leaderboard score

Output (reports/):
    results.json                 every number behind the charts
    cv_auc_by_model_*.png        CV AUC of each model and each blend
    roc_curves_*.png             ROC curve: baseline vs blend2 vs v3 blend
    cv_vs_leaderboard_*.png      CV AUC vs public leaderboard AUC per submission
Each chart comes as *_light.png and *_dark.png.

Nothing is retrained: every score is computed from preds/*.npy and preds/part_*.npz.
"""
import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedKFold

from fraud_advance import auc, hill_climb, part_path
from fraud_blend import DATA_DIR, N_FOLDS, PRED_DIR, SEED, TARGET, rank

OUT_DIR = "reports"

# display name, and what each model is trained on
MODELS = {
    "lgb":   "LightGBM · raw features",
    "cat":   "CatBoost · raw features",
    "xgb":   "XGBoost · raw features",
    "xgbT":  "XGBoost · + target encoding",
    "lgbT3": "LightGBM · v3 features",
    "catT3": "CatBoost · v3 features",
    "xgbT3": "XGBoost · v3 features",
}
# weights of the two earlier submissions (found by grid search on OOF AUC, see the notebook)
BLEND1 = {"lgb": 0.10, "xgb": 0.65, "cat": 0.25}
BLEND2 = {"xgb": 0.30, "cat": 0.10, "xgbT": 0.60}
# public leaderboard scores from the Kaggle submissions page
PUBLIC_LB = {"lgb": 0.94645, "blend1": 0.94710, "blend2": 0.94843, "blend3": 0.94908}

THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  s1="#257de0", s2="#f47230", s3="#00b894", muted="#84b9f3"),
    "dark":  dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
                  s1="#338ced", s2="#e76624", s3="#00a888", muted="#1b64be"),
}


# ----------------------------------------------------------------------------- data
def load_oofs(y, folds):
    """{name: oof predictions} for every model that has finished all folds."""
    oofs = {}
    for name in ("lgb", "xgb", "cat", "xgbT"):
        path = f"{PRED_DIR}/oof_{name}.npy"
        if os.path.exists(path):
            oofs[name] = np.load(path)
    for fam in ("xgbT3", "lgbT3", "catT3"):
        seeds = sorted({int(re.search(r"_s(\d+)_fold", p).group(1))
                        for p in glob.glob(f"{PRED_DIR}/part_{fam}_s*_fold*.npz")})
        done = [s for s in seeds
                if all(os.path.exists(part_path(f"{fam}_s{s}", k)) for k in range(len(folds)))]
        members = []
        for s in done:
            oof = np.zeros(len(y))
            for k, (_, va) in enumerate(folds):
                oof[va] = np.load(part_path(f"{fam}_s{s}", k))["va"]
            members.append(oof)
        if members:
            oofs[fam] = np.mean(members, axis=0)       # seed average, as in fraud_advance.py
            print(f"{fam}: {len(done)} seed(s) {done}")
    return oofs


def blend(oofs, weights):
    return sum(w * rank(oofs[k]) for k, w in weights.items() if w > 0)


def build_results(y, folds, oofs, lb_v3):
    yv = y.to_numpy()
    rows = []          # one row per bar of the main chart, in story order

    def add(key, label, kind, score, weights=None):
        fold_auc = [float(auc(yv[va], score[va])) for _, va in folds]
        rows.append(dict(key=key, label=label, kind=kind, cv_auc=float(auc(yv, score)),
                         fold_auc=fold_auc, weights=weights, public_lb=PUBLIC_LB.get(key)))

    scores = {}
    for key in ("lgb", "cat", "xgb"):
        if key in oofs:
            add(key, MODELS[key], "model", oofs[key]); scores[key] = oofs[key]
    if all(k in oofs for k in BLEND1):
        scores["blend1"] = blend(oofs, BLEND1)
        add("blend1", "Rank blend · 3 raw models", "blend", scores["blend1"], BLEND1)
    if "xgbT" in oofs:
        add("xgbT", MODELS["xgbT"], "model", oofs["xgbT"]); scores["xgbT"] = oofs["xgbT"]
    if all(k in oofs for k in BLEND2):
        scores["blend2"] = blend(oofs, BLEND2)
        add("blend2", "Rank blend 2 · 4 models", "blend", scores["blend2"], BLEND2)
    v3 = [k for k in ("lgbT3", "catT3", "xgbT3") if k in oofs]
    for key in v3:
        add(key, MODELS[key], "model", oofs[key]); scores[key] = oofs[key]
    if v3:
        _, weights = hill_climb(oofs, y)               # same search fraud_advance.py runs
        weights = {k: w for k, w in weights.items() if w > 0}
        scores["blend3"] = blend(oofs, weights)
        if lb_v3 is not None:
            PUBLIC_LB["blend3"] = lb_v3
        add("blend3", f"Hill-climb blend · {len(oofs)} models", "final", scores["blend3"], weights)
    else:
        rows[-1]["kind"] = "final"
    return rows, scores


# ----------------------------------------------------------------------------- chart helpers
def new_axes(t, figsize):
    fig, ax = plt.subplots(figsize=figsize, dpi=200)
    fig.patch.set_facecolor(t["surface"]); ax.set_facecolor(t["surface"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(t["axis"])
    ax.tick_params(colors=t["ink2"], length=0, labelsize=9)
    ax.set_axisbelow(True)
    return fig, ax


def titles(fig, t, title, subtitle):
    h = fig.get_figheight()                      # fixed distances in inches from the top
    fig.text(0.02, 1 - 0.14 / h, title, fontsize=13, fontweight="bold", color=t["ink"], va="top")
    fig.text(0.02, 1 - 0.46 / h, subtitle, fontsize=9.5, color=t["ink2"], va="top")


def save(fig, name, theme):
    path = f"{OUT_DIR}/{name}_{theme}.png"
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("wrote", path)


# ----------------------------------------------------------------------------- charts
def chart_cv_auc(rows, theme):
    """Dot plot (not bars: the differences are in the 3rd decimal, so the axis cannot
    start at zero, and a bar's length would then lie)."""
    t = THEMES[theme]
    fig, ax = new_axes(t, (8, 0.42 * len(rows) + 1.5))
    vals = [r["cv_auc"] for r in rows]
    lo, hi = min(vals), max(vals)
    pad = (hi - lo) * 0.08 or 0.001
    ypos = np.arange(len(rows))[::-1]
    for yy, r in zip(ypos, rows):
        strong = r["kind"] != "model"
        color = t["s2"] if r["kind"] == "final" else t["s1"] if strong else t["muted"]
        ax.plot([lo - pad, r["cv_auc"]], [yy, yy], color=t["grid"], lw=1, zorder=1)
        ax.scatter(r["cv_auc"], yy, s=90 if strong else 60, color=color, zorder=3,
                   edgecolor=t["surface"], linewidth=2)
        ax.text(hi + pad * 2.2, yy, f"{r['cv_auc']:.5f}", va="center", ha="left", fontsize=9.5,
                color=t["ink"], fontweight="bold" if strong else "normal")
    ax.set_yticks(ypos)
    ax.set_yticklabels([r["label"] for r in rows], fontsize=9.5)
    for label, r in zip(ax.get_yticklabels(), rows):
        label.set_color(t["ink"] if r["kind"] != "model" else t["ink2"])
        label.set_fontweight("bold" if r["kind"] != "model" else "normal")
    ax.set_xlim(lo - pad, hi + pad * 7)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.4f}")
    ax.set_xticks([x for x in ax.get_xticks() if lo - pad <= x <= hi + pad])
    ax.grid(axis="x", color=t["grid"], lw=0.6)
    ax.set_xlabel("5-fold cross-validated ROC AUC (axis does not start at zero)",
                  fontsize=9, color=t["ink2"])
    titles(fig, t, "Cross-validated AUC, from single models to the final blend",
           "Credit card fraud, Kaggle Playground S6E11 · 699,960 training rows · higher is better")
    fig.subplots_adjust(left=0.36, right=0.97, top=1 - 1.0 / fig.get_figheight(),
                        bottom=0.75 / fig.get_figheight())
    save(fig, "cv_auc_by_model", theme)


def chart_roc(y, scores, rows, theme):
    t = THEMES[theme]
    by_key = {r["key"]: r for r in rows}
    final = [r for r in rows if r["kind"] == "final"][-1]["key"]
    picks = [k for k in dict.fromkeys(["lgb", "blend2", final]) if k in scores]
    colors = dict(zip(picks, [t["s3"], t["s1"], t["s2"]][-len(picks):]))
    fig, ax = new_axes(t, (7, 5.6))
    grid = np.linspace(0, 1, 2001)
    for k in picks:
        fpr, tpr, _ = roc_curve(y, scores[k])
        short = by_key[k]["label"].split(" · ")[0]
        ax.plot(grid, np.interp(grid, fpr, tpr), color=colors[k], lw=2,
                label=f"{short}  (AUC {by_key[k]['cv_auc']:.4f})")
    ax.plot([0, 1], [0, 1], color=t["axis"], lw=1, ls=(0, (4, 3)))
    ax.text(0.80, 0.765, "random guess", color=t["ink2"], fontsize=8.5, rotation=38,
            ha="center", va="center")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.005)
    ax.set_xticks(np.arange(0, 1.01, 0.2)); ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(color=t["grid"], lw=0.6)
    ax.set_xlabel("Legitimate transactions wrongly flagged (false positive rate)",
                  fontsize=9, color=t["ink2"])
    ax.set_ylabel("Fraud caught (true positive rate)", fontsize=9, color=t["ink2"])
    leg = ax.legend(loc="lower right", frameon=False, fontsize=9.5)
    for text in leg.get_texts():
        text.set_color(t["ink"])
    titles(fig, t, "ROC curve on out-of-fold predictions",
           "The curves nearly overlap: the gains are real but small, in the 3rd decimal of AUC")
    fig.subplots_adjust(left=0.11, right=0.96, top=0.84, bottom=0.11)
    save(fig, "roc_curves", theme)


def chart_cv_vs_lb(rows, theme):
    sub = [r for r in rows if r["public_lb"] is not None]
    if len(sub) < 2:
        return
    t = THEMES[theme]
    fig, ax = new_axes(t, (8, 0.62 * len(sub) + 2.2))
    ypos = np.arange(len(sub))[::-1]
    allv = [v for r in sub for v in (r["cv_auc"], r["public_lb"])]
    lo, hi = min(allv), max(allv)
    pad = (hi - lo) * 0.1 or 0.001
    for yy, r in zip(ypos, sub):
        ax.plot([r["cv_auc"], r["public_lb"]], [yy, yy], color=t["axis"], lw=1.5, zorder=1)
        ax.scatter(r["cv_auc"], yy, s=90, color=t["s1"], zorder=3, edgecolor=t["surface"], lw=2,
                   label="Local CV AUC" if yy == ypos[0] else None)
        ax.scatter(r["public_lb"], yy, s=90, color=t["s2"], zorder=3, marker="D",
                   edgecolor=t["surface"], lw=2,
                   label="Public leaderboard AUC" if yy == ypos[0] else None)
        left, right = sorted([r["cv_auc"], r["public_lb"]])     # value labels go outside the pair
        ax.text(left - pad * 0.35, yy, f"{left:.5f}", ha="right", va="center",
                fontsize=9, color=t["ink2"])
        ax.text(right + pad * 0.35, yy, f"{right:.5f}", ha="left", va="center",
                fontsize=9, color=t["ink2"])
    ax.set_yticks(ypos)
    ax.set_yticklabels([r["label"] for r in sub], fontsize=9.5, color=t["ink"])
    ax.set_xlim(lo - pad * 3, hi + pad * 3)
    ax.set_ylim(-0.6, len(sub) - 0.4)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.4f}")
    ax.grid(axis="x", color=t["grid"], lw=0.6)
    ax.set_xlabel("ROC AUC (axis does not start at zero)", fontsize=9, color=t["ink2"])
    leg = ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False,
                    fontsize=9.5, handletextpad=0.3, columnspacing=1.5, borderaxespad=0.2)
    for text in leg.get_texts():
        text.set_color(t["ink"])
    titles(fig, t, "Local validation vs the public leaderboard",
           "Each submission's 5-fold CV score next to the score Kaggle reported")
    fig.subplots_adjust(left=0.30, right=0.97, top=1 - 1.25 / fig.get_figheight(),
                        bottom=0.8 / fig.get_figheight())
    save(fig, "cv_vs_leaderboard", theme)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lb-v3", type=float, default=None,
                    help="override the stored public leaderboard score of submission_v3.csv")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    y = pd.read_csv(f"{DATA_DIR}/train.csv", usecols=[TARGET])[TARGET].astype(int)
    folds = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
                 .split(np.zeros(len(y)), y))
    oofs = load_oofs(y, folds)
    if not oofs:
        raise SystemExit(f"No predictions found in {PRED_DIR}/ - run fraud_advance.py first.")

    rows, scores = build_results(y, folds, oofs, args.lb_v3)
    print(f"\n{'model':38s} {'CV AUC':>8s} {'public LB':>10s}")
    for r in rows:
        lb = f"{r['public_lb']:.5f}" if r["public_lb"] is not None else "-"
        print(f"{r['label']:38s} {r['cv_auc']:8.5f} {lb:>10s}")

    with open(f"{OUT_DIR}/results.json", "w") as f:
        json.dump({"competition": "playground-series-s6e11", "metric": "ROC AUC",
                   "n_train": int(len(y)), "fraud_rate": float(y.mean()),
                   "n_folds": N_FOLDS, "results": rows}, f, indent=2)
    print(f"\nwrote {OUT_DIR}/results.json")

    for theme in THEMES:
        chart_cv_auc(rows, theme)
        chart_roc(y, scores, rows, theme)
        chart_cv_vs_lb(rows, theme)


if __name__ == "__main__":
    main()
