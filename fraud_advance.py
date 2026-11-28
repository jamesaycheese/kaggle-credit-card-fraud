"""
Kaggle Playground S6E11 - Predicting Credit Card Fraud
"v3" pipeline: builds on fraud_blend.py (the blend2 submission) and adds

  1. engineered features (ratios, interactions, red-flag count, amount patterns)
  2. count encoding of every raw column (value frequency over train + test)
  3. wider in-fold target encoding: 24 single columns + all 66 pairs of 12 features
  4. three models on that feature set - XGBoost, LightGBM, CatBoost - each
     averaged over several seeds
  5. a hill-climbing rank blend over the new models AND the four blend2 models

The four blend2 models (lgb, xgb, cat, xgbT) are re-used from preds/ if they are
cached there, otherwise they are trained first by the fraud_blend.py code.

Usage:
    python fraud_advance.py                  # GPU, seeds 42 2026 7
    python fraud_advance.py --seeds 42       # one seed (about 3x faster)
    python fraud_advance.py --cpu            # no NVIDIA GPU
    python fraud_advance.py --no-base        # blend only the new models
    python fraud_advance.py --retrain        # ignore cached v3 fold predictions

Training is resumable: every (model, seed, fold) is saved to preds/ as soon as
it finishes, so a re-run continues where it stopped. Fold models are pickled
to models/ like in fraud_blend.py.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import TargetEncoder

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

from fraud_blend import (MODEL_DIR, N_FOLDS, PRED_DIR, SEED, TARGET, KeyBuilder, base_features,
                         column_types, load_data, make_cat, make_lgb, make_xgb, make_xgb_te,
                         model_path, original_lookup_features, original_stats, rank, run_cv,
                         save_pickle, te_columns, to_cat_input, TOP_PAIR_FEATURES)

# ----------------------------------------------------------------------------- config
OUT_FILE = "submission_v3.csv"
DEFAULT_SEEDS = [42, 2026, 7]

# every pair of these 12 features gets target-encoded (66 pairs)
PAIR_FEATURES_V3 = TOP_PAIR_FEATURES + [
    "merchant_category", "auth_method", "prior_disputes", "is_ai_generated_scam_attempt",
]


# ----------------------------------------------------------------------------- progress
_T0 = time.time()


def log(msg):
    """Progress line with minutes since start, so quiet steps do not look like a hang."""
    print(f"[{(time.time() - _T0) / 60:5.1f} min] {msg}", flush=True)


# ----------------------------------------------------------------------------- features
def engineered_features(X, bool_cols):
    """Row-wise features. X is the output of base_features (bools already 0/1).
    Nothing here uses the target, so there is no leakage risk."""
    f = pd.DataFrame(index=X.index)
    has = lambda *cols: all(c in X.columns for c in cols)

    if has("amount_usd"):
        cents = (X["amount_usd"] * 100).round().astype("int64") % 100
        f["log_amount"] = np.log1p(X["amount_usd"])
        f["amount_cents"] = cents
        f["amount_is_round"] = (cents == 0).astype(int)
    if has("amount_usd", "account_balance_usd"):
        f["amt_to_balance"] = X["amount_usd"] / (X["account_balance_usd"] + 1)
        f["balance_after"] = X["account_balance_usd"] - X["amount_usd"]
    if has("amount_usd", "merchant_risk_score"):
        f["logamt_x_risk"] = np.log1p(X["amount_usd"]) * X["merchant_risk_score"]
    if has("merchant_risk_score", "velocity_score"):
        f["risk_x_velocity"] = X["merchant_risk_score"] * X["velocity_score"]
        f["risk_plus_velocity"] = X["merchant_risk_score"] + X["velocity_score"]
        f["risk_minus_velocity"] = X["merchant_risk_score"] - X["velocity_score"]
    if has("velocity_score", "txn_count_last_24h"):
        f["velocity_per_txn"] = X["velocity_score"] / (X["txn_count_last_24h"] + 1)
    if has("txn_count_last_24h", "hours_since_last_txn"):
        f["txn_per_hour_gap"] = X["txn_count_last_24h"] / (X["hours_since_last_txn"] + 0.01)
    if has("distance_from_home_km"):
        f["log_distance"] = np.log1p(X["distance_from_home_km"])
    if has("card_age_months", "customer_age"):
        f["card_age_to_age"] = X["card_age_months"] / (X["customer_age"] * 12)
    if has("time_of_day_hour"):
        f["is_night"] = (X["time_of_day_hour"] < 6).astype(int)
    if has("time_of_day_hour", "day_of_week"):
        f["hour_of_week"] = X["day_of_week"] * 24 + X["time_of_day_hour"]

    flags = X[bool_cols].sum(axis=1) if bool_cols else 0
    if has("cvv_retry_count"):
        flags = flags + (X["cvv_retry_count"] > 0).astype(int)
    if has("prior_disputes"):
        flags = flags + (X["prior_disputes"] > 0).astype(int)
    if has("auth_method"):
        no_auth = (X["auth_method"].astype(str) == "No Authentication").astype(int)
        f["no_auth"] = no_auth
        flags = flags + no_auth
    f["red_flags"] = flags
    if has("merchant_risk_score"):
        f["flags_x_risk"] = f["red_flags"] * X["merchant_risk_score"]

    return f.astype("float32").reset_index(drop=True)


def count_features(K_tr, K_te, raw_cols):
    """How often each exact value of a column occurs in train + test together."""
    out_tr, out_te = {}, {}
    for c in raw_cols:
        counts = np.bincount(np.concatenate([K_tr[c].to_numpy(), K_te[c].to_numpy()]))
        out_tr[f"n_{c}"] = counts[K_tr[c].to_numpy()]
        out_te[f"n_{c}"] = counts[K_te[c].to_numpy()]
    return pd.DataFrame(out_tr).astype("int32"), pd.DataFrame(out_te).astype("int32")


# ----------------------------------------------------------------------------- models
# Each fit function: (X_tr, y_tr, X_va, y_va, X_te, seed) -> (pred_valid, pred_test, model)
def fit_xgb(device):
    def fit(X_tr, y_tr, X_va, y_va, X_te, seed):
        m = xgb.XGBClassifier(
            n_estimators=10000, learning_rate=0.02, max_depth=6, min_child_weight=5,
            subsample=0.8, colsample_bytree=0.4, reg_lambda=2.0,
            tree_method="hist", device=device, enable_categorical=True, max_cat_to_onehot=1,
            eval_metric="auc", early_stopping_rounds=300, random_state=seed)
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        return m.predict_proba(X_va)[:, 1], m.predict_proba(X_te)[:, 1], m
    return fit


def fit_lgb():
    def fit(X_tr, y_tr, X_va, y_va, X_te, seed):
        m = lgb.LGBMClassifier(
            objective="binary", learning_rate=0.02, num_leaves=31, min_child_samples=100,
            feature_fraction=0.4, bagging_fraction=0.8, bagging_freq=1, reg_lambda=2.0,
            n_estimators=10000, n_jobs=-1, random_state=seed, verbose=-1)
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric="auc",
              callbacks=[lgb.early_stopping(300, verbose=False)])
        return m.predict_proba(X_va)[:, 1], m.predict_proba(X_te)[:, 1], m
    return fit


def fit_cat(cat_cols, use_gpu):
    gpu = dict(task_type="GPU", devices="0") if use_gpu else {}

    def fit(X_tr, y_tr, X_va, y_va, X_te, seed):
        C_tr, C_va, C_te = (to_cat_input(d, cat_cols) for d in (X_tr, X_va, X_te))
        m = CatBoostClassifier(iterations=8000, learning_rate=0.04, depth=6, l2_leaf_reg=5,
                               eval_metric="AUC", od_type="Iter", od_wait=300,
                               cat_features=cat_cols, verbose=0, random_seed=seed, **gpu)
        m.fit(C_tr, y_tr, eval_set=(C_va, y_va), use_best_model=True)
        return m.predict_proba(C_va)[:, 1], m.predict_proba(C_te)[:, 1], m
    return fit


# ----------------------------------------------------------------------------- fold loop
def part_path(name, fold):
    return f"{PRED_DIR}/part_{name}_fold{fold}.npz"


def train_v3(specs, XF, XF_test, K_tr, K_te, y, folds, retrain):
    """specs: {name: (fit_function, seed)}. Outer loop = folds, so the (slow) in-fold
    target encoding is computed once per fold and shared by every model and seed.
    Returns {name: (oof, test_pred)}."""
    cols = te_columns(K_tr)
    for fold, (tr, va) in enumerate(folds):
        todo = [n for n in specs if retrain or not os.path.exists(part_path(n, fold))]
        if not todo:
            print(f"fold {fold}: all v3 models cached")
            continue

        log(f"fold {fold}: target encoding {K_tr.shape[1]} columns, then {len(todo)} model fits")
        # encoder is fit on the training part only, with internal cross-fitting,
        # so validation labels never reach the features
        te = TargetEncoder(target_type="binary",
                           cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
        frame = lambda a: pd.DataFrame(a.astype("float32"), columns=cols)
        T_tr = frame(te.fit_transform(K_tr.iloc[tr], y.iloc[tr]))
        T_va, T_te = frame(te.transform(K_tr.iloc[va])), frame(te.transform(K_te))
        X_tr = pd.concat([XF.iloc[tr].reset_index(drop=True), T_tr], axis=1)
        X_va = pd.concat([XF.iloc[va].reset_index(drop=True), T_va], axis=1)
        X_te = pd.concat([XF_test, T_te], axis=1)
        y_tr, y_va = y.iloc[tr], y.iloc[va]
        save_pickle(te, f"{MODEL_DIR}/te_v3_fold{fold}.pkl")
        del T_tr, T_va, T_te

        for name in todo:
            fit, seed = specs[name]
            p_va, p_te, model = fit(X_tr, y_tr, X_va, y_va, X_te, seed)
            save_pickle({"model": model}, model_path(name, fold))
            np.savez(part_path(name, fold), va=p_va, te=p_te)
            log(f"[{name}] fold {fold}: AUC {auc(y_va.to_numpy(), p_va):.5f}")

    out = {}
    for name in specs:
        oof, pred = np.zeros(len(y)), np.zeros(len(XF_test))
        for fold, (_, va) in enumerate(folds):
            part = np.load(part_path(name, fold))
            oof[va] = part["va"]
            pred += part["te"] / len(folds)
        out[name] = (oof, pred)
    return out


# ----------------------------------------------------------------------------- blend
def auc(y, score):
    """ROC AUC from ranks (same value as sklearn's roc_auc_score, faster to call repeatedly)."""
    y = np.asarray(y).astype(bool)
    n_pos, n_neg = y.sum(), (~y).sum()
    return (rankdata(score)[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def hill_climb(oofs, y, step=0.02, max_iter=300, tol=1e-7):
    """Greedy blend on rank-transformed OOF predictions: start from the best single
    model, then keep moving `step` of the weight to whichever model raises OOF AUC
    the most. Weights stay non-negative and sum to 1. Works for any number of models
    (the grid search in fraud_blend.py gets too slow beyond four)."""
    y = np.asarray(y)
    ranked = {k: rank(v) for k, v in oofs.items()}
    start = max(ranked, key=lambda k: auc(y, ranked[k]))
    weights = {k: 0.0 for k in ranked}
    weights[start] = 1.0
    blend, best = ranked[start].copy(), auc(y, ranked[start])
    for _ in range(max_iter):
        trials = {k: auc(y, (1 - step) * blend + step * ranked[k]) for k in ranked}
        k = max(trials, key=trials.get)
        if trials[k] <= best + tol:
            break
        best = trials[k]
        blend = (1 - step) * blend + step * ranked[k]
        weights = {j: w * (1 - step) for j, w in weights.items()}
        weights[k] += step
    return best, {k: round(w, 4) for k, w in weights.items()}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--cpu", action="store_true", help="do not use the GPU")
    ap.add_argument("--no-base", action="store_true", help="leave the four blend2 models out")
    ap.add_argument("--retrain", action="store_true", help="ignore cached v3 fold predictions")
    ap.add_argument("--models", nargs="+", default=["xgb", "lgb", "cat"],
                    choices=["xgb", "lgb", "cat"], help="which v3 model families to train")
    args = ap.parse_args()
    use_gpu = not args.cpu
    device = "cuda" if use_gpu else "cpu"
    os.makedirs(PRED_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    train, test, sub, orig = load_data()
    raw_cols, cat_cols, bool_cols = column_types(train)
    y = train[TARGET].astype(int).reset_index(drop=True)
    both = pd.concat([train, test], ignore_index=True)

    # ---- features
    log("building features (1-3 minutes, no output while it works)")
    X = base_features(train, raw_cols, cat_cols, bool_cols)
    categories = {c: X[c].cat.categories for c in cat_cols}
    X_test = base_features(test, raw_cols, cat_cols, bool_cols, categories)
    stats = original_stats(orig, raw_cols)
    log("original-data lookup features")
    look_tr = original_lookup_features(train, stats, raw_cols)
    look_te = original_lookup_features(test, stats, raw_cols)

    log("target-encoding keys and count features")
    keys = KeyBuilder(raw_cols, PAIR_FEATURES_V3).fit(both)
    K_tr, K_te = keys.transform(train), keys.transform(test)
    cnt_tr, cnt_te = count_features(K_tr, K_te, raw_cols)

    XF = pd.concat([X, look_tr, engineered_features(X, bool_cols), cnt_tr], axis=1)
    XF_test = pd.concat([X_test, look_te, engineered_features(X_test, bool_cols), cnt_te], axis=1)
    log(f"v3 features: {XF.shape[1]} + {K_tr.shape[1]} target-encoded = "
        f"{XF.shape[1] + K_tr.shape[1]} columns")

    # same folds as fraud_blend.py -> OOF predictions line up with the cached ones
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(skf.split(np.zeros(len(y)), y))

    oofs, tests = {}, {}

    # ---- the four blend2 models (cached in preds/ if fraud_blend.py already ran here)
    if not args.no_base:
        log("blend2 models (from preds/ cache if present)")
        keys_v2 = KeyBuilder(raw_cols, TOP_PAIR_FEATURES).fit(both)
        XF2, XF2_test = pd.concat([X, look_tr], axis=1), pd.concat([X_test, look_te], axis=1)
        base = {
            "lgb": make_lgb(X, X_test, y),
            "xgb": make_xgb(X, X_test, y, device),
            "cat": make_cat(X, X_test, y, cat_cols, use_gpu),
            "xgbT": make_xgb_te(XF2, XF2_test, y, keys_v2.transform(train),
                                keys_v2.transform(test), device),
        }
        for name, fit_predict in base.items():
            oofs[name], tests[name] = run_cv(name, fit_predict, y, len(test), folds, False)

    # ---- v3 models: one entry per (family, seed)
    families = {"xgb": ("xgbT3", fit_xgb(device)), "lgb": ("lgbT3", fit_lgb()),
                "cat": ("catT3", fit_cat(cat_cols, use_gpu))}
    specs = {f"{families[m][0]}_s{s}": (families[m][1], s) for m in args.models for s in args.seeds}
    log(f"training {len(specs)} v3 models x {N_FOLDS} folds")
    results = train_v3(specs, XF, XF_test, K_tr, K_te, y, folds, args.retrain)

    for m in args.models:                      # average the seeds of each family
        fam = families[m][0]
        members = [results[f"{fam}_s{s}"] for s in args.seeds]
        for s, (oof, _) in zip(args.seeds, members):
            print(f"[{fam}] seed {s}: CV AUC {auc(y, oof):.5f}")
        oofs[fam] = np.mean([o for o, _ in members], axis=0)
        tests[fam] = np.mean([t for _, t in members], axis=0)

    # ---- blend
    print("\nCV AUC per model")
    cv = {k: float(auc(y, v)) for k, v in oofs.items()}
    for k, v in sorted(cv.items(), key=lambda kv: -kv[1]):
        print(f"  {k:8s} {v:.5f}")
    best, weights = hill_climb(oofs, y)
    print(f"\nBlend CV AUC {best:.5f}")
    print("weights:", {k: w for k, w in weights.items() if w > 0})

    save_pickle({
        "raw_cols": raw_cols, "cat_cols": cat_cols, "bool_cols": bool_cols,
        "categories": categories, "orig_stats": stats, "key_builder": keys,
        "seeds": args.seeds, "weights": weights, "n_folds": N_FOLDS,
        "cv_auc": cv | {"blend": float(best)},
    }, f"{MODEL_DIR}/artifacts_v3.pkl")

    sub[TARGET] = sum(w * rank(tests[k]) for k, w in weights.items() if w > 0)
    sub.to_csv(OUT_FILE, index=False)
    print(f"Saved {OUT_FILE}")


if __name__ == "__main__":
    main()
