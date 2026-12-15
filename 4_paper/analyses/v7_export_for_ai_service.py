"""Huấn luyện & xuất gói V7 Hybrid5 chuẩn tương thích tuyệt đối với AI Service
(`scikit-learn==1.9.1`, `xgboost==3.4.0`, giữ đủ `feature_names_in_` dạng DataFrame).

Xuất đồng bộ ra:
- HealthSense-AI-AFib-Prediction-Service/app/models/v7_stacking.pkl + v7_stacking.json
- HealthSense-MachineLearning-Lab/2_model/models/healthsense_af_v7_hybrid5_stacking.pkl + .json
(KHÔNG sửa hay ghi đè bất kỳ file V6C đóng băng nào.)
"""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from scipy.special import logit
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, SplineTransformer, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT.parent
ART = ROOT / "3_evaluation/results"
OUT = ROOT / "4_paper/results"
ML_MODELS = ROOT / "2_model/models"
AI_MODELS = WORKSPACE / "HealthSense-AI-AFib-Prediction-Service/app/models"
AI_MODELS.mkdir(parents=True, exist_ok=True)

V6_FEATURES = [
    "HR_mean", "Mean_NN", "SDNN", "RMSSD", "NN50", "pNN50", "CV",
    "HF", "Total_Power", "HF_norm", "SD1", "SD2", "SampEn", "PPG_AC",
]
V7_DERIVED = [
    "RMSSD_over_MeanNN",
    "SD1_over_SD2",
    "RMSSD_over_SDNN",
    "log_HF",
    "log_Total_Power",
    "SampEn_x_CV",
    "SampEn_x_RMSSD_norm",
]
F21 = V6_FEATURES + V7_DERIVED
SEED = 42


def add_v7_features(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    mean_nn = np.maximum(x["Mean_NN"].astype(float), 1.0)
    sdnn = np.maximum(x["SDNN"].astype(float), 1e-6)
    sd2 = np.maximum(x["SD2"].astype(float), 1e-6)
    rmssd = np.maximum(x["RMSSD"].astype(float), 0.0)
    hf = np.maximum(x["HF"].astype(float), 0.0)
    tp = np.maximum(x["Total_Power"].astype(float), 0.0)
    sampen = x["SampEn"].astype(float)
    cv = x["CV"].astype(float)

    rmssd_norm = rmssd / mean_nn
    x["RMSSD_over_MeanNN"] = rmssd_norm
    x["SD1_over_SD2"] = np.clip(x["SD1"].astype(float) / sd2, 0.0, 5.0)
    x["RMSSD_over_SDNN"] = np.clip(rmssd / sdnn, 0.0, 5.0)
    x["log_HF"] = np.log1p(hf)
    x["log_Total_Power"] = np.log1p(tp)
    x["SampEn_x_CV"] = sampen * cv
    x["SampEn_x_RMSSD_norm"] = sampen * rmssd_norm
    return x


def common_valid_mask(df: pd.DataFrame) -> pd.Series:
    mask = df[V6_FEATURES].replace([np.inf, -np.inf], np.nan).notna().all(axis=1)
    if "feature_ok" in df.columns:
        mask &= df["feature_ok"].astype(str).str.lower().isin(["1", "true", "yes"])
    return mask


def compute_soft_domain_weights(tr: pd.DataFrame) -> np.ndarray:
    dom = tr["domain"].astype(str)
    subj = tr["group_id"].astype(str)
    y = tr["y"].to_numpy()
    dom_counts = dom.map(dom.value_counts()).to_numpy(dtype=float)
    subj_counts = subj.map(subj.value_counts()).to_numpy(dtype=float)
    cls_counts = pd.Series(y).map(pd.Series(y).value_counts()).to_numpy(dtype=float)
    w = (1.0 / np.sqrt(dom_counts)) * (1.0 / np.power(subj_counts, 0.25)) * (1.0 / np.sqrt(cls_counts))
    return w / np.mean(w)


def build_v7_base_models() -> dict:
    return {
        "ExtraTrees_reg": ExtraTreesClassifier(
            n_estimators=450, min_samples_leaf=4, max_features="sqrt",
            class_weight="balanced", n_jobs=-1, random_state=SEED,
        ),
        "XGBoost_reg": XGBClassifier(
            n_estimators=550, max_depth=5, min_child_weight=20, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=5.0,
            eval_metric="logloss", tree_method="hist", n_jobs=-1, random_state=SEED,
        ),
        "HistGB_reg": HistGradientBoostingClassifier(
            max_iter=400, max_depth=6, min_samples_leaf=40, learning_rate=0.04,
            l2_regularization=2.0, random_state=SEED,
        ),
        "Smooth_MLP": Pipeline([
            ("qt", QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=SEED)),
            ("mlp", MLPClassifier(
                hidden_layer_sizes=(64, 32), alpha=2e-2, batch_size=512,
                learning_rate_init=1e-3, max_iter=70, early_stopping=True,
                n_iter_no_change=8, random_state=SEED,
            )),
        ]),
        "Smooth_SplineLR": Pipeline([
            ("qt", QuantileTransformer(n_quantiles=1000, output_distribution="uniform", random_state=SEED)),
            ("spline", SplineTransformer(n_knots=5, degree=3, include_bias=False)),
            ("lr", LogisticRegression(C=0.5, max_iter=1000)),
        ]),
    }


def fit_df_with_weights(model, X_df: pd.DataFrame, y: np.ndarray, sw: np.ndarray):
    if isinstance(model, Pipeline):
        last_name, last_est = model.steps[-1]
        if isinstance(last_est, MLPClassifier):
            rng = np.random.default_rng(SEED)
            probs = sw / sw.sum()
            idx = rng.choice(len(y), size=len(y), replace=True, p=probs)
            model.fit(X_df.iloc[idx], y[idx])
        else:
            model.fit(X_df, y, **{f"{last_name}__sample_weight": sw})
    else:
        model.fit(X_df, y, sample_weight=sw)


def main() -> None:
    t0 = time.time()
    print(f"Runtime: python={platform.python_version()} sklearn={sklearn.__version__} xgboost={xgboost.__version__}", flush=True)

    tr = pd.read_csv(ROOT / "1_prepare_data/data/features/v7/healthsense_af_v6c_pacaware_train.csv", low_memory=False)
    tr = tr.loc[common_valid_mask(tr)].reset_index(drop=True)
    tr["group_id"] = tr["domain"].astype(str) + ":" + tr["subject_id"].astype(str)
    tr["y"] = pd.to_numeric(tr["label_v7"], errors="raise").astype(int)
    tr = add_v7_features(tr)

    X_df = tr[F21].astype(float)
    y_tr = tr["y"].to_numpy(dtype=int)
    groups = tr["group_id"].to_numpy()
    sw = compute_soft_domain_weights(tr)

    builders = build_v7_base_models()
    names = list(builders.keys())
    oof = np.zeros((len(tr), len(names)), dtype=float)
    gkf = GroupKFold(n_splits=5)

    for fi, (ti, vi) in enumerate(gkf.split(X_df, y_tr, groups), 1):
        X_f_tr, X_f_va = X_df.iloc[ti], X_df.iloc[vi]
        for j, name in enumerate(names):
            m = clone(builders[name])
            fit_df_with_weights(m, X_f_tr, y_tr[ti], sw[ti])
            oof[vi, j] = m.predict_proba(X_f_va)[:, 1]
        print(f"  OOF fold {fi}/5 done ({time.time()-t0:.1f}s)", flush=True)

    oof_df = pd.DataFrame(logit(np.clip(oof, 1e-4, 1.0 - 1e-4)), columns=names)
    meta = Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(C=1.0, max_iter=1000))])
    meta.fit(oof_df, y_tr)
    oof_p = meta.predict_proba(oof_df)[:, 1]
    oof_auc = float(roc_auc_score(y_tr, oof_p))
    oof_ap = float(average_precision_score(y_tr, oof_p))
    print(f"  OOF AUROC={oof_auc:.4f} PR_AUC={oof_ap:.4f}", flush=True)

    final_base = {}
    for name in names:
        m = clone(builders[name])
        fit_df_with_weights(m, X_df, y_tr, sw)
        final_base[name] = m
        print(f"  Final {name} done ({time.time()-t0:.1f}s)", flush=True)

    v7_rule = json.loads((OUT / "V7_LOCKED_TEMPORAL_RULE.json").read_text(encoding="utf-8"))
    bundle = {
        "version": "v7.0-hybrid5",
        "features": list(F21),
        "base_features_v6": list(V6_FEATURES),
        "derived_features_v7": list(V7_DERIVED),
        "base_models": final_base,
        "meta": meta,
        "meta_transform": "logit",
        "weight_scheme": "soft_domain_subj",
        "temporal_rule": v7_rule,
        "oof_auroc": oof_auc,
        "oof_pr_auc": oof_ap,
        "meta_coefficients": {n: float(c) for n, c in zip(names, meta.named_steps["lr"].coef_[0])},
    }

    ml_pkl = ML_MODELS / "healthsense_af_v7_hybrid5_stacking.pkl"
    joblib.dump(bundle, ml_pkl, compress=3)
    sha = hashlib.sha256(ml_pkl.read_bytes()).hexdigest()
    size_mb = round(ml_pkl.stat().st_size / 1e6, 2)

    ai_pkl = AI_MODELS / "v7_stacking.pkl"
    shutil.copy2(ml_pkl, ai_pkl)

    card = {
        "model_file": "v7_stacking.pkl",
        "ml_lab_file": ml_pkl.name,
        "version": "7.0-hybrid5",
        "freeze_version": "V7_HYBRID5_STACKING",
        "sha256": sha,
        "size_mb": size_mb,
        "features": list(F21),
        "base_features_v6": list(V6_FEATURES),
        "derived_features_v7": list(V7_DERIVED),
        "base_models": names,
        "meta_transform": "logit",
        "weight_scheme": "soft_domain_subj",
        "meta_coefficients": bundle["meta_coefficients"],
        "oof_auroc": oof_auc,
        "oof_pr_auc": oof_ap,
        "temporal_rule": v7_rule,
        "runtime": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
    }
    (AI_MODELS / "v7_stacking.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    (ML_MODELS / "healthsense_af_v7_hybrid5_stacking.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")

    # Quick parity check on the 3 TEST cohorts
    for split_k, vs_name, ft_rel, key in [
        ("deepbeat_TEST", "deepbeat_test_verified_streams.csv", "1_prepare_data/data/features/v6/deepbeat_test_independent_v6_14f.csv", ["global_index"]),
        ("pulsewatch_TEST", "pulsewatch_test_verified_streams.csv", "1_prepare_data/data/splits/pulsewatch_test.csv", ["segment"]),
        ("liu_TEST", "liu_test_verified_streams.csv", "1_prepare_data/data/splits/liu_test.csv", ["subject_id", "idx_0", "idx_1", "idx_2"]),
    ]:
        df = pd.read_csv(ART / vs_name, low_memory=False).merge(
            pd.read_csv(ROOT / ft_rel, low_memory=False)[key + V6_FEATURES], on=key, how="left"
        )
        df = add_v7_features(df)
        X_t = df[F21].astype(float)
        bp = pd.DataFrame({n: final_base[n].predict_proba(X_t)[:, 1] for n in names})
        pm = meta.predict_proba(pd.DataFrame(logit(np.clip(bp.to_numpy(), 1e-4, 1.0 - 1e-4)), columns=names))[:, 1]
        y = df["label"].to_numpy(dtype=int)
        print(
            f"  Verify {split_k:16s}: AUROC={roc_auc_score(y, pm):.4f} PR_AUC={average_precision_score(y, pm):.4f} Brier={brier_score_loss(y, pm):.4f}",
            flush=True,
        )

    print(f"Exported AI-Service compatible V7 -> {ai_pkl} ({size_mb} MB, sha256={sha[:16]}...) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
