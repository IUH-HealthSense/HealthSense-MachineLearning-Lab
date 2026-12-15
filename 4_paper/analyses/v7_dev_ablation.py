"""Nghiên cứu cải tiến HealthSense V7 — Thí nghiệm Ablation CHỈ TRÊN TẬP DEV.

Nguyên tắc khoa học nghiêm ngặt:
- KHÔNG CHẠM vào bất kỳ tập TEST nào trong toàn bộ bước chọn đặc trưng, trọng số,
  kiến trúc base learners và meta-learner.
- KHÔNG GHI ĐÈ mô hình V6C đã đóng băng (`2_model/models/healthsense_af_v6c_stacking.pkl`).
- Toàn bộ OOF dùng `GroupKFold(5)` theo khóa `domain:subject_id` (0% subject leakage).
- Đánh giá trên đồng thời 3 tập DEV độc lập theo bệnh nhân:
    1) DeepBeat DEV (4.026 cửa sổ, 13 người)
    2) PulseWatch DEV (17.679 cửa sổ, 16 người — có nhóm PAC_PVC)
    3) Liu DEV (997 cửa sổ, 7 người — có SR/SVT/PAC/PVC)

Chạy từ gốc repo:
  PYTHONPATH=. python 4_paper/analyses/v7_dev_ablation.py
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, SplineTransformer, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "3_evaluation/results"
OUT = ROOT / "4_paper/results"
OUT.mkdir(parents=True, exist_ok=True)

V6_FEATURES = [
    "HR_mean", "Mean_NN", "SDNN", "RMSSD", "NN50", "pNN50", "CV",
    "HF", "Total_Power", "HF_norm", "SD1", "SD2", "SampEn", "PPG_AC",
]

V7_DERIVED_FEATURES = [
    "RMSSD_over_MeanNN",
    "SD1_over_SD2",
    "RMSSD_over_SDNN",
    "log_HF",
    "log_Total_Power",
    "SampEn_x_CV",
    "SampEn_x_RMSSD_norm",
]

F21_FEATURES = V6_FEATURES + V7_DERIVED_FEATURES
F20_NO_NN50 = [f for f in F21_FEATURES if f != "NN50"]

SEED = 42


def add_v7_features(df: pd.DataFrame) -> pd.DataFrame:
    """Tạo 7 đặc trưng tỷ lệ sinh lý & bất biến thang đo từ đúng 14 cột V6 (0 thay đổi phần cứng)."""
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


def load_train_and_dev() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    tr = pd.read_csv(ROOT / "1_prepare_data/data/features/v7/healthsense_af_v6c_pacaware_train.csv", low_memory=False)
    tr = tr.loc[common_valid_mask(tr)].reset_index(drop=True)
    tr["group_id"] = tr["domain"].astype(str) + ":" + tr["subject_id"].astype(str)
    tr["y"] = pd.to_numeric(tr["label_v7"], errors="raise").astype(int)
    tr = add_v7_features(tr)

    # Load DEV verified streams merged 1-to-1 with feature tables (exact evaluation universe)
    dev = {}

    db_vs = pd.read_csv(ART / "deepbeat_dev_verified_streams.csv", low_memory=False)
    db_ft = pd.read_csv(ROOT / "1_prepare_data/data/features/v6/deepbeat_validate_v6_14f.csv", low_memory=False)
    db = db_vs.merge(db_ft[["global_index", *V6_FEATURES]], on="global_index", how="left", validate="one_to_one")
    assert db[V6_FEATURES].isna().sum().sum() == 0
    dev["deepbeat"] = add_v7_features(db)

    pw_vs = pd.read_csv(ART / "pulsewatch_dev_verified_streams.csv", low_memory=False)
    pw_ft = pd.read_csv(ROOT / "1_prepare_data/data/splits/pulsewatch_dev.csv", low_memory=False)
    pw = pw_vs.merge(pw_ft[["segment", *V6_FEATURES]], on="segment", how="left", validate="one_to_one")
    assert pw[V6_FEATURES].isna().sum().sum() == 0
    dev["pulsewatch"] = add_v7_features(pw)

    liu_vs = pd.read_csv(ART / "liu_dev_verified_streams.csv", low_memory=False)
    liu_ft = pd.read_csv(ROOT / "1_prepare_data/data/splits/liu_dev.csv", low_memory=False)
    liu = liu_vs.merge(
        liu_ft[["subject_id", "idx_0", "idx_1", "idx_2", *V6_FEATURES]],
        on=["subject_id", "idx_0", "idx_1", "idx_2"], how="left", validate="one_to_one",
    )
    assert liu[V6_FEATURES].isna().sum().sum() == 0
    dev["liu"] = add_v7_features(liu)

    return tr, dev


def compute_sample_weights(tr: pd.DataFrame, scheme: str) -> np.ndarray | None:
    if scheme == "none":
        return None
    dom = tr["domain"].astype(str)
    subj = tr["group_id"].astype(str)
    y = tr["y"].to_numpy()
    cls = tr["class_name"].astype(str) if "class_name" in tr.columns else pd.Series("", index=tr.index)

    dom_counts = dom.map(dom.value_counts()).to_numpy(dtype=float)
    subj_counts = subj.map(subj.value_counts()).to_numpy(dtype=float)
    cls_counts = pd.Series(y).map(pd.Series(y).value_counts()).to_numpy(dtype=float)

    if scheme == "soft_domain_subj":
        w = (1.0 / np.sqrt(dom_counts)) * (1.0 / np.power(subj_counts, 0.25)) * (1.0 / np.sqrt(cls_counts))
    elif scheme == "soft_domain_subj_pac2x":
        w = (1.0 / np.sqrt(dom_counts)) * (1.0 / np.power(subj_counts, 0.25)) * (1.0 / np.sqrt(cls_counts))
        hard_neg = cls.isin(["PAC_PVC", "OTHER"]).to_numpy() & (y == 0)
        w = np.where(hard_neg, w * 2.0, w)
    elif scheme == "equal_domain_class_pac15x":
        dom_y = dom + ":" + pd.Series(y).astype(str)
        dy_counts = dom_y.map(dom_y.value_counts()).to_numpy(dtype=float)
        w = (1.0 / dy_counts) * (1.0 / np.power(subj_counts, 0.20))
        hard_neg = cls.isin(["PAC_PVC", "OTHER"]).to_numpy() & (y == 0)
        w = np.where(hard_neg, w * 1.5, w)
    else:
        raise ValueError(f"Unknown weight scheme: {scheme}")

    return w / np.mean(w)


def fit_predict_stack(
    tr: pd.DataFrame,
    dev: dict[str, pd.DataFrame],
    feature_cols: list[str],
    base_builders: dict,
    weight_scheme: str,
    meta_mode: str = "logit_lr",
) -> dict[str, dict[str, np.ndarray]]:
    X_tr = tr[feature_cols].to_numpy(dtype=float)
    y_tr = tr["y"].to_numpy(dtype=int)
    groups = tr["group_id"].to_numpy()
    sw = compute_sample_weights(tr, weight_scheme)

    names = list(base_builders.keys())
    oof = np.zeros((len(tr), len(names)), dtype=float)
    gkf = GroupKFold(n_splits=5)

    for fold_idx, (ti, vi) in enumerate(gkf.split(X_tr, y_tr, groups)):
        X_f_tr, y_f_tr = X_tr[ti], y_tr[ti]
        X_f_va = X_tr[vi]
        sw_f = sw[ti] if sw is not None else None
        for j, name in enumerate(names):
            m = clone(base_builders[name])
            fit_model(m, X_f_tr, y_f_tr, sw_f)
            oof[vi, j] = m.predict_proba(X_f_va)[:, 1]

    # Meta-learner
    oof_in = transform_meta_input(oof, meta_mode)
    meta = Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(C=1.0, max_iter=1000))])
    if sw is not None and meta_mode.endswith("_weighted"):
        meta.fit(oof_in, y_tr, lr__sample_weight=sw)
    else:
        meta.fit(oof_in, y_tr)

    # Fit final base models on full train
    final_models = {}
    for name in names:
        m = clone(base_builders[name])
        fit_model(m, X_tr, y_tr, sw)
        final_models[name] = m

    preds = {}
    for k, df_d in dev.items():
        X_d = df_d[feature_cols].to_numpy(dtype=float)
        base_p = np.column_stack([final_models[n].predict_proba(X_d)[:, 1] for n in names])
        p_meta = meta.predict_proba(transform_meta_input(base_p, meta_mode))[:, 1]
        preds[k] = {
            "meta": p_meta,
            "std": base_p.std(axis=1),
            "mean": base_p.mean(axis=1),
        }
    return preds


def fit_model(model, X, y, sample_weight):
    if sample_weight is None:
        model.fit(X, y)
        return
    if isinstance(model, Pipeline):
        last_name, last_est = model.steps[-1]
        if isinstance(last_est, MLPClassifier):
            # MLPClassifier in sklearn does not accept sample_weight; use deterministic stratified resampling
            rng = np.random.default_rng(SEED)
            probs = sample_weight / sample_weight.sum()
            idx = rng.choice(len(y), size=len(y), replace=True, p=probs)
            model.fit(X[idx], y[idx])
        else:
            model.fit(X, y, **{f"{last_name}__sample_weight": sample_weight})
    else:
        model.fit(X, y, sample_weight=sample_weight)


def transform_meta_input(P: np.ndarray, meta_mode: str) -> np.ndarray:
    if meta_mode.startswith("logit"):
        return logit(np.clip(P, 1e-4, 1.0 - 1e-4))
    return P


def eval_dev_suite(exp_name: str, dev: dict[str, pd.DataFrame], preds: dict[str, dict[str, np.ndarray]]) -> list[dict]:
    rows = []
    for k in ("deepbeat", "pulsewatch", "liu"):
        df = dev[k]
        y = df["label"].to_numpy(dtype=int)
        p = preds[k]["meta"]
        row = {
            "experiment": exp_name,
            "dataset": k,
            "AUROC": float(roc_auc_score(y, p)),
            "PR_AUC": float(average_precision_score(y, p)),
            "Brier": float(brier_score_loss(y, p)),
            "Sens_05": float((p[y == 1] >= 0.50).mean()),
            "Spec_05": float((p[y == 0] < 0.50).mean()),
            "Sens_08": float((p[y == 1] >= 0.80).mean()),
            "Spec_08": float((p[y == 0] < 0.80).mean()),
        }
        # Extra non-AF arrhythmia FPR on DEV
        if k == "pulsewatch" and "class_name" in df.columns:
            pac = df["class_name"].astype(str) == "PAC_PVC"
            row["PAC_PVC_FPR_05"] = float((p[pac] >= 0.50).mean()) if pac.any() else float("nan")
            row["PAC_PVC_FPR_08"] = float((p[pac] >= 0.80).mean()) if pac.any() else float("nan")
        elif k == "liu" and "rhythm" in df.columns:
            pac = df["rhythm"].astype(str).isin(["PAC", "PVC"])
            svt = df["rhythm"].astype(str) == "SVT"
            row["PAC_PVC_FPR_05"] = float((p[pac] >= 0.50).mean()) if pac.any() else float("nan")
            row["PAC_PVC_FPR_08"] = float((p[pac] >= 0.80).mean()) if pac.any() else float("nan")
            row["SVT_FPR_05"] = float((p[svt] >= 0.50).mean()) if svt.any() else float("nan")
        else:
            row["PAC_PVC_FPR_05"] = float("nan")
            row["PAC_PVC_FPR_08"] = float("nan")
        rows.append(row)
    return rows


def main() -> None:
    t0 = time.time()
    tr, dev = load_train_and_dev()
    print(f"Loaded TRAIN={len(tr)}, DEV={{k: len(v) for k, v in dev.items()}}".replace("{k: len(v) for k, v in dev.items()}", str({k: len(v) for k, v in dev.items()})), flush=True)

    # Print DEV rhythm breakdown first
    for k, rcol in [("pulsewatch", "class_name"), ("liu", "rhythm")]:
        print(f"DEV {k} {rcol}: {dev[k][rcol].value_counts().to_dict()}", flush=True)

    all_rows = []

    # E0: Frozen V6C baseline (exact locked predictions from verified streams)
    e0_preds = {
        k: {
            "meta": dev[k]["meta_probability"].to_numpy(dtype=float),
            "std": dev[k]["ensemble_std"].to_numpy(dtype=float),
            "mean": dev[k]["ensemble_mean"].to_numpy(dtype=float),
        }
        for k in dev
    }
    all_rows.extend(eval_dev_suite("E0_V6C_frozen", dev, e0_preds))
    print("Done E0_V6C_frozen", flush=True)

    # Model families
    v6_base = {
        "ExtraTrees": ExtraTreesClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=SEED),
        "RandomForest": RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=SEED),
        "XGBoost": XGBClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, eval_metric="logloss", tree_method="hist", n_jobs=-1, random_state=SEED,
        ),
    }

    hybrid_base = {
        "ExtraTrees_reg": ExtraTreesClassifier(
            n_estimators=350, min_samples_leaf=4, max_features="sqrt",
            class_weight="balanced", n_jobs=-1, random_state=SEED,
        ),
        "XGBoost_reg": XGBClassifier(
            n_estimators=500, max_depth=5, min_child_weight=20, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=5.0,
            eval_metric="logloss", tree_method="hist", n_jobs=-1, random_state=SEED,
        ),
        "HistGB_reg": HistGradientBoostingClassifier(
            max_iter=350, max_depth=6, min_samples_leaf=40, learning_rate=0.04,
            l2_regularization=2.0, random_state=SEED,
        ),
        "Smooth_MLP": Pipeline([
            ("qt", QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=SEED)),
            ("mlp", MLPClassifier(
                hidden_layer_sizes=(64, 32), alpha=2e-2, batch_size=512,
                learning_rate_init=1e-3, max_iter=60, early_stopping=True,
                n_iter_no_change=8, random_state=SEED,
            )),
        ]),
        "Smooth_SplineLR": Pipeline([
            ("qt", QuantileTransformer(n_quantiles=1000, output_distribution="uniform", random_state=SEED)),
            ("spline", SplineTransformer(n_knots=5, degree=3, include_bias=False)),
            ("lr", LogisticRegression(C=0.5, max_iter=1000)),
        ]),
    }

    experiments = [
        ("E1_V6_soft_dom_wt_F14", V6_FEATURES, v6_base, "soft_domain_subj", "raw_lr"),
        ("E2_V6_dom_pac2x_F14", V6_FEATURES, v6_base, "soft_domain_subj_pac2x", "raw_lr"),
        ("E3_V6_dom_pac2x_F21", F21_FEATURES, v6_base, "soft_domain_subj_pac2x", "logit_lr"),
        ("E4_V6_dom_pac2x_F20noNN50", F20_NO_NN50, v6_base, "soft_domain_subj_pac2x", "logit_lr"),
        ("E5_Hybrid5_none_F21_logit", F21_FEATURES, hybrid_base, "none", "logit_lr"),
        ("E6_Hybrid5_softDom_F21_logit", F21_FEATURES, hybrid_base, "soft_domain_subj", "logit_lr"),
        ("E7_Hybrid5_domPac2x_F21_logit", F21_FEATURES, hybrid_base, "soft_domain_subj_pac2x", "logit_lr"),
        ("E8_Hybrid5_domPac2x_F20noNN50", F20_NO_NN50, hybrid_base, "soft_domain_subj_pac2x", "logit_lr"),
        ("E9_Hybrid5_eqDom_F20noNN50", F20_NO_NN50, hybrid_base, "equal_domain_class_pac15x", "logit_lr"),
        ("E10_Hybrid5_eqDom_F21_logit", F21_FEATURES, hybrid_base, "equal_domain_class_pac15x", "logit_lr"),
    ]

    for name, feats, builders, wt, meta_mode in experiments:
        ts = time.time()
        preds = fit_predict_stack(tr, dev, feats, builders, wt, meta_mode)
        rows = eval_dev_suite(name, dev, preds)
        all_rows.extend(rows)
        macro_auc = np.mean([r["AUROC"] for r in rows])
        macro_ap = np.mean([r["PR_AUC"] for r in rows])
        macro_brier = np.mean([r["Brier"] for r in rows])
        print(
            f"Done {name:30s} ({time.time()-ts:5.1f}s) | "
            f"Macro AUROC={macro_auc:.4f} PR_AUC={macro_ap:.4f} Brier={macro_brier:.4f} | "
            f"DB_AUC={rows[0]['AUROC']:.4f} DB_AP={rows[0]['PR_AUC']:.4f} | "
            f"PW_AP={rows[1]['PR_AUC']:.4f} PW_PAC05={rows[1]['PAC_PVC_FPR_05']:.4f} | "
            f"LIU_AP={rows[2]['PR_AUC']:.4f} LIU_PAC05={rows[2]['PAC_PVC_FPR_05']:.4f}",
            flush=True,
        )

    df_res = pd.DataFrame(all_rows)
    df_res.to_csv(OUT / "v7_dev_ablation_detail.csv", index=False, lineterminator="\n")

    macro = (
        df_res.groupby("experiment", sort=False)[["AUROC", "PR_AUC", "Brier", "Sens_05", "Spec_05", "Sens_08", "Spec_08"]]
        .mean()
        .reset_index()
    )
    # Add per-cohort key highlights to macro summary
    piv_ap = df_res.pivot(index="experiment", columns="dataset", values="PR_AUC").add_prefix("AP_")
    piv_auc = df_res.pivot(index="experiment", columns="dataset", values="AUROC").add_prefix("AUC_")
    piv_pac = df_res.pivot(index="experiment", columns="dataset", values="PAC_PVC_FPR_05")[["pulsewatch", "liu"]].rename(
        columns={"pulsewatch": "PW_PAC_FPR05", "liu": "LIU_PAC_FPR05"}
    )
    macro = macro.merge(piv_auc.reset_index(), on="experiment").merge(piv_ap.reset_index(), on="experiment").merge(piv_pac.reset_index(), on="experiment")
    macro.to_csv(OUT / "v7_dev_ablation_macro.csv", index=False, lineterminator="\n")

    print("\n=== V7 DEV ABLATION MACRO SUMMARY ===", flush=True)
    print(macro.round(4).to_string(index=False), flush=True)
    print(f"\nTotal time: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
