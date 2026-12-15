"""Huấn luyện, đóng băng mô hình HealthSense V7 Hybrid5 Stacking (chọn hoàn toàn trên DEV)
và đánh giá đối chuẩn 1 lần duy nhất trên 3 tập TEST khoá so với V6C và Wiesel–Microlife.

Cấu hình thắng cuộc trên DEV (E6_Hybrid5_softDom_F21_logit):
- 21 đặc trưng = 14 đặc trưng V6 gốc + 7 tỷ lệ sinh lý/thang đo nội bộ (0 đổi phần cứng):
  RMSSD_over_MeanNN, SD1_over_SD2, RMSSD_over_SDNN, log_HF, log_Total_Power,
  SampEn_x_CV, SampEn_x_RMSSD_norm.
- Trọng số huấn luyện mềm cân bằng domain + subject + lớp (`soft_domain_subj`).
- 5 Base Learners đa họ: ExtraTrees_reg, XGBoost_reg, HistGB_reg, Smooth_MLP, Smooth_SplineLR.
- Meta-Learner: StandardScaler + LogisticRegression trên log-odds (logit OOF, GroupKFold 5 theo domain:subject_id).

Quy trình nghiêm ngặt:
1. Huấn luyện & đóng gói riêng tại `2_model/models/healthsense_af_v7_hybrid5_stacking.pkl` + `.json`
   (KHÔNG chạm vào `healthsense_af_v6c_stacking.pkl` hay bất kỳ file đóng băng V6 nào).
2. Tối ưu quy tắc mức bệnh nhân `V7_TEMPORAL_RULE` CHỈ TRÊN 3 TẬP DEV (`deepbeat_dev`, `pulsewatch_dev`, `liu_dev`).
3. Khóa cứng mô hình + quy tắc và đánh giá 1 lần duy nhất trên 3 tập TEST (`deepbeat`, `pulsewatch`, `liu`)
   với 5.000 subject-cluster bootstrap 95% CI, paired delta (V7 - V6C), stress-test PAC/PVC/SVT và đo độ trễ suy luận.

Chạy từ gốc repo:
  PYTHONPATH=. python 4_paper/analyses/v7_train_lock_and_eval_test.py
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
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
ART = ROOT / "3_evaluation/results"
OUT = ROOT / "4_paper/results"
MODELS = ROOT / "2_model/models"
OUT.mkdir(parents=True, exist_ok=True)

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

RULE_V2 = json.loads((ART / "FROZEN_GLOBAL_RULE_V2.json").read_text(encoding="utf-8"))
SEED = 42
BOOT_SEED = 20261215
N_BOOT = 5000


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


def fit_with_weights(model, X: np.ndarray, y: np.ndarray, sw: np.ndarray):
    if isinstance(model, Pipeline):
        last_name, last_est = model.steps[-1]
        if isinstance(last_est, MLPClassifier):
            rng = np.random.default_rng(SEED)
            probs = sw / sw.sum()
            idx = rng.choice(len(y), size=len(y), replace=True, p=probs)
            model.fit(X[idx], y[idx])
        else:
            model.fit(X, y, **{f"{last_name}__sample_weight": sw})
    else:
        model.fit(X, y, sample_weight=sw)


def predict_bundle(bundle: dict, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    X = df[bundle["features"]].to_numpy(dtype=float)
    names = list(bundle["base_models"].keys())
    per_base = {n: bundle["base_models"][n].predict_proba(X)[:, 1] for n in names}
    base_mat = np.column_stack([per_base[n] for n in names])
    meta_in = logit(np.clip(base_mat, 1e-4, 1.0 - 1e-4))
    p_meta = bundle["meta"].predict_proba(meta_in)[:, 1]
    ens_std = base_mat.std(axis=1)
    return p_meta, ens_std, per_base


def load_cohort(split: str) -> dict[str, pd.DataFrame]:
    out = {}
    # DeepBeat
    db_vs = pd.read_csv(ART / f"deepbeat_{split}_verified_streams.csv", low_memory=False)
    db_ft_path = (
        ROOT / "1_prepare_data/data/features/v6/deepbeat_validate_v6_14f.csv"
        if split == "dev"
        else ROOT / "1_prepare_data/data/features/v6/deepbeat_test_independent_v6_14f.csv"
    )
    db_ft = pd.read_csv(db_ft_path, low_memory=False)
    db = db_vs.merge(db_ft[["global_index", *V6_FEATURES]], on="global_index", how="left", validate="one_to_one")
    assert db[V6_FEATURES].isna().sum().sum() == 0
    out["deepbeat"] = add_v7_features(db)

    # PulseWatch
    pw_vs = pd.read_csv(ART / f"pulsewatch_{split}_verified_streams.csv", low_memory=False)
    pw_ft = pd.read_csv(ROOT / f"1_prepare_data/data/splits/pulsewatch_{split}.csv", low_memory=False)
    pw = pw_vs.merge(pw_ft[["segment", *V6_FEATURES]], on="segment", how="left", validate="one_to_one")
    assert pw[V6_FEATURES].isna().sum().sum() == 0
    out["pulsewatch"] = add_v7_features(pw)

    # Liu
    liu_vs = pd.read_csv(ART / f"liu_{split}_verified_streams.csv", low_memory=False)
    liu_ft = pd.read_csv(ROOT / f"1_prepare_data/data/splits/liu_{split}.csv", low_memory=False)
    liu = liu_vs.merge(
        liu_ft[["subject_id", "idx_0", "idx_1", "idx_2", *V6_FEATURES]],
        on=["subject_id", "idx_0", "idx_1", "idx_2"], how="left", validate="one_to_one",
    )
    assert liu[V6_FEATURES].isna().sum().sum() == 0
    out["liu"] = add_v7_features(liu)
    return out


# ---------------------------------------------------------------------------
# Temporal persistence rule evaluation & DEV-only tuning
# ---------------------------------------------------------------------------
def longest_true_run(values: np.ndarray) -> int:
    best = cur = 0
    for v in values:
        if bool(v):
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def eval_subject_rule(df: pd.DataFrame, prob_col: str, std_col: str, rule: dict) -> dict:
    bp = rule["base"]["probability_threshold"]
    bu = rule["base"]["uncertainty_threshold"]
    bk = rule["base"]["min_consecutive"]
    rp = rule["rescue"]["probability_threshold"]
    ru = rule["rescue"]["uncertainty_threshold"]
    rk = rule["rescue"]["min_consecutive"]

    tp = fn = tn = fp = 0
    for _, sdf in df.groupby("subject_id", sort=False):
        y_true = int((sdf["label"] == 1).any())
        b_max = r_max = 0
        for _, st in sdf.groupby("stream_id", sort=False):
            st = st.sort_values("order_in_stream")
            p = st[prob_col].to_numpy(dtype=float)
            s = st[std_col].to_numpy(dtype=float)
            b_max = max(b_max, longest_true_run((p >= bp) & (s <= bu)))
            r_max = max(r_max, longest_true_run((p >= rp) & (s <= ru)))
        pred = (b_max >= bk) or (r_max >= rk)
        if y_true == 1 and pred:
            tp += 1
        elif y_true == 1 and not pred:
            fn += 1
        elif y_true == 0 and not pred:
            tn += 1
        else:
            fp += 1
    sens = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    ppv = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else float("nan")
    acc = (tp + tn) / (tp + fn + tn + fp)
    bacc = 0.5 * (sens + spec)
    return {
        "n_subjects": tp + fn + tn + fp,
        "TP": tp, "FN": fn, "TN": tn, "FP": fp,
        "Sensitivity": sens, "Specificity": spec, "PPV": ppv, "F1": f1,
        "Accuracy": acc, "Balanced_Acc": bacc,
    }


def tune_v7_rule_on_dev(dev: dict[str, pd.DataFrame]) -> tuple[dict, pd.DataFrame]:
    """Chọn ngưỡng uncertainty & probability cho V7 CHỈ TRÊN 3 TẬP DEV.
    Ưu tiên: (1) tối thiểu hóa tổng FP trên DEV (đặc hiệu cao), (2) tối đa hóa Macro Balanced Acc,
    (3) tối đa hóa Macro Sensitivity.
    """
    candidates = []
    for bp in (0.75, 0.80, 0.85):
        for bu in (0.08, 0.12, 0.15, 0.20):
            for bk in (4, 5):
                for rp in (0.88, 0.90, 0.92):
                    for ru in (0.08, 0.12, 0.15):
                        for rk in (2, 3):
                            rule = {
                                "base": {"probability_threshold": bp, "uncertainty_threshold": bu, "min_consecutive": bk},
                                "rescue": {"probability_threshold": rp, "uncertainty_threshold": ru, "min_consecutive": rk},
                            }
                            per = {k: eval_subject_rule(dev[k], "v7_prob", "v7_std", rule) for k in ("deepbeat", "pulsewatch", "liu")}
                            tot_fp = sum(per[k]["FP"] for k in per)
                            tot_fn = sum(per[k]["FN"] for k in per)
                            macro_bacc = float(np.mean([per[k]["Balanced_Acc"] for k in per]))
                            macro_sens = float(np.mean([per[k]["Sensitivity"] for k in per]))
                            macro_spec = float(np.mean([per[k]["Specificity"] for k in per]))
                            candidates.append({
                                "bp": bp, "bu": bu, "bk": bk, "rp": rp, "ru": ru, "rk": rk,
                                "tot_FP": tot_fp, "tot_FN": tot_fn,
                                "macro_BAcc": macro_bacc, "macro_Sens": macro_sens, "macro_Spec": macro_spec,
                                "db_Sens": per["deepbeat"]["Sensitivity"], "db_Spec": per["deepbeat"]["Specificity"],
                                "pw_Sens": per["pulsewatch"]["Sensitivity"], "pw_Spec": per["pulsewatch"]["Specificity"],
                                "liu_Sens": per["liu"]["Sensitivity"], "liu_Spec": per["liu"]["Specificity"],
                            })
    df_c = pd.DataFrame(candidates)
    # Sort: maximize macro_BAcc, then minimize tot_FP, then maximize macro_Spec, then prefer conservative higher thresholds
    df_c = df_c.sort_values(
        by=["macro_BAcc", "tot_FP", "macro_Spec", "bp", "rp", "bk"],
        ascending=[False, True, False, False, False, False],
    ).reset_index(drop=True)
    best = df_c.iloc[0]
    best_rule = {
        "name": "V7_TEMPORAL_RULE_DEV_LOCKED",
        "base": {
            "probability_threshold": float(best["bp"]),
            "uncertainty_threshold": float(best["bu"]),
            "min_consecutive": int(best["bk"]),
        },
        "rescue": {
            "probability_threshold": float(best["rp"]),
            "uncertainty_threshold": float(best["ru"]),
            "min_consecutive": int(best["rk"]),
        },
        "dev_macro_BAcc": float(best["macro_BAcc"]),
        "dev_tot_FP": int(best["tot_FP"]),
        "dev_tot_FN": int(best["tot_FN"]),
    }
    return best_rule, df_c


# ---------------------------------------------------------------------------
# Bootstrap 95% CI & Paired Delta (V7 - V6C) on TEST
# ---------------------------------------------------------------------------
def window_metrics_and_paired_delta(df: pd.DataFrame, rng: np.random.Generator, dataset: str) -> tuple[list[dict], dict]:
    y = df["label"].to_numpy(dtype=int)
    p6 = df["meta_probability"].to_numpy(dtype=float)
    p7 = df["v7_prob"].to_numpy(dtype=float)
    subj = df["subject_id"].astype(str).to_numpy()
    subjects, codes = np.unique(subj, return_inverse=True)
    n_subj = len(subjects)

    draws = rng.integers(0, n_subj, size=(N_BOOT, n_subj))
    weight = np.stack([np.bincount(r, minlength=n_subj) for r in draws]).astype(float)
    pos_s = np.bincount(codes, weights=(y == 1), minlength=n_subj)
    neg_s = np.bincount(codes, weights=(y == 0), minlength=n_subj)
    both = ((weight @ pos_s) > 0) & ((weight @ neg_s) > 0)

    rows = []
    for model_name, p in [("HealthSense V6C (frozen)", p6), ("HealthSense V7 Hybrid5", p7)]:
        auroc = float(roc_auc_score(y, p))
        pr_auc = float(average_precision_score(y, p))
        brier = float(brier_score_loss(y, p))
        for thr in (0.50, 0.80, 0.90):
            pred = p >= thr
            tp_s = np.bincount(codes, weights=(pred & (y == 1)), minlength=n_subj)
            fn_s = np.bincount(codes, weights=(~pred & (y == 1)), minlength=n_subj)
            tn_s = np.bincount(codes, weights=(~pred & (y == 0)), minlength=n_subj)
            fp_s = np.bincount(codes, weights=(pred & (y == 0)), minlength=n_subj)

            tp, fn, tn, fp = float(tp_s.sum()), float(fn_s.sum()), float(tn_s.sum()), float(fp_s.sum())
            sens = tp / (tp + fn)
            spec = tn / (tn + fp)
            ppv = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
            npv = tn / (tn + fn) if (tn + fn) > 0 else float("nan")
            f1 = (2 * tp) / (2 * tp + fp + fn)
            bacc = 0.5 * (sens + spec)

            btp, bfn, btn, bfp = weight[both] @ tp_s, weight[both] @ fn_s, weight[both] @ tn_s, weight[both] @ fp_s
            with np.errstate(divide="ignore", invalid="ignore"):
                bsens = btp / (btp + bfn)
                bspec = btn / (btn + bfp)
                bf1 = (2 * btp) / (2 * btp + bfp + bfn)
            rows.append({
                "dataset": dataset, "model": model_name, "threshold": thr,
                "n_windows": int(len(y)), "n_participants": int(n_subj),
                "AUROC": auroc, "PR_AUC": pr_auc, "Brier": brier,
                "Sensitivity": sens, "Sens_CI95_low": float(np.nanquantile(bsens, 0.025)), "Sens_CI95_high": float(np.nanquantile(bsens, 0.975)),
                "Specificity": spec, "Spec_CI95_low": float(np.nanquantile(bspec, 0.025)), "Spec_CI95_high": float(np.nanquantile(bspec, 0.975)),
                "PPV": ppv, "NPV": npv, "F1": f1, "F1_CI95_low": float(np.nanquantile(bf1, 0.025)), "F1_CI95_high": float(np.nanquantile(bf1, 0.975)),
                "Balanced_Acc": bacc, "TP": int(tp), "FN": int(fn), "TN": int(tn), "FP": int(fp),
            })

    # Paired bootstrap delta for AUROC, PR_AUC, Brier (1000 resamples for exact weighted AUC/AP speed)
    n_pair = 1000
    d_auc, d_ap, d_brier = [], [], []
    for r in draws[:n_pair]:
        w_subj = np.bincount(r, minlength=n_subj)
        w_row = w_subj[codes].astype(float)
        if (w_row[y == 1].sum() == 0) or (w_row[y == 0].sum() == 0):
            continue
        d_auc.append(roc_auc_score(y, p7, sample_weight=w_row) - roc_auc_score(y, p6, sample_weight=w_row))
        d_ap.append(average_precision_score(y, p7, sample_weight=w_row) - average_precision_score(y, p6, sample_weight=w_row))
        d_brier.append(brier_score_loss(y, p7, sample_weight=w_row) - brier_score_loss(y, p6, sample_weight=w_row))

    delta = {
        "dataset": dataset,
        "V6C_AUROC": float(roc_auc_score(y, p6)),
        "V7_AUROC": float(roc_auc_score(y, p7)),
        "dAUROC": float(roc_auc_score(y, p7) - roc_auc_score(y, p6)),
        "dAUROC_CI95_low": float(np.quantile(d_auc, 0.025)),
        "dAUROC_CI95_high": float(np.quantile(d_auc, 0.975)),
        "V6C_PR_AUC": float(average_precision_score(y, p6)),
        "V7_PR_AUC": float(average_precision_score(y, p7)),
        "dPR_AUC": float(average_precision_score(y, p7) - average_precision_score(y, p6)),
        "dPR_AUC_CI95_low": float(np.quantile(d_ap, 0.025)),
        "dPR_AUC_CI95_high": float(np.quantile(d_ap, 0.975)),
        "V6C_Brier": float(brier_score_loss(y, p6)),
        "V7_Brier": float(brier_score_loss(y, p7)),
        "dBrier": float(brier_score_loss(y, p7) - brier_score_loss(y, p6)),
        "dBrier_CI95_low": float(np.quantile(d_brier, 0.025)),
        "dBrier_CI95_high": float(np.quantile(d_brier, 0.975)),
    }
    return rows, delta


def main() -> None:
    t0 = time.time()

    # 1. Load train, DEV, TEST
    tr = pd.read_csv(ROOT / "1_prepare_data/data/features/v7/healthsense_af_v6c_pacaware_train.csv", low_memory=False)
    tr = tr.loc[common_valid_mask(tr)].reset_index(drop=True)
    tr["group_id"] = tr["domain"].astype(str) + ":" + tr["subject_id"].astype(str)
    tr["y"] = pd.to_numeric(tr["label_v7"], errors="raise").astype(int)
    tr = add_v7_features(tr)

    X_tr = tr[F21].to_numpy(dtype=float)
    y_tr = tr["y"].to_numpy(dtype=int)
    groups = tr["group_id"].to_numpy()
    sw = compute_soft_domain_weights(tr)

    # 2. Train V7 Hybrid5 with 5-fold GroupKFold OOF
    print("Training HealthSense V7 Hybrid5 (5-fold GroupKFold OOF + full fit)...", flush=True)
    builders = build_v7_base_models()
    names = list(builders.keys())
    oof = np.zeros((len(tr), len(names)), dtype=float)
    gkf = GroupKFold(n_splits=5)
    for fi, (ti, vi) in enumerate(gkf.split(X_tr, y_tr, groups), 1):
        for j, name in enumerate(names):
            m = clone(builders[name])
            fit_with_weights(m, X_tr[ti], y_tr[ti], sw[ti])
            oof[vi, j] = m.predict_proba(X_tr[vi])[:, 1]
        print(f"  Completed OOF fold {fi}/5 ({time.time()-t0:.1f}s)", flush=True)

    oof_logit = logit(np.clip(oof, 1e-4, 1.0 - 1e-4))
    meta = Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(C=1.0, max_iter=1000))])
    meta.fit(oof_logit, y_tr)

    oof_meta = meta.predict_proba(oof_logit)[:, 1]
    oof_auc = float(roc_auc_score(y_tr, oof_meta))
    oof_ap = float(average_precision_score(y_tr, oof_meta))
    print(f"  OOF meta AUROC={oof_auc:.4f} PR_AUC={oof_ap:.4f}", flush=True)

    final_base = {}
    for name in names:
        m = clone(builders[name])
        fit_with_weights(m, X_tr, y_tr, sw)
        final_base[name] = m
        print(f"  Fitted final {name} ({time.time()-t0:.1f}s)", flush=True)

    bundle = {
        "version": "V7_HYBRID5_STACKING_EXPERIMENTAL",
        "features": F21,
        "base_features_v6": V6_FEATURES,
        "derived_features_v7": V7_DERIVED,
        "base_models": final_base,
        "meta": meta,
        "meta_transform": "logit(clip(p, 1e-4, 1-1e-4))",
        "weight_scheme": "soft_domain_subj",
        "oof_auroc": oof_auc,
        "oof_pr_auc": oof_ap,
        "meta_coefficients": {n: float(c) for n, c in zip(names, meta.named_steps["lr"].coef_[0])},
    }

    model_path = MODELS / "healthsense_af_v7_hybrid5_stacking.pkl"
    joblib.dump(bundle, model_path, compress=3)
    sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    print(f"Saved V7 bundle -> {model_path.name} ({model_path.stat().st_size/1e6:.2f} MB, sha256={sha[:12]}...)", flush=True)

    # 3. Predict on DEV and tune V7 Temporal Rule STRICTLY ON DEV
    dev = load_cohort("dev")
    dev_summary_rows = []
    for k in ("deepbeat", "pulsewatch", "liu"):
        p7, s7, _ = predict_bundle(bundle, dev[k])
        dev[k]["v7_prob"] = p7
        dev[k]["v7_std"] = s7
        y = dev[k]["label"].to_numpy(dtype=int)
        p6 = dev[k]["meta_probability"].to_numpy(dtype=float)
        dev_summary_rows.append({
            "dataset": k,
            "V6C_AUROC": float(roc_auc_score(y, p6)),
            "V7_AUROC": float(roc_auc_score(y, p7)),
            "V6C_PR_AUC": float(average_precision_score(y, p6)),
            "V7_PR_AUC": float(average_precision_score(y, p7)),
            "V6C_Brier": float(brier_score_loss(y, p6)),
            "V7_Brier": float(brier_score_loss(y, p7)),
            "V7_std_median": float(np.median(s7)),
            "V7_std_p90": float(np.quantile(s7, 0.90)),
        })
    df_dev_sum = pd.DataFrame(dev_summary_rows)
    df_dev_sum.to_csv(OUT / "v7_final_dev_summary.csv", index=False, lineterminator="\n")
    print("\n=== V7 vs V6C ON DEV ===", flush=True)
    print(df_dev_sum.round(4).to_string(index=False), flush=True)

    v7_rule, df_rule_grid = tune_v7_rule_on_dev(dev)
    (OUT / "V7_LOCKED_TEMPORAL_RULE.json").write_text(json.dumps(v7_rule, indent=2) + "\n", encoding="utf-8")
    df_rule_grid.head(15).to_csv(OUT / "v7_dev_rule_top15.csv", index=False, lineterminator="\n")
    print("\nLocked V7 Temporal Rule (tuned ONLY on DEV):", json.dumps(v7_rule, indent=2), flush=True)

    # Save V7 model card JSON
    card = {
        "model_file": model_path.name,
        "sha256": sha,
        "size_mb": round(model_path.stat().st_size / 1e6, 2),
        "version": bundle["version"],
        "features": F21,
        "weight_scheme": bundle["weight_scheme"],
        "meta_transform": bundle["meta_transform"],
        "meta_coefficients": bundle["meta_coefficients"],
        "oof_auroc": oof_auc,
        "oof_pr_auc": oof_ap,
        "locked_temporal_rule_dev": v7_rule,
        "python": platform.python_version(),
    }
    (MODELS / "healthsense_af_v7_hybrid5_stacking.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")

    # 4. SINGLE LOCKED EVALUATION ON 3 TEST COHORTS
    print("\nRunning single locked evaluation on TEST sets (DeepBeat, PulseWatch, Liu)...", flush=True)
    test = load_cohort("test")
    rng = np.random.default_rng(BOOT_SEED)
    win_rows = []
    delta_rows = []
    subj_rows = []
    arr_rows = []

    for k in ("deepbeat", "pulsewatch", "liu"):
        p7, s7, _ = predict_bundle(bundle, test[k])
        test[k]["v7_prob"] = p7
        test[k]["v7_std"] = s7

        w_r, d_r = window_metrics_and_paired_delta(test[k], rng, f"{k}_TEST")
        win_rows.extend(w_r)
        delta_rows.append(d_r)

        # Subject-level: V6C + Rule V2 vs V7 + Rule V2 vs V7 + V7_RULE
        for label_m, pcol, scol, rule_obj in [
            ("HealthSense V6C + Global Rule V2 (locked)", "meta_probability", "ensemble_std", RULE_V2),
            ("HealthSense V7 + Global Rule V2 (unmodified)", "v7_prob", "v7_std", RULE_V2),
            ("HealthSense V7 + V7 Temporal Rule (DEV-locked)", "v7_prob", "v7_std", v7_rule),
        ]:
            sr = eval_subject_rule(test[k], pcol, scol, rule_obj)
            subj_rows.append({"dataset": f"{k}_TEST", "method": label_m, **sr})

    # Non-AF arrhythmia stress test (Wiesel-Microlife CV>0.06 vs V6C vs V7)
    for cls in ("NSR", "PAC_PVC"):
        sub = test["pulsewatch"][test["pulsewatch"]["class_name"] == cls]
        arr_rows.append({
            "dataset": "pulsewatch_TEST", "rhythm_group": cls, "n_windows": len(sub),
            "Microlife_CV06_FP": int((sub["CV"] > 0.06).sum()), "Microlife_CV06_FPR": float((sub["CV"] > 0.06).mean()),
            "V6C_05_FP": int((sub["meta_probability"] >= 0.50).sum()), "V6C_05_FPR": float((sub["meta_probability"] >= 0.50).mean()),
            "V7_05_FP": int((sub["v7_prob"] >= 0.50).sum()), "V7_05_FPR": float((sub["v7_prob"] >= 0.50).mean()),
            "V6C_08_FP": int((sub["meta_probability"] >= 0.80).sum()), "V6C_08_FPR": float((sub["meta_probability"] >= 0.80).mean()),
            "V7_08_FP": int((sub["v7_prob"] >= 0.80).sum()), "V7_08_FPR": float((sub["v7_prob"] >= 0.80).mean()),
        })

    for r_name in ("SR", "SVT", "PAC", "PVC", "VT"):
        sub = test["liu"][test["liu"]["rhythm"] == r_name]
        if len(sub) == 0:
            continue
        arr_rows.append({
            "dataset": "liu_TEST", "rhythm_group": r_name, "n_windows": len(sub),
            "Microlife_CV06_FP": int((sub["CV"] > 0.06).sum()), "Microlife_CV06_FPR": float((sub["CV"] > 0.06).mean()),
            "V6C_05_FP": int((sub["meta_probability"] >= 0.50).sum()), "V6C_05_FPR": float((sub["meta_probability"] >= 0.50).mean()),
            "V7_05_FP": int((sub["v7_prob"] >= 0.50).sum()), "V7_05_FPR": float((sub["v7_prob"] >= 0.50).mean()),
            "V6C_08_FP": int((sub["meta_probability"] >= 0.80).sum()), "V6C_08_FPR": float((sub["meta_probability"] >= 0.80).mean()),
            "V7_08_FP": int((sub["v7_prob"] >= 0.80).sum()), "V7_08_FPR": float((sub["v7_prob"] >= 0.80).mean()),
        })

    # 5. Latency benchmark (single-session 5-window batch: 72s PPG -> 5 x 30s windows)
    sample_5 = test["deepbeat"].iloc[:5].copy()
    v6_bundle = joblib.load(MODELS / "healthsense_af_v6c_stacking.pkl")
    # Warmup
    predict_bundle(bundle, sample_5)
    X5_v6 = sample_5[V6_FEATURES]
    for _ in range(3):
        _ = [v6_bundle["base_models"][n].predict_proba(X5_v6)[:, 1] for n in v6_bundle["base_models"]]
    t_v6 = []
    for _ in range(30):
        ts = time.perf_counter()
        bp = np.column_stack([v6_bundle["base_models"][n].predict_proba(X5_v6)[:, 1] for n in v6_bundle["base_models"]])
        _ = v6_bundle["meta"].predict_proba(bp)[:, 1]
        t_v6.append((time.perf_counter() - ts) * 1000.0)
    t_v7 = []
    for _ in range(30):
        ts = time.perf_counter()
        _ = predict_bundle(bundle, add_v7_features(sample_5))
        t_v7.append((time.perf_counter() - ts) * 1000.0)

    latency = {
        "batch_windows": 5,
        "V6C_median_ms": float(np.median(t_v6)),
        "V6C_p95_ms": float(np.quantile(t_v6, 0.95)),
        "V7_median_ms": float(np.median(t_v7)),
        "V7_p95_ms": float(np.quantile(t_v7, 0.95)),
        "V6C_model_mb": round((MODELS / "healthsense_af_v6c_stacking.pkl").stat().st_size / 1e6, 2),
        "V7_model_mb": round(model_path.stat().st_size / 1e6, 2),
    }
    (OUT / "v7_vs_v6c_latency.json").write_text(json.dumps(latency, indent=2) + "\n", encoding="utf-8")

    # Save all TEST comparison tables
    df_win = pd.DataFrame(win_rows)
    df_delta = pd.DataFrame(delta_rows)
    df_subj = pd.DataFrame(subj_rows)
    df_arr = pd.DataFrame(arr_rows)

    df_win.to_csv(OUT / "v7_vs_v6c_test_window.csv", index=False, lineterminator="\n")
    df_delta.to_csv(OUT / "v7_vs_v6c_test_paired_delta.csv", index=False, lineterminator="\n")
    df_subj.to_csv(OUT / "v7_vs_v6c_test_subject.csv", index=False, lineterminator="\n")
    df_arr.to_csv(OUT / "v7_vs_v6c_test_non_af_fpr.csv", index=False, lineterminator="\n")

    print("\n=== PAIRED BOOTSTRAP DELTA ON TEST (V7 - V6C) ===", flush=True)
    print(df_delta.round(4).to_string(index=False), flush=True)

    print("\n=== WINDOW-LEVEL TEST METRICS (V6C vs V7) ===", flush=True)
    print(df_win[["dataset", "model", "threshold", "AUROC", "PR_AUC", "Brier", "Sensitivity", "Specificity", "PPV", "F1", "TP", "FN", "TN", "FP"]].round(4).to_string(index=False), flush=True)

    print("\n=== SUBJECT-LEVEL TEST METRICS ===", flush=True)
    print(df_subj.round(4).to_string(index=False), flush=True)

    print("\n=== NON-AF ARRHYTHMIA FPR (MICROLIFE vs V6C vs V7) ===", flush=True)
    print(df_arr.round(4).to_string(index=False), flush=True)

    print("\n=== INFERENCE LATENCY (5-window 72s session) ===", flush=True)
    print(json.dumps(latency, indent=2), flush=True)
    print(f"\nTotal runtime: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
