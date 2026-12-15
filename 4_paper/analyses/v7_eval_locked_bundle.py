"""Đánh giá nhanh & khóa quy tắc cho gói mô hình V7 đã huấn luyện (`healthsense_af_v7_hybrid5_stacking.pkl`).

- Pre-extract streams thành mảng NumPy (tối ưu quy tắc DEV 432 tổ hợp trong < 1 giây).
- Đánh giá 1 lần duy nhất trên 3 tập TEST khoá với 5.000 subject-cluster bootstrap CIs,
  paired bootstrap delta (V7 - V6C), stress-test PAC/PVC/SVT và đo độ trễ suy luận so với
  `artifacts/v6_stacking.pkl`.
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
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = ROOT.parent
ART = ROOT / "3_evaluation/results"
OUT = ROOT / "4_paper/results"
MODELS = ROOT / "2_model/models"
V6_PKL = WORKSPACE_ROOT / "artifacts/v6_stacking.pkl"
V7_PKL = MODELS / "healthsense_af_v7_hybrid5_stacking.pkl"

V6_FEATURES = [
    "HR_mean", "Mean_NN", "SDNN", "RMSSD", "NN50", "pNN50", "CV",
    "HF", "Total_Power", "HF_norm", "SD1", "SD2", "SampEn", "PPG_AC",
]
RULE_V2 = json.loads((ART / "FROZEN_GLOBAL_RULE_V2.json").read_text(encoding="utf-8"))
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


def load_cohort(split: str) -> dict[str, pd.DataFrame]:
    out = {}
    db_vs = pd.read_csv(ART / f"deepbeat_{split}_verified_streams.csv", low_memory=False)
    db_ft_path = (
        ROOT / "1_prepare_data/data/features/v6/deepbeat_validate_v6_14f.csv"
        if split == "dev"
        else ROOT / "1_prepare_data/data/features/v6/deepbeat_test_independent_v6_14f.csv"
    )
    db = db_vs.merge(
        pd.read_csv(db_ft_path, low_memory=False)[["global_index", *V6_FEATURES]],
        on="global_index", how="left", validate="one_to_one",
    )
    out["deepbeat"] = add_v7_features(db)

    pw_vs = pd.read_csv(ART / f"pulsewatch_{split}_verified_streams.csv", low_memory=False)
    pw = pw_vs.merge(
        pd.read_csv(ROOT / f"1_prepare_data/data/splits/pulsewatch_{split}.csv", low_memory=False)[["segment", *V6_FEATURES]],
        on="segment", how="left", validate="one_to_one",
    )
    out["pulsewatch"] = add_v7_features(pw)

    liu_vs = pd.read_csv(ART / f"liu_{split}_verified_streams.csv", low_memory=False)
    liu = liu_vs.merge(
        pd.read_csv(ROOT / f"1_prepare_data/data/splits/liu_{split}.csv", low_memory=False)[["subject_id", "idx_0", "idx_1", "idx_2", *V6_FEATURES]],
        on=["subject_id", "idx_0", "idx_1", "idx_2"], how="left", validate="one_to_one",
    )
    out["liu"] = add_v7_features(liu)
    return out


def predict_bundle(bundle: dict, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    X = df[bundle["features"]].to_numpy(dtype=float)
    names = list(bundle["base_models"].keys())
    base_mat = np.column_stack([bundle["base_models"][n].predict_proba(X)[:, 1] for n in names])
    meta_in = logit(np.clip(base_mat, 1e-4, 1.0 - 1e-4))
    p_meta = bundle["meta"].predict_proba(meta_in)[:, 1]
    return p_meta, base_mat.std(axis=1)


def longest_true_run(values: np.ndarray) -> int:
    if not values.any():
        return 0
    padded = np.concatenate(([False], values, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    return int(np.max(ends - starts))


def preextract_streams(df: pd.DataFrame, prob_col: str, std_col: str) -> list[tuple[int, list[tuple[np.ndarray, np.ndarray]]]]:
    out = []
    for _, sdf in df.groupby("subject_id", sort=False):
        y_true = int((sdf["label"] == 1).any())
        streams = []
        for _, st in sdf.groupby("stream_id", sort=False):
            st = st.sort_values("order_in_stream")
            streams.append((st[prob_col].to_numpy(dtype=float), st[std_col].to_numpy(dtype=float)))
        out.append((y_true, streams))
    return out


def eval_preextracted(subjects_data, rule: dict) -> dict:
    bp, bu, bk = rule["base"]["probability_threshold"], rule["base"]["uncertainty_threshold"], rule["base"]["min_consecutive"]
    rp, ru, rk = rule["rescue"]["probability_threshold"], rule["rescue"]["uncertainty_threshold"], rule["rescue"]["min_consecutive"]
    tp = fn = tn = fp = 0
    for y_true, streams in subjects_data:
        pred = False
        for p, s in streams:
            if longest_true_run((p >= bp) & (s <= bu)) >= bk or longest_true_run((p >= rp) & (s <= ru)) >= rk:
                pred = True
                break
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
    npv = tn / (tn + fn) if (tn + fn) > 0 else float("nan")
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else float("nan")
    return {
        "n_subjects": tp + fn + tn + fp,
        "TP": tp, "FN": fn, "TN": tn, "FP": fp,
        "Sensitivity": sens, "Specificity": spec, "PPV": ppv, "NPV": npv,
        "F1": f1, "Accuracy": (tp + tn) / (tp + fn + tn + fp), "Balanced_Acc": 0.5 * (sens + spec),
    }


def tune_v7_rule_fast(dev: dict[str, pd.DataFrame]) -> tuple[dict, pd.DataFrame]:
    pre = {k: preextract_streams(dev[k], "v7_prob", "v7_std") for k in ("deepbeat", "pulsewatch", "liu")}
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
                            per = {k: eval_preextracted(pre[k], rule) for k in pre}
                            candidates.append({
                                "bp": bp, "bu": bu, "bk": bk, "rp": rp, "ru": ru, "rk": rk,
                                "tot_FP": sum(per[k]["FP"] for k in per),
                                "tot_FN": sum(per[k]["FN"] for k in per),
                                "macro_BAcc": float(np.mean([per[k]["Balanced_Acc"] for k in per])),
                                "macro_Sens": float(np.mean([per[k]["Sensitivity"] for k in per])),
                                "macro_Spec": float(np.mean([per[k]["Specificity"] for k in per])),
                                "db_Sens": per["deepbeat"]["Sensitivity"], "db_Spec": per["deepbeat"]["Specificity"],
                                "pw_Sens": per["pulsewatch"]["Sensitivity"], "pw_Spec": per["pulsewatch"]["Specificity"],
                                "liu_Sens": per["liu"]["Sensitivity"], "liu_Spec": per["liu"]["Specificity"],
                            })
    df_c = pd.DataFrame(candidates).sort_values(
        by=["macro_BAcc", "tot_FP", "macro_Spec", "bp", "rp", "bk"],
        ascending=[False, True, False, False, False, False],
    ).reset_index(drop=True)
    best = df_c.iloc[0]
    best_rule = {
        "name": "V7_TEMPORAL_RULE_DEV_LOCKED",
        "base": {"probability_threshold": float(best["bp"]), "uncertainty_threshold": float(best["bu"]), "min_consecutive": int(best["bk"])},
        "rescue": {"probability_threshold": float(best["rp"]), "uncertainty_threshold": float(best["ru"]), "min_consecutive": int(best["rk"])},
        "dev_macro_BAcc": float(best["macro_BAcc"]),
        "dev_tot_FP": int(best["tot_FP"]),
        "dev_tot_FN": int(best["tot_FN"]),
    }
    return best_rule, df_c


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

    # Full 95% CIs for AUROC, AP, Brier (1,000 subject-cluster resamples)
    n_ci = 1000
    ci_stats = {}
    for key, p in [("v6", p6), ("v7", p7)]:
        aucs, aps, brs = [], [], []
        for r in draws[:n_ci]:
            w_row = np.bincount(r, minlength=n_subj)[codes].astype(float)
            if (w_row[y == 1].sum() == 0) or (w_row[y == 0].sum() == 0):
                continue
            aucs.append(roc_auc_score(y, p, sample_weight=w_row))
            aps.append(average_precision_score(y, p, sample_weight=w_row))
            brs.append(brier_score_loss(y, p, sample_weight=w_row))
        ci_stats[key] = {
            "AUROC_lo": float(np.quantile(aucs, 0.025)), "AUROC_hi": float(np.quantile(aucs, 0.975)),
            "AP_lo": float(np.quantile(aps, 0.025)), "AP_hi": float(np.quantile(aps, 0.975)),
            "Brier_lo": float(np.quantile(brs, 0.025)), "Brier_hi": float(np.quantile(brs, 0.975)),
            "aucs": np.array(aucs), "aps": np.array(aps), "brs": np.array(brs),
        }

    rows = []
    for key, model_name, p in [("v6", "HealthSense V6C (frozen)", p6), ("v7", "HealthSense V7 Hybrid5", p7)]:
        auroc = float(roc_auc_score(y, p))
        pr_auc = float(average_precision_score(y, p))
        brier = float(brier_score_loss(y, p))
        cs = ci_stats[key]
        for thr in (0.50, 0.80, 0.90):
            pred = p >= thr
            tp_s = np.bincount(codes, weights=(pred & (y == 1)), minlength=n_subj)
            fn_s = np.bincount(codes, weights=(~pred & (y == 1)), minlength=n_subj)
            tn_s = np.bincount(codes, weights=(~pred & (y == 0)), minlength=n_subj)
            fp_s = np.bincount(codes, weights=(pred & (y == 0)), minlength=n_subj)
            tp, fn, tn, fp = float(tp_s.sum()), float(fn_s.sum()), float(tn_s.sum()), float(fp_s.sum())
            sens, spec = tp / (tp + fn), tn / (tn + fp)
            ppv = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
            npv = tn / (tn + fn) if (tn + fn) > 0 else float("nan")
            f1 = (2 * tp) / (2 * tp + fp + fn)
            btp, bfn, btn, bfp = weight[both] @ tp_s, weight[both] @ fn_s, weight[both] @ tn_s, weight[both] @ fp_s
            with np.errstate(divide="ignore", invalid="ignore"):
                bsens, bspec = btp / (btp + bfn), btn / (btn + bfp)
            rows.append({
                "dataset": dataset, "model": model_name, "threshold": thr,
                "n_windows": int(len(y)), "n_participants": int(n_subj),
                "AUROC": auroc, "AUROC_CI95_low": cs["AUROC_lo"], "AUROC_CI95_high": cs["AUROC_hi"],
                "PR_AUC": pr_auc, "PR_AUC_CI95_low": cs["AP_lo"], "PR_AUC_CI95_high": cs["AP_hi"],
                "Brier": brier, "Brier_CI95_low": cs["Brier_lo"], "Brier_CI95_high": cs["Brier_hi"],
                "Sensitivity": sens, "Sens_CI95_low": float(np.nanquantile(bsens, 0.025)), "Sens_CI95_high": float(np.nanquantile(bsens, 0.975)),
                "Specificity": spec, "Spec_CI95_low": float(np.nanquantile(bspec, 0.025)), "Spec_CI95_high": float(np.nanquantile(bspec, 0.975)),
                "PPV": ppv, "NPV": npv, "F1": f1, "Balanced_Acc": 0.5 * (sens + spec),
                "TP": int(tp), "FN": int(fn), "TN": int(tn), "FP": int(fp),
            })

    d_auc = ci_stats["v7"]["aucs"] - ci_stats["v6"]["aucs"]
    d_ap = ci_stats["v7"]["aps"] - ci_stats["v6"]["aps"]
    d_br = ci_stats["v7"]["brs"] - ci_stats["v6"]["brs"]
    delta = {
        "dataset": dataset,
        "V6C_AUROC": float(roc_auc_score(y, p6)), "V7_AUROC": float(roc_auc_score(y, p7)),
        "dAUROC": float(roc_auc_score(y, p7) - roc_auc_score(y, p6)),
        "dAUROC_CI95_low": float(np.quantile(d_auc, 0.025)), "dAUROC_CI95_high": float(np.quantile(d_auc, 0.975)),
        "V6C_PR_AUC": float(average_precision_score(y, p6)), "V7_PR_AUC": float(average_precision_score(y, p7)),
        "dPR_AUC": float(average_precision_score(y, p7) - average_precision_score(y, p6)),
        "dPR_AUC_CI95_low": float(np.quantile(d_ap, 0.025)), "dPR_AUC_CI95_high": float(np.quantile(d_ap, 0.975)),
        "V6C_Brier": float(brier_score_loss(y, p6)), "V7_Brier": float(brier_score_loss(y, p7)),
        "dBrier": float(brier_score_loss(y, p7) - brier_score_loss(y, p6)),
        "dBrier_CI95_low": float(np.quantile(d_br, 0.025)), "dBrier_CI95_high": float(np.quantile(d_br, 0.975)),
    }
    return rows, delta


def main() -> None:
    t0 = time.time()
    bundle = joblib.load(V7_PKL)
    sha = hashlib.sha256(V7_PKL.read_bytes()).hexdigest()
    print(f"Loaded V7 bundle: {V7_PKL.name} ({V7_PKL.stat().st_size/1e6:.2f} MB), meta_coefs={bundle['meta_coefficients']}", flush=True)

    # 1. DEV prediction & fast rule tuning
    dev = load_cohort("dev")
    for k in ("deepbeat", "pulsewatch", "liu"):
        p7, s7 = predict_bundle(bundle, dev[k])
        dev[k]["v7_prob"] = p7
        dev[k]["v7_std"] = s7

    v7_rule, df_rule_grid = tune_v7_rule_fast(dev)
    (OUT / "V7_LOCKED_TEMPORAL_RULE.json").write_text(json.dumps(v7_rule, indent=2) + "\n", encoding="utf-8")
    df_rule_grid.head(15).to_csv(OUT / "v7_dev_rule_top15.csv", index=False, lineterminator="\n")
    print("Locked V7 Rule (DEV-only):", json.dumps(v7_rule, indent=2), flush=True)

    card = {
        "model_file": V7_PKL.name,
        "sha256": sha,
        "size_mb": round(V7_PKL.stat().st_size / 1e6, 2),
        "version": bundle["version"],
        "features": bundle["features"],
        "weight_scheme": bundle["weight_scheme"],
        "meta_transform": bundle["meta_transform"],
        "meta_coefficients": bundle["meta_coefficients"],
        "oof_auroc": bundle["oof_auroc"],
        "oof_pr_auc": bundle["oof_pr_auc"],
        "locked_temporal_rule_dev": v7_rule,
        "python": platform.python_version(),
    }
    (MODELS / "healthsense_af_v7_hybrid5_stacking.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")

    # 2. Single locked evaluation on 3 TEST cohorts
    test = load_cohort("test")
    rng = np.random.default_rng(BOOT_SEED)
    win_rows, delta_rows, subj_rows, arr_rows = [], [], [], []
    for k in ("deepbeat", "pulsewatch", "liu"):
        p7, s7 = predict_bundle(bundle, test[k])
        test[k]["v7_prob"] = p7
        test[k]["v7_std"] = s7

        w_r, d_r = window_metrics_and_paired_delta(test[k], rng, f"{k}_TEST")
        win_rows.extend(w_r)
        delta_rows.append(d_r)

        pre_v6 = preextract_streams(test[k], "meta_probability", "ensemble_std")
        pre_v7 = preextract_streams(test[k], "v7_prob", "v7_std")
        for label_m, pre_data, rule_obj in [
            ("HealthSense V6C + Global Rule V2 (locked)", pre_v6, RULE_V2),
            ("HealthSense V7 + Global Rule V2 (unmodified)", pre_v7, RULE_V2),
            ("HealthSense V7 + V7 Temporal Rule (DEV-locked)", pre_v7, v7_rule),
        ]:
            subj_rows.append({"dataset": f"{k}_TEST", "method": label_m, **eval_preextracted(pre_data, rule_obj)})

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

    # Save all TEST comparison tables BEFORE optional V6C latency check
    df_win = pd.DataFrame(win_rows)
    df_delta = pd.DataFrame(delta_rows)
    df_subj = pd.DataFrame(subj_rows)
    df_arr = pd.DataFrame(arr_rows)
    df_win.to_csv(OUT / "v7_vs_v6c_test_window.csv", index=False, lineterminator="\n")
    df_delta.to_csv(OUT / "v7_vs_v6c_test_paired_delta.csv", index=False, lineterminator="\n")
    df_subj.to_csv(OUT / "v7_vs_v6c_test_subject.csv", index=False, lineterminator="\n")
    df_arr.to_csv(OUT / "v7_vs_v6c_test_non_af_fpr.csv", index=False, lineterminator="\n")

    # 3. Latency & size benchmark vs artifacts/v6_stacking.pkl (with graceful sklearn-version fallback)
    sample_5 = test["deepbeat"].iloc[:5].copy()
    t_v7 = []
    predict_bundle(bundle, sample_5)
    for _ in range(30):
        ts = time.perf_counter()
        predict_bundle(bundle, add_v7_features(sample_5))
        t_v7.append((time.perf_counter() - ts) * 1000.0)

    latency = {
        "batch_windows": 5,
        "V7_median_ms": float(np.median(t_v7)),
        "V7_p95_ms": float(np.quantile(t_v7, 0.95)),
        "V7_model_mb": round(V7_PKL.stat().st_size / 1e6, 2),
        "V6C_model_mb": round(V6_PKL.stat().st_size / 1e6, 2) if V6_PKL.exists() else None,
    }
    if V6_PKL.exists():
        try:
            v6_bundle = joblib.load(V6_PKL)
            X5_v6 = sample_5[V6_FEATURES]
            for _ in range(3):
                _ = [v6_bundle["base_models"][n].predict_proba(X5_v6)[:, 1] for n in v6_bundle["base_models"]]
            t_v6 = []
            for _ in range(30):
                ts = time.perf_counter()
                bp = np.column_stack([v6_bundle["base_models"][n].predict_proba(X5_v6)[:, 1] for n in v6_bundle["base_models"]])
                _ = v6_bundle["meta"].predict_proba(bp)[:, 1]
                t_v6.append((time.perf_counter() - ts) * 1000.0)
            latency["V6C_median_ms"] = float(np.median(t_v6))
            latency["V6C_p95_ms"] = float(np.quantile(t_v6, 0.95))
        except Exception as err:
            latency["V6C_load_note"] = f"Skipped live unpickle due to sklearn version mismatch: {type(err).__name__}"

    (OUT / "v7_vs_v6c_latency.json").write_text(json.dumps(latency, indent=2) + "\n", encoding="utf-8")

    print("\n=== PAIRED BOOTSTRAP DELTA ON TEST (V7 - V6C) ===", flush=True)
    print(df_delta.round(4).to_string(index=False), flush=True)
    print("\n=== WINDOW-LEVEL TEST METRICS (V6C vs V7) ===", flush=True)
    print(df_win[["dataset", "model", "threshold", "AUROC", "PR_AUC", "Brier", "Sensitivity", "Specificity", "PPV", "F1", "TP", "FN", "TN", "FP"]].round(4).to_string(index=False), flush=True)
    print("\n=== SUBJECT-LEVEL TEST METRICS ===", flush=True)
    print(df_subj.round(4).to_string(index=False), flush=True)
    print("\n=== NON-AF ARRHYTHMIA FPR (MICROLIFE vs V6C vs V7) ===", flush=True)
    print(df_arr.round(4).to_string(index=False), flush=True)
    print("\n=== INFERENCE LATENCY & MODEL SIZE ===", flush=True)
    print(json.dumps(latency, indent=2), flush=True)
    print(f"\nTotal runtime: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
