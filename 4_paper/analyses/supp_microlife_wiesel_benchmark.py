"""So sánh đối chuẩn giữa HealthSense V6C Stacking (+ Global Rule V2) và thuật toán
tầm soát AFib thương mại đã công bố của Wiesel–Microlife trên CÙNG các tập TEST khoá.

Cơ sở khoa học của baseline Wiesel–Microlife:
- Wiesel J, et al. (Am J Cardiol 2004; Am J Hypertens 2009; Am J Cardiol 2014; US Patent 7,020,514):
  1. Lấy 10 khoảng nhịp gần nhất (last 10 beat-to-beat / IBI intervals).
  2. Loại bỏ các khoảng nhịp lệch >= 25% so với trung bình 10 nhịp (lọc ngoại tâm thu đơn lẻ).
  3. Tính Irregularity Index: II = SD / Mean trên các khoảng nhịp còn lại.
  4. Ngưỡng dương tính 1 lần đo: II > 0.06.
  5. Quy tắc chuỗi đo MAM (Microlife Average Mode — 3 lần liên tiếp):
     - MAM 2/3: >= 2 trên 3 cửa sổ liên tiếp dương tính (ưu tiên độ nhạy).
     - MAM 3/3: cả 3 trên 3 cửa sổ liên tiếp dương tính (ưu tiên độ đặc hiệu).

Hai mức đánh giá minh bạch theo dữ liệu sẵn có:
- Mức 1 (Chính xác nguyên bản từ PPG thô — DeepBeat TEST 1.363 cửa sổ, 7 người & DEV 4.026 cửa sổ):
  Trích chuỗi NN trực tiếp từ sóng PPG thô bằng đúng bộ dò đỉnh `extract_nn_series` của HealthSense,
  rồi chạy nguyên bản Wiesel–Microlife (10 nhịp, lọc ±25%, II > 0.06) + bản toàn cửa sổ (lọc ±25%)
  + bản CV toàn cửa sổ chưa cắt (CV > 0.06) để đối chiếu độ tương đương.
- Mức 2 (Toàn bộ 3 tập TEST khoá: DeepBeat 1.363, PulseWatch 30.158, Liu 920 cửa sổ + nhóm
  nhiễu loạn nhịp không phải AFib như PAC/PVC/SVT):
  So sánh V6C Stacking (P >= 0.50, 0.80, 0.90) và Global Rule V2 với quy tắc ngưỡng thương mại
  Wiesel–Microlife (CV > 0.06 ở mức cửa sổ và MAM 2/3, MAM 3/3 ở mức bệnh nhân trên cùng verified streams).

Khoảng tin cậy 95%: subject-cluster bootstrap (5.000 lần theo subject_id), khớp đúng giao thức
của 4_paper/analyses/supp_window_threshold_metrics_test.py.

Chạy từ gốc repo HealthSense-MachineLearning-Lab:
  PYTHONPATH=. python 4_paper/analyses/supp_microlife_wiesel_benchmark.py
"""

from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from healthsense_core.signal_processing import extract_nn_series

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = ROOT.parent
ART = ROOT / "3_evaluation/results"
OUT = ROOT / "4_paper/results"
OUT.mkdir(parents=True, exist_ok=True)

DEEPBEAT_X_PATH = WORKSPACE_ROOT / "Data/deepbeat-cnn/deepbeat_devtest_X.npy"
DEEPBEAT_META_PATH = WORKSPACE_ROOT / "Data/deepbeat-cnn/deepbeat_devtest_meta.csv"

RULE_V2 = json.loads((ART / "FROZEN_GLOBAL_RULE_V2.json").read_text(encoding="utf-8"))
WIESEL_THRESHOLD = 0.06
WIESEL_OUTLIER_FRAC = 0.25
WIESEL_N_BEATS = 10

N_BOOT = 5000
SEED = 20261215


# ---------------------------------------------------------------------------
# Thuật toán Wiesel–Microlife trên chuỗi khoảng nhịp NN (ms)
# ---------------------------------------------------------------------------
def wiesel_irregularity_index(
    nn_ms: np.ndarray,
    last_n: int | None = WIESEL_N_BEATS,
    outlier_frac: float = WIESEL_OUTLIER_FRAC,
) -> float:
    """Tính Irregularity Index (SD / Mean) theo thuật toán Wiesel–Microlife.

    - Nếu `last_n` là 10: lấy 10 khoảng nhịp cuối cùng (đúng mô tả Wiesel et al.).
    - Loại các nhịp có |nn - mean| / mean >= outlier_frac (mặc định 0.25).
    - Trả về SD(ddof=1) / Mean trên các nhịp còn lại (NaN nếu còn < 2 nhịp).
    """
    nn = np.asarray(nn_ms, dtype=float)
    if len(nn) < 2:
        return float("nan")
    seg = nn[-last_n:] if (last_n is not None and len(nn) >= last_n) else nn
    mu0 = float(np.mean(seg))
    if mu0 <= 0 or not np.isfinite(mu0):
        return float("nan")
    kept = seg[np.abs(seg - mu0) / mu0 < outlier_frac]
    if len(kept) < 2:
        return float("nan")
    mu = float(np.mean(kept))
    if mu <= 0:
        return float("nan")
    sd = float(np.std(kept, ddof=1))
    return sd / mu


# ---------------------------------------------------------------------------
# Chỉ số hiệu năng & subject-cluster bootstrap 95% CI
# ---------------------------------------------------------------------------
def confusion_metrics(tp: float, fn: float, tn: float, fp: float) -> dict[str, float]:
    sens = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    ppv = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    npv = tn / (tn + fn) if (tn + fn) > 0 else float("nan")
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else float("nan")
    bacc = 0.5 * (sens + spec) if (np.isfinite(sens) and np.isfinite(spec)) else float("nan")
    return {
        "Sensitivity": float(sens),
        "Specificity": float(spec),
        "PPV": float(ppv),
        "NPV": float(npv),
        "F1": float(f1),
        "Balanced_Acc": float(bacc),
    }


def window_bootstrap_summary(
    y: np.ndarray,
    pred: np.ndarray,
    score: np.ndarray,
    subject_ids: np.ndarray,
    rng: np.random.Generator,
) -> dict:
    """Tính đầy đủ chỉ số cửa sổ + 95% CI bootstrap theo cụm subject_id."""
    valid = np.isfinite(score)
    y = y[valid].astype(int)
    pred = pred[valid].astype(bool)
    score = score[valid].astype(float)
    subj = subject_ids[valid].astype(str)

    subjects, codes = np.unique(subj, return_inverse=True)
    n_subj = len(subjects)
    draws = rng.integers(0, n_subj, size=(N_BOOT, n_subj))
    weight = np.stack([np.bincount(r, minlength=n_subj) for r in draws]).astype(float)

    pos_s = np.bincount(codes, weights=(y == 1), minlength=n_subj)
    neg_s = np.bincount(codes, weights=(y == 0), minlength=n_subj)
    both = ((weight @ pos_s) > 0) & ((weight @ neg_s) > 0)

    tp_s = np.bincount(codes, weights=(pred & (y == 1)), minlength=n_subj)
    fn_s = np.bincount(codes, weights=(~pred & (y == 1)), minlength=n_subj)
    tn_s = np.bincount(codes, weights=(~pred & (y == 0)), minlength=n_subj)
    fp_s = np.bincount(codes, weights=(pred & (y == 0)), minlength=n_subj)

    tp, fn, tn, fp = float(tp_s.sum()), float(fn_s.sum()), float(tn_s.sum()), float(fp_s.sum())
    pt = confusion_metrics(tp, fn, tn, fp)

    btp = weight[both] @ tp_s
    bfn = weight[both] @ fn_s
    btn = weight[both] @ tn_s
    bfp = weight[both] @ fp_s

    with np.errstate(divide="ignore", invalid="ignore"):
        boot_map = {
            "Sensitivity": np.where(btp + bfn > 0, btp / (btp + bfn), np.nan),
            "Specificity": np.where(btn + bfp > 0, btn / (btn + bfp), np.nan),
            "PPV": np.where(btp + bfp > 0, btp / (btp + bfp), np.nan),
            "NPV": np.where(btn + bfn > 0, btn / (btn + bfn), np.nan),
            "F1": np.where(2 * btp + bfp + bfn > 0, (2 * btp) / (2 * btp + bfp + bfn), np.nan),
        }
        boot_map["Balanced_Acc"] = 0.5 * (boot_map["Sensitivity"] + boot_map["Specificity"])

    auroc = float(roc_auc_score(y, score)) if (y.min() < y.max()) else float("nan")
    pr_auc = float(average_precision_score(y, score)) if (y.min() < y.max()) else float("nan")

    out = {
        "n_windows": int(len(y)),
        "n_af_windows": int((y == 1).sum()),
        "n_non_af_windows": int((y == 0).sum()),
        "n_participants": int(n_subj),
        "TP": int(tp),
        "FN": int(fn),
        "TN": int(tn),
        "FP": int(fp),
        "AUROC": auroc,
        "PR_AUC": pr_auc,
    }
    for k, v in pt.items():
        arr = boot_map[k]
        arr = arr[np.isfinite(arr)]
        out[k] = v
        out[f"{k}_CI95_low"] = float(np.quantile(arr, 0.025)) if len(arr) else float("nan")
        out[f"{k}_CI95_high"] = float(np.quantile(arr, 0.975)) if len(arr) else float("nan")
    return out


# ---------------------------------------------------------------------------
# Quy tắc mức bệnh nhân (Subject-level): MAM 2/3, MAM 3/3 vs Global Rule V2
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


def has_k_of_m_window(values: np.ndarray, k: int, m: int) -> bool:
    """True nếu tồn tại m cửa sổ liên tiếp trong stream có >= k cửa sổ dương tính."""
    arr = np.asarray(values, dtype=int)
    if len(arr) < m:
        return int(arr.sum()) >= k
    csum = np.cumsum(np.insert(arr, 0, 0))
    window_sums = csum[m:] - csum[:-m]
    return bool(np.any(window_sums >= k))


def evaluate_subject_level_rules(df: pd.DataFrame, flag_col: str, method_name: str, dataset: str) -> list[dict]:
    """Đánh giá mức bệnh nhân trên cùng verified streams cho 3 biến thể Microlife:
    - Single-window (bất kỳ cửa sổ nào dương tính)
    - MAM 2/3 (>= 2/3 cửa sổ liên tiếp dương tính)
    - MAM 3/3 (3/3 cửa sổ liên tiếp dương tính)
    """
    per_subj = []
    for sid, sdf in df.groupby("subject_id", sort=False):
        y_true = int((sdf["label"] == 1).any())
        any_pos = False
        mam_2of3 = False
        mam_3of3 = False
        for _, st in sdf.groupby("stream_id", sort=False):
            st = st.sort_values("order_in_stream")
            flags = st[flag_col].to_numpy(dtype=bool)
            if np.any(flags):
                any_pos = True
            if has_k_of_m_window(flags, k=2, m=3):
                mam_2of3 = True
            if has_k_of_m_window(flags, k=3, m=3):
                mam_3of3 = True
        per_subj.append((sid, y_true, any_pos, mam_2of3, mam_3of3))

    res = []
    for rule_label, idx in [
        (f"{method_name} — Single-window (any >= 1)", 2),
        (f"{method_name} — MAM 2-of-3 sequential", 3),
        (f"{method_name} — MAM 3-of-3 sequential", 4),
    ]:
        tp = sum(1 for r in per_subj if r[1] == 1 and r[idx])
        fn = sum(1 for r in per_subj if r[1] == 1 and not r[idx])
        tn = sum(1 for r in per_subj if r[1] == 0 and not r[idx])
        fp = sum(1 for r in per_subj if r[1] == 0 and r[idx])
        m = confusion_metrics(tp, fn, tn, fp)
        res.append({
            "dataset": dataset,
            "method": rule_label,
            "n_subjects": len(per_subj),
            "TP": tp, "FN": fn, "TN": tn, "FP": fp,
            **m,
            "Accuracy": (tp + tn) / len(per_subj) if per_subj else float("nan"),
        })
    return res


def evaluate_global_rule_v2(df: pd.DataFrame, dataset: str) -> dict:
    bp = RULE_V2["base"]["probability_threshold"]
    bu = RULE_V2["base"]["uncertainty_threshold"]
    bk = RULE_V2["base"]["min_consecutive"]
    rp = RULE_V2["rescue"]["probability_threshold"]
    ru = RULE_V2["rescue"]["uncertainty_threshold"]
    rk = RULE_V2["rescue"]["min_consecutive"]

    tp = fn = tn = fp = 0
    n_subj = 0
    for _, sdf in df.groupby("subject_id", sort=False):
        n_subj += 1
        y_true = int((sdf["label"] == 1).any())
        b_max = r_max = 0
        for _, st in sdf.groupby("stream_id", sort=False):
            st = st.sort_values("order_in_stream")
            bc = (st["meta_probability"] >= bp) & (st["ensemble_std"] <= bu)
            rc = (st["meta_probability"] >= rp) & (st["ensemble_std"] <= ru)
            b_max = max(b_max, longest_true_run(bc.to_numpy()))
            r_max = max(r_max, longest_true_run(rc.to_numpy()))
        pred = (b_max >= bk) or (r_max >= rk)
        if y_true == 1 and pred:
            tp += 1
        elif y_true == 1 and not pred:
            fn += 1
        elif y_true == 0 and not pred:
            tn += 1
        else:
            fp += 1
    m = confusion_metrics(tp, fn, tn, fp)
    return {
        "dataset": dataset,
        "method": "HealthSense V6C + Global Rule V2 (locked)",
        "n_subjects": n_subj,
        "TP": tp, "FN": fn, "TN": tn, "FP": fp,
        **m,
        "Accuracy": (tp + tn) / n_subj if n_subj else float("nan"),
    }


def main() -> None:
    rng = np.random.default_rng(SEED)
    window_rows: list[dict] = []
    subject_rows: list[dict] = []
    arrhythmia_rows: list[dict] = []
    sanity_checks: dict = {}

    # =======================================================================
    # 1. DeepBeat DEV & TEST — CHÍNH XÁC NGUYÊN BẢN TỪ SÓNG PPG THÔ (32 Hz)
    # =======================================================================
    X_db = np.load(DEEPBEAT_X_PATH, mmap_mode="r")
    meta_db = pd.read_csv(DEEPBEAT_META_PATH)
    assert len(X_db) == len(meta_db), "Mismatch between deepbeat_devtest_X.npy and meta CSV"

    ii_10 = np.full(len(meta_db), np.nan, dtype=float)
    ii_all = np.full(len(meta_db), np.nan, dtype=float)
    cv_raw = np.full(len(meta_db), np.nan, dtype=float)
    n_nn_arr = np.zeros(len(meta_db), dtype=int)

    for i in range(len(meta_db)):
        sig = np.asarray(X_db[i, :, 0], dtype=float)
        nn_ms, _ = extract_nn_series(sig, fs=32.0)
        n_nn_arr[i] = len(nn_ms)
        if len(nn_ms) >= 2:
            cv_raw[i] = float(np.std(nn_ms, ddof=1) / np.mean(nn_ms))
        ii_10[i] = wiesel_irregularity_index(nn_ms, last_n=WIESEL_N_BEATS, outlier_frac=WIESEL_OUTLIER_FRAC)
        ii_all[i] = wiesel_irregularity_index(nn_ms, last_n=None, outlier_frac=WIESEL_OUTLIER_FRAC)

    meta_db["wiesel_ii_10beat"] = ii_10
    meta_db["wiesel_ii_fullwin"] = ii_all
    meta_db["cv_recomputed"] = cv_raw
    meta_db["n_nn_recomputed"] = n_nn_arr

    # Sanity check: đối chiếu CV trích lại từ PPG thô với bảng deepbeat_test_independent_v6_14f.csv
    db_test_vs = pd.read_csv(ART / "deepbeat_test_verified_streams.csv", low_memory=False)
    db_test_feat = pd.read_csv(ROOT / "1_prepare_data/data/features/v6/deepbeat_test_independent_v6_14f.csv", low_memory=False)
    db_test = db_test_vs.merge(
        db_test_feat[["global_index", "CV", "RMSSD", "SDNN", "Mean_NN"]],
        on="global_index", how="left", validate="one_to_one",
    )
    meta_test = meta_db[meta_db["split"] == "TEST"].reset_index(drop=True)
    assert len(meta_test) == len(db_test)
    assert np.all(meta_test["label"].to_numpy() == db_test["label"].to_numpy())
    assert float(np.max(np.abs(meta_test["meta_probability"].to_numpy() - db_test["meta_probability"].to_numpy()))) < 1e-12

    db_test["wiesel_ii_10beat"] = meta_test["wiesel_ii_10beat"].to_numpy()
    db_test["wiesel_ii_fullwin"] = meta_test["wiesel_ii_fullwin"].to_numpy()
    db_test["cv_recomputed"] = meta_test["cv_recomputed"].to_numpy()

    cv_max_diff = float(np.nanmax(np.abs(db_test["cv_recomputed"] - db_test["CV"])))
    cv_mean_diff = float(np.nanmean(np.abs(db_test["cv_recomputed"] - db_test["CV"])))
    sanity_checks["deepbeat_test_cv_recomputed_vs_csv_max_abs_diff"] = cv_max_diff
    sanity_checks["deepbeat_test_cv_recomputed_vs_csv_mean_abs_diff"] = cv_mean_diff
    sanity_checks["deepbeat_test_wiesel_10beat_valid_windows"] = int(np.isfinite(db_test["wiesel_ii_10beat"]).sum())

    # Đánh giá cửa sổ trên DeepBeat TEST & DEV
    for split_name, df_eval in [("deepbeat_TEST", db_test), ("deepbeat_DEV", meta_db[meta_db["split"] == "DEV"].reset_index(drop=True))]:
        y = df_eval["label"].to_numpy(dtype=int)
        sids = df_eval["subject_id"].astype(str).to_numpy()
        p = df_eval["meta_probability"].to_numpy(dtype=float)

        specs = [
            ("Wiesel–Microlife Exact (10-beat, ±25%, II > 0.06)",
             df_eval["wiesel_ii_10beat"].to_numpy() > WIESEL_THRESHOLD,
             df_eval["wiesel_ii_10beat"].to_numpy()),
            ("Wiesel–Microlife Full-window (all-beat, ±25%, II > 0.06)",
             df_eval["wiesel_ii_fullwin"].to_numpy() > WIESEL_THRESHOLD,
             df_eval["wiesel_ii_fullwin"].to_numpy()),
            ("Microlife CV-proxy (unfiltered CV > 0.06)",
             (df_eval["CV"].to_numpy() if "CV" in df_eval.columns else df_eval["cv_recomputed"].to_numpy()) > WIESEL_THRESHOLD,
             df_eval["CV"].to_numpy() if "CV" in df_eval.columns else df_eval["cv_recomputed"].to_numpy()),
            ("HealthSense V6C Stacking (P >= 0.50)", p >= 0.50, p),
            ("HealthSense V6C Stacking (P >= 0.80)", p >= 0.80, p),
            ("HealthSense V6C Stacking (P >= 0.90)", p >= 0.90, p),
        ]
        for name, pred, score in specs:
            m = window_bootstrap_summary(y, pred, score, sids, rng)
            window_rows.append({"dataset": split_name, "method": name, **m})

    # Subject-level trên DeepBeat TEST (chính xác 10-beat & CV-proxy vs Global Rule V2)
    db_test["flag_wiesel_10"] = db_test["wiesel_ii_10beat"] > WIESEL_THRESHOLD
    db_test["flag_cv06"] = db_test["CV"] > WIESEL_THRESHOLD
    subject_rows.extend(evaluate_subject_level_rules(db_test, "flag_wiesel_10", "Wiesel–Microlife Exact (10-beat, ±25%, II > 0.06)", "deepbeat_TEST"))
    subject_rows.extend(evaluate_subject_level_rules(db_test, "flag_cv06", "Microlife CV-proxy (CV > 0.06)", "deepbeat_TEST"))
    subject_rows.append(evaluate_global_rule_v2(db_test, "deepbeat_TEST"))

    # =======================================================================
    # 2. PulseWatch TEST (30.158 cửa sổ, 16 người) & Liu TEST (920 cửa sổ, 7 người)
    # =======================================================================
    pw_vs = pd.read_csv(ART / "pulsewatch_test_verified_streams.csv", low_memory=False)
    pw_feat = pd.read_csv(ROOT / "1_prepare_data/data/splits/pulsewatch_test.csv", low_memory=False)
    pw_test = pw_vs.merge(
        pw_feat[["segment", "CV", "RMSSD", "SDNN", "Mean_NN"]],
        on="segment", how="left", validate="one_to_one",
    )
    assert pw_test["CV"].isna().sum() == 0

    liu_vs = pd.read_csv(ART / "liu_test_verified_streams.csv", low_memory=False)
    liu_feat = pd.read_csv(ROOT / "1_prepare_data/data/splits/liu_test.csv", low_memory=False)
    liu_test = liu_vs.merge(
        liu_feat[["subject_id", "idx_0", "idx_1", "idx_2", "CV", "RMSSD", "SDNN", "Mean_NN"]],
        on=["subject_id", "idx_0", "idx_1", "idx_2"], how="left", validate="one_to_one",
    )
    assert liu_test["CV"].isna().sum() == 0

    for ds_name, df_eval in [("pulsewatch_TEST", pw_test), ("liu_TEST", liu_test)]:
        y = df_eval["label"].to_numpy(dtype=int)
        sids = df_eval["subject_id"].astype(str).to_numpy()
        p = df_eval["meta_probability"].to_numpy(dtype=float)
        cv = df_eval["CV"].to_numpy(dtype=float)

        for name, pred, score in [
            ("Microlife CV-proxy (CV > 0.06)", cv > WIESEL_THRESHOLD, cv),
            ("HealthSense V6C Stacking (P >= 0.50)", p >= 0.50, p),
            ("HealthSense V6C Stacking (P >= 0.80)", p >= 0.80, p),
            ("HealthSense V6C Stacking (P >= 0.90)", p >= 0.90, p),
        ]:
            m = window_bootstrap_summary(y, pred, score, sids, rng)
            window_rows.append({"dataset": ds_name, "method": name, **m})

        df_eval["flag_cv06"] = df_eval["CV"] > WIESEL_THRESHOLD
        subject_rows.extend(evaluate_subject_level_rules(df_eval, "flag_cv06", "Microlife CV-proxy (CV > 0.06)", ds_name))
        subject_rows.append(evaluate_global_rule_v2(df_eval, ds_name))

    # =======================================================================
    # 3. Stress-test trên Non-AF Arrhythmias (PAC/PVC/SVT) — False Positive Rate
    # =======================================================================
    # PulseWatch TEST theo class_name (NSR vs PAC_PVC)
    for cls in ["NSR", "PAC_PVC"]:
        sub = pw_test[pw_test["class_name"] == cls]
        n = len(sub)
        arrhythmia_rows.append({
            "dataset": "pulsewatch_TEST",
            "rhythm_group": cls,
            "n_windows": n,
            "Microlife_CV_gt_0.06_FP": int((sub["CV"] > WIESEL_THRESHOLD).sum()),
            "Microlife_CV_gt_0.06_FPR": float((sub["CV"] > WIESEL_THRESHOLD).mean()),
            "V6C_P_ge_0.50_FP": int((sub["meta_probability"] >= 0.50).sum()),
            "V6C_P_ge_0.50_FPR": float((sub["meta_probability"] >= 0.50).mean()),
            "V6C_P_ge_0.80_FP": int((sub["meta_probability"] >= 0.80).sum()),
            "V6C_P_ge_0.80_FPR": float((sub["meta_probability"] >= 0.80).mean()),
            "V6C_P_ge_0.90_FP": int((sub["meta_probability"] >= 0.90).sum()),
            "V6C_P_ge_0.90_FPR": float((sub["meta_probability"] >= 0.90).mean()),
        })

    # Liu TEST theo từng nhóm loạn nhịp không phải AFib
    for r_name in ["SR", "SVT", "PAC", "PVC", "VT"]:
        sub = liu_test[liu_test["rhythm"] == r_name]
        if len(sub) == 0:
            continue
        arrhythmia_rows.append({
            "dataset": "liu_TEST",
            "rhythm_group": r_name,
            "n_windows": len(sub),
            "Microlife_CV_gt_0.06_FP": int((sub["CV"] > WIESEL_THRESHOLD).sum()),
            "Microlife_CV_gt_0.06_FPR": float((sub["CV"] > WIESEL_THRESHOLD).mean()),
            "V6C_P_ge_0.50_FP": int((sub["meta_probability"] >= 0.50).sum()),
            "V6C_P_ge_0.50_FPR": float((sub["meta_probability"] >= 0.50).mean()),
            "V6C_P_ge_0.80_FP": int((sub["meta_probability"] >= 0.80).sum()),
            "V6C_P_ge_0.80_FPR": float((sub["meta_probability"] >= 0.80).mean()),
            "V6C_P_ge_0.90_FP": int((sub["meta_probability"] >= 0.90).sum()),
            "V6C_P_ge_0.90_FPR": float((sub["meta_probability"] >= 0.90).mean()),
        })

    # Lưu kết quả
    df_win = pd.DataFrame(window_rows)
    df_subj = pd.DataFrame(subject_rows)
    df_arr = pd.DataFrame(arrhythmia_rows)

    df_win.to_csv(OUT / "microlife_wiesel_benchmark_window.csv", index=False, lineterminator="\n")
    df_subj.to_csv(OUT / "microlife_wiesel_benchmark_subject.csv", index=False, lineterminator="\n")
    df_arr.to_csv(OUT / "microlife_wiesel_benchmark_non_af_fpr.csv", index=False, lineterminator="\n")

    info = {
        "script": "4_paper/analyses/supp_microlife_wiesel_benchmark.py",
        "wiesel_threshold": WIESEL_THRESHOLD,
        "wiesel_outlier_frac": WIESEL_OUTLIER_FRAC,
        "wiesel_n_beats": WIESEL_N_BEATS,
        "n_boot": N_BOOT,
        "seed": SEED,
        "sanity_checks": sanity_checks,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    (OUT / "microlife_wiesel_benchmark_run_info.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print("=== SANITY CHECKS ===")
    print(json.dumps(sanity_checks, indent=2))

    print("\n=== WINDOW-LEVEL BENCHMARK (TEST & DEEPBEAT DEV) ===")
    cols_w = ["dataset", "method", "n_windows", "AUROC", "PR_AUC", "Sensitivity", "Specificity", "PPV", "F1", "Balanced_Acc", "TP", "FN", "TN", "FP"]
    print(df_win[cols_w].round(4).to_string(index=False))

    print("\n=== SUBJECT-LEVEL BENCHMARK (TEST) ===")
    cols_s = ["dataset", "method", "n_subjects", "TP", "FN", "TN", "FP", "Sensitivity", "Specificity", "PPV", "F1", "Accuracy"]
    print(df_subj[cols_s].round(4).to_string(index=False))

    print("\n=== NON-AF ARRHYTHMIA FALSE POSITIVE RATE (FPR) ===")
    print(df_arr.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
