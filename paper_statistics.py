"""Lesion-level analyses of manually verified, aligned study workbooks."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score


def count_right(excel_path, output_path, sheet_name=0, patient_col="ID",
                n_bootstrap=10000, random_state=20261105):
    """Lesion accuracy with patient-cluster percentile bootstrap Overall CI.

    Each draw samples patients with replacement and retains all their lesions.
    Missing predictions count as incorrect; rows without a reference are excluded.
    Pass output_path=None to calculate without writing an Excel workbook.
    """
    # =========================
    # 1. 读取 Excel 表格
    # =========================
    df = pd.read_excel(excel_path, sheet_name=sheet_name)

    # =========================
    # 2. 基本列名设置（按你的表改）
    # =========================
    GT_COL = "专家重评结果"  # ground truth

    MODEL_COLS = [
        "Original Report",
        "LLM_only_noRules-Gemini 3 Pro", "LLM_only-Gemini 3 Pro", "Hybrid-Gemini 3 Pro",
        "LLM_only_noRules-Gemini 3.6 Flash", "LLM_only-Gemini 3.6 Flash", "Hybrid-Gemini 3.6 Flash",
        "LLM_only_noRules-Grok 4.5", "LLM_only-Grok 4.5", "Hybrid-Grok 4.5",
        "LLM_only_noRules-Qwen3.7-Max", "LLM_only-Qwen3.7-Max", "Hybrid-Qwen3.7-Max",
        "LLM_only_noRules-DeepSeek-V4-Pro", "LLM_only-DeepSeek-V4-Pro", "Hybrid-DeepSeek-V4-Pro",
        "LLM_only_noRules-Claude Fable 5", "LLM_only-Claude Fable 5", "Hybrid-Claude Fable 5",
        "LLM_only_noRules-GPT-5.6 Sol", "LLM_only-GPT-5.6 Sol", "Hybrid-GPT-5.6 Sol",
        "LLM_only_noRules-GPT-5.5", "LLM_only-GPT-5.5", "Hybrid-GPT-5.5",
    ]
    use_cols = [patient_col, GT_COL] + MODEL_COLS
    df = df[use_cols].copy()
    df = df.loc[df[GT_COL].notna()].copy()
    df[GT_COL] = pd.to_numeric(df[GT_COL], errors="raise")
    if df.empty or not df[GT_COL].isin([2, 3, 4, 5]).all():
        raise ValueError("Expected nonempty test data with reference categories 2–5")
    if df[patient_col].isna().any() or df[patient_col].astype(str).str.strip().eq("").any():
        raise ValueError("Every lesion must have a patient ID for cluster bootstrap")
    for model in MODEL_COLS:
        df[model] = pd.to_numeric(df[model], errors="raise")
    if not isinstance(n_bootstrap, (int, np.integer)) or n_bootstrap < 1000:
        raise ValueError("n_bootstrap must be an integer >= 1000")
    cluster_codes, patients = pd.factorize(df[patient_col], sort=False)
    if len(patients) < 2:
        raise ValueError("At least two patients are required")

    per_class_acc = {}
    per_class_tp = {}
    per_class_n = {}
    overall_acc = {}
    overall_correct = {}
    ALL_CLASSES = [2, 3, 4, 5]

    for model in MODEL_COLS:

        # ---- 总体 ----
        correct_mask = df[model] == df[GT_COL]
        overall_correct[model] = correct_mask.sum()
        overall_acc[model] = correct_mask.mean()

        # ---- 各类别 ----
        tp = {}
        n = {}
        acc = {}

        for k in ALL_CLASSES:
            gt_k = df[GT_COL] == k
            tp_k = ((df[model] == k) & gt_k).sum()
            n_k = gt_k.sum()

            tp[k] = tp_k
            n[k] = n_k
            acc[k] = tp_k / n_k if n_k > 0 else None

        per_class_tp[model] = tp
        per_class_n[model] = n
        per_class_acc[model] = acc

    # =========================
    # 5. 整理成表
    # =========================
    acc_df = pd.DataFrame(per_class_acc).sort_index()
    tp_df = pd.DataFrame(per_class_tp).sort_index()
    n_df = pd.DataFrame(per_class_n).sort_index()

    acc_df = (acc_df * 100).round(1)

    # Shared patient resamples preserve pairing across all models/strategies.
    cluster_sizes = np.bincount(cluster_codes)
    correct = df[MODEL_COLS].eq(df[GT_COL], axis=0).fillna(False).to_numpy(dtype=int)
    cluster_correct = np.zeros((len(patients), len(MODEL_COLS)), dtype=int)
    np.add.at(cluster_correct, cluster_codes, correct)
    rng = np.random.default_rng(random_state)
    bootstrap_acc = np.empty((n_bootstrap, len(MODEL_COLS)))
    for start in range(0, n_bootstrap, 250):
        stop = min(start + 250, n_bootstrap)
        draws = rng.integers(0, len(patients), size=(stop-start, len(patients)))
        bootstrap_acc[start:stop] = (cluster_correct[draws].sum(axis=1)
                                    / cluster_sizes[draws].sum(axis=1)[:, None])
    lower, upper = np.quantile(bootstrap_acc, [0.025, 0.975], axis=0)
    if np.any(correct.sum(axis=0) == 0) or np.any(correct.sum(axis=0) == len(df)):
        import warnings
        warnings.warn("Boundary accuracy detected: percentile bootstrap CI can be degenerate")
    overall_df = pd.DataFrame({
        "Overall Accuracy (%)": (pd.Series(overall_acc) * 100).round(1),
        "95% CI Lower (%)": lower * 100,
        "95% CI Upper (%)": upper * 100,
        "Correct Cases": pd.Series(overall_correct),
        "Total Cases": len(df),
        "Patients": len(patients),
        "Bootstrap replicates": n_bootstrap,
        "Random seed": random_state,
    })
    overall_df["Overall (95% CI)"] = [
        f"{overall_acc[m]*100:.1f} ({lo*100:.1f}–{hi*100:.1f})"
        for m, lo, hi in zip(MODEL_COLS, lower, upper)
    ]

    # =========================
    # 6. 打印结果
    # =========================
    print("\n=== Per-class Accuracy (%) ===")
    print(acc_df)

    print("\n=== Per-class Correct Cases (TP) ===")
    print(tp_df)

    print("\n=== Per-class Total Cases (Support) ===")
    print(n_df)

    print("\n=== Overall Performance ===")
    print(overall_df)

    # =========================
    # 7. 保存（论文友好）
    # =========================
    if output_path is not None:
        category_intervals = []
        for category in ALL_CLASSES:
            mask = df[GT_COL].eq(category).to_numpy()
            if not mask.any():
                continue
            sizes = np.bincount(cluster_codes[mask], minlength=len(patients))
            hits = np.zeros_like(cluster_correct)
            np.add.at(hits, cluster_codes[mask], correct[mask])
            # Reuse the overall patient draws, retaining category-specific denominators.
            category_rng = np.random.default_rng(random_state)
            estimates = []
            for start in range(0, n_bootstrap, 250):
                draws = category_rng.integers(len(patients), size=(min(250, n_bootstrap-start), len(patients)))
                denominators = sizes[draws].sum(axis=1)
                defined = denominators > 0
                estimates.append(hits[draws[defined]].sum(axis=1) / denominators[defined, None])
            lo, hi = np.quantile(np.concatenate(estimates), [.025, .975], axis=0)
            category_intervals.append(pd.DataFrame({
                "Reference category": category, "Model": MODEL_COLS, "Lesions": int(mask.sum()),
                "Accuracy (%)": correct[mask].mean(axis=0)*100,
                "95% CI lower (%)": lo*100, "95% CI upper (%)": hi*100}))
        with pd.ExcelWriter(output_path) as writer:
            acc_df.to_excel(writer, sheet_name="Per-class Accuracy (%)")
            tp_df.to_excel(writer, sheet_name="Per-class TP")
            n_df.to_excel(writer, sheet_name="Per-class Support")
            overall_df.to_excel(writer, sheet_name="Overall Accuracy")
            pd.concat(category_intervals).to_excel(writer, sheet_name="Category accuracy CI", index=False)
    return acc_df, overall_df


def compare_strategies_clustered(excel_path, sheet_name="all-result", patient_col="ID"):
    """Nine paired comparisons x five endpoints; Holm correction across all 45.

    Exact two-sided patient-block permutation test: swap the two methods for
    ALL lesions of each patient together. Under the null, method labels must
    be exchangeable within each patient. The statistic is lesion accuracy
    difference. Integer dynamic programming enumerates the sign-sum
    distribution exactly (not Monte Carlo). This is not ordinary McNemar.
    Blank/0/6 predictions count as incorrect; reference categories define strata.
    """
    from collections import Counter
    from statsmodels.stats.multitest import multipletests

    df = pd.read_excel(excel_path, sheet_name=sheet_name)
    gt = "专家重评结果"
    df = df.loc[df[gt].notna()].copy()
    df[gt] = pd.to_numeric(df[gt], errors="raise")
    if df.empty or not df[gt].isin([2, 3, 4, 5]).all():
        raise ValueError("Expected reference categories 2–5")
    if df[patient_col].isna().any() or df[patient_col].astype(str).str.strip().eq("").any():
        raise ValueError("Missing patient ID")
    models = ["Claude Fable 5", "DeepSeek-V4-Pro", "Qwen3.7-Max", "Grok 4.5",
              "Gemini 3 Pro", "Gemini 3.6 Flash", "GPT-5.5", "GPT-5.6 Sol"]
    pairs = [(m, "Hybrid-" + m, "LLM_only-" + m) for m in models]
    pairs.append(("Gemini 3.6 Flash", "Hybrid-Gemini 3.6 Flash", "Original Report"))
    records = []
    for model, hybrid, comparator in pairs:
        h = pd.to_numeric(df[hybrid], errors="raise").eq(df[gt]).astype(int)
        c = pd.to_numeric(df[comparator], errors="raise").eq(df[gt]).astype(int)
        for category in [2, 3, 4, 5, None]:
            mask = df[gt].eq(category) if category is not None else pd.Series(True, index=df.index)
            n = int(mask.sum())
            if n == 0:
                raise ValueError("Empty reference stratum")
            delta = (h - c)[mask]
            cluster_delta = delta.groupby(df.loc[mask, patient_col], sort=False).sum()
            weights = [abs(int(v)) for v in cluster_delta if v != 0]
            distribution = Counter({0: 1})
            for weight in weights:
                updated = Counter()
                for total, count in distribution.items():
                    updated[total + weight] += count
                    updated[total - weight] += count
                distribution = updated
            observed = abs(int(delta.sum()))
            p = sum(count for total, count in distribution.items()
                    if abs(total) >= observed) / (2 ** len(weights))
            records.append({"Model": model.replace("Gemini 3 Pro", "Gemini 3.1 Pro"),
                            "Comparison": "Hybrid vs Original report" if comparator == "Original Report" else "Hybrid vs Rule-informed end-to-end",
                            "Endpoint": "Overall" if category is None else f"O-RADS {category}",
                            "Lesions": n, "Patients": len(cluster_delta),
                            "Hybrid correct": int(h[mask].sum()), "Comparator correct": int(c[mask].sum()),
                            "Accuracy difference (pp)": 100 * float(delta.sum()) / n,
                            "Unadjusted P": p})
    result = pd.DataFrame(records)
    result["Holm-adjusted P"] = multipletests(result["Unadjusted P"], method="holm")[1]
    return result


def feature_extracted_performance(excel_path, sheet_name, patient_col="ID",
                                  n_bootstrap=10000, random_state=20261106):
    """17-descriptor exact accuracy; binary positive F1 and exact-match accuracy for ordinal descriptors.

    Patient-block bootstrap retains all lesions. Blank cells follow the existing
    spreadsheet encoding (blank=0); invalid nonnumeric values raise an error.
    Overall accuracy includes 17 descriptors; pooled P/R/F1 use 15 binary ones.
    Undefined binary bootstrap F1 draws are excluded and their count is reported.
    """
    df = pd.read_excel(excel_path, sheet_name=sheet_name)
    binary = ["生理性囊肿", "出血性囊肿", "畸胎瘤", "巧克力囊肿", "卵巢旁囊肿",
              "腹膜包裹囊肿", "输卵管积水", "单房囊性", "双房囊性", "多房囊性",
              "有实性成分", "实性病变", "不规则", "阴影", "腹水、腹膜结节"]
    ordinal = ["乳头状突起的个数", "彩色多普勒血流评分"]
    attrs = binary + ordinal
    if df[patient_col].isna().any():
        raise ValueError("Missing patient IDs")
    codes, ids = pd.factorize(df[patient_col], sort=False)
    if len(ids) < 2 or n_bootstrap < 1000:
        raise ValueError("Need >=2 patients and >=1000 bootstrap replicates")
    rng = np.random.default_rng(random_state)
    draws = rng.integers(0, len(ids), size=(n_bootstrap, len(ids)))
    results, true_binary, pred_binary, all_correct = [], [], [], []

    def evaluate(name, y, pred, macro=False):
        labels = np.union1d(y, pred) if macro else np.array([1])
        counts = []
        for label in labels:
            counts.extend([(y == label) & (pred == label),
                           (y != label) & (pred == label),
                           (y == label) & (pred != label)])
        counts = np.stack(counts, axis=1).astype(int)
        clusters = np.zeros((len(ids), counts.shape[1]), dtype=int)
        np.add.at(clusters, codes, counts)
        def score(c):
            tp, fp, fn = c[..., 0::3], c[..., 1::3], c[..., 2::3]
            den = 2 * tp + fp + fn
            f = np.divide(2*tp, den, out=np.full(tp.shape, 0.0 if macro else np.nan), where=den>0)
            return f.mean(axis=-1)
        boot = np.empty(n_bootstrap)
        for start in range(0, n_bootstrap, 250):
            stop = min(start+250, n_bootstrap)
            boot[start:stop] = score(clusters[draws[start:stop]].sum(axis=1))
        valid = boot[np.isfinite(boot)]
        low, high = np.quantile(valid, [.025, .975]) if len(valid) else (np.nan, np.nan)
        c = counts.sum(axis=0)
        tp, fp, fn = c[:3]
        results.append({"属性": name, "样本数": len(y),
                        "Positive n": int((y==1).sum()) if not macro else np.nan,
                        "Accuracy": float((y==pred).mean()),
                        "Recall": tp/(tp+fn) if not macro and tp+fn else np.nan,
                        "Precision": tp/(tp+fp) if not macro and tp+fp else np.nan,
                        "F1": float(score(c)), "F1 CI lower": low, "F1 CI upper": high,
                        "F1 type": "macro" if macro else "positive binary",
                        "Undefined bootstrap draws": n_bootstrap-len(valid),
                        "Degenerate CI": bool(np.isfinite(low) and low==high)})
    for attr in attrs:
        y = pd.to_numeric(df[attr+"_x"].replace(r"^\s*$", np.nan, regex=True), errors="raise").fillna(0).to_numpy()
        pred = pd.to_numeric(df[attr+"_y"].replace(r"^\s*$", np.nan, regex=True), errors="raise").fillna(0).to_numpy()
        if attr in binary and (not np.isin(y,[0,1]).all() or not np.isin(pred,[0,1]).all()):
            raise ValueError("Nonbinary coding: " + attr)
        if attr in ordinal:
            results.append({"属性": attr, "样本数": len(y), "Accuracy": float((y==pred).mean())})
        else:
            evaluate(attr, y, pred)
        all_correct.append(y==pred)
        if attr in binary:
            true_binary.append(y); pred_binary.append(pred)
    # Flatten within lesion; expand patient codes consistently for pooled binary F1.
    old_codes = codes
    codes = np.repeat(codes, len(binary))
    evaluate("Overall", np.stack(true_binary,axis=1).ravel(), np.stack(pred_binary,axis=1).ravel())
    codes = old_codes
    results[-1]["Accuracy"] = float(np.stack(all_correct).mean())
    results[-1]["样本数"] = len(df)*len(attrs)
    results[-1]["F1 type"] = "pooled 15 binary descriptors"
    return pd.DataFrame(results)


KAPPA_CATEGORIES = np.arange(1, 6)


def _valid_category_pairs(y_true, y_pred):
    """Select paired reference and predicted O-RADS assignments in categories 1–5."""
    truth = pd.to_numeric(pd.Series(y_true), errors='raise').to_numpy(dtype=float)
    pred = pd.to_numeric(pd.Series(y_pred).replace(r'^\s*$', np.nan, regex=True), errors='raise').to_numpy(dtype=float)
    if len(truth) != len(pred) or not np.isin(truth, KAPPA_CATEGORIES).all():
        raise ValueError('Reference categories must be 1-5 and paired with predictions.')
    if not (np.isnan(pred) | np.isin(pred, [0, 1, 2, 3, 4, 5, 6])).all():
        raise ValueError('Unexpected prediction code; verify before calculating kappa.')
    return truth, pred, np.isin(pred, KAPPA_CATEGORIES)


def get_kappa_ci(y_true, y_pred, n_bootstraps=10000, patient_ids=None, random_state=20261106):
    """Percentile quadratic-kappa CI; patients are sampled jointly when supplied.

    Each replicate uses paired O-RADS assignments in categories 1–5.
    Fixed category labels preserve numerical distances even if a category is absent.
    """
    truth, pred, valid = _valid_category_pairs(y_true, y_pred)
    ids = np.arange(len(truth)) if patient_ids is None else np.asarray(patient_ids)
    if len(ids) != len(truth) or pd.isna(ids).any():
        raise ValueError('Every lesion requires a patient ID.')
    codes, patients = pd.factorize(ids, sort=False)
    counts = np.zeros((len(patients), len(KAPPA_CATEGORIES), len(KAPPA_CATEGORIES)), dtype=int)
    np.add.at(counts, (codes[valid], truth[valid].astype(int)-1, pred[valid].astype(int)-1), 1)
    weights = (KAPPA_CATEGORIES[:, None] - KAPPA_CATEGORIES[None, :]) ** 2
    rng = np.random.default_rng(random_state)
    kappas = []
    for _ in range(n_bootstraps):
        cm = counts[rng.integers(0, len(patients), len(patients))].sum(axis=0)
        n = cm.sum()
        if not n:
            continue
        expected = (weights * np.outer(cm.sum(axis=1), cm.sum(axis=0))).sum() / n
        if expected > 0:
            kappas.append(1 - (weights * cm).sum() / expected)
    if not kappas:
        return np.nan, np.nan
    return tuple(np.percentile(kappas, [2.5, 97.5]))


def weighted_agreement(excel_path, sheet_name='all-result', n_bootstraps=10000):
    """Run-1 quadratic kappa and separately reported non-category outputs."""
    df = pd.read_excel(excel_path, sheet_name=sheet_name)
    df = df.loc[df['专家重评结果'].notna()].copy()
    columns = ['Original Report'] + [prefix + model
        for model in ['Gemini 3.6 Flash', 'GPT-5.6 Sol', 'Grok 4.5']
        for prefix in ['LLM_only_noRules-', 'LLM_only-', 'Hybrid-']]
    results = []
    for col in columns:
        truth, pred, valid = _valid_category_pairs(df['专家重评结果'], df[col])
        kappa = cohen_kappa_score(truth[valid], pred[valid], labels=KAPPA_CATEGORIES, weights='quadratic') if valid.any() else np.nan
        lower, upper = get_kappa_ci(truth, pred, n_bootstraps, df['ID'])
        results.append({'comparison': col, 'kappa': kappa, 'ci_lower': lower, 'ci_upper': upper,
                        'included_n': int(valid.sum()), 'valid_n': int(valid.sum()), 'total_n': len(df),
                        'missing_n': int(np.isnan(pred).sum()),
                        'unclassifiable_code_n': int(np.isin(pred, [0,6]).sum()),
                        'excluded_n': int((~valid).sum())})
    return pd.DataFrame(results)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", choices=["accuracy", "paired", "kappa", "features", "repeatability", "threshold", "patient-max"])
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sheet", help="Worksheet name (default: first worksheet)")
    parser.add_argument("--second-sheet", default="all-result run2", help="Second run for repeatability")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Choose a separate output workbook")
    sheet = args.sheet or 0
    if args.analysis == "accuracy":
        count_right(args.input, args.output, sheet_name=sheet)
        return
    if args.analysis in {"repeatability", "threshold", "patient-max"}:
        from supplementary_statistics import repeatability, cohort_metrics
        if args.analysis == "repeatability":
            result = repeatability(args.input, args.sheet or "all-result run1", args.second_sheet)
        else:
            result = cohort_metrics(args.input, sheet, args.analysis)
        result.to_excel(args.output, index=False)
        return
    analyses = {"paired": compare_strategies_clustered, "kappa": weighted_agreement,
                "features": feature_extracted_performance}
    result = analyses[args.analysis](args.input, sheet_name=sheet)
    result.to_excel(args.output, index=False)


if __name__ == "__main__":
    main()
