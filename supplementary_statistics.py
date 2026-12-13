"""Supplementary Tables S2, S5 and S6 from verified lesion-level workbooks."""
import numpy as np
import pandas as pd

MODELS = ("Claude Fable 5", "DeepSeek-V4-Pro", "Qwen3.7-Max", "Grok 4.5",
          "Gemini 3 Pro", "Gemini 3.6 Flash", "GPT-5.5", "GPT-5.6 Sol")
STRATEGIES = {"LLM_only_noRules": "Implicit-knowledge end-to-end",
              "LLM_only": "Rule-informed end-to-end", "Hybrid": "Feature-based hybrid"}
REFERENCE = "专家重评结果"
KEY = ["ID", "病灶最大直径大小（cm）", "病灶位置"]


def methods(baseline=True):
    if baseline:
        yield "Original Report", "Original report", "Baseline"
    for prefix, strategy in STRATEGIES.items():
        for model in MODELS:
            yield f"{prefix}-{model}", model.replace("Gemini 3 Pro", "Gemini 3.1 Pro"), strategy


def load_run(path, sheet):
    df = pd.read_excel(path, sheet_name=sheet, dtype={"ID": str})
    df["ID"] = df["ID"].str.strip()
    if df.empty or df.ID.isna().any() or df.ID.eq("").any():
        raise ValueError("Each lesion needs a patient ID")
    df[REFERENCE] = pd.to_numeric(df[REFERENCE], errors="raise")
    if not df[REFERENCE].isin([2, 3, 4, 5]).all():
        raise ValueError("Expected reference categories 2–5")
    return df


def predictions(df, column):
    values = pd.to_numeric(df[column].replace(r"^\s*$", np.nan, regex=True), errors="raise")
    if not values.dropna().isin(range(7)).all():
        raise ValueError(f"Unexpected category in {column}")
    return values


def repeatability(path, sheet_name="all-result run1", second_sheet="all-result run2"):
    def indexed(sheet):
        df = load_run(path, sheet)
        if df[KEY].isna().any().any():
            raise ValueError("Incomplete lesion key")
        return df.set_index(KEY, verify_integrity=True).sort_index()

    first, second = indexed(sheet_name), indexed(second_sheet)
    if not first[REFERENCE].equals(second[REFERENCE]):
        raise ValueError("The runs must contain the same lesions and reference assignments")
    records = []
    for col, model, strategy in methods(False):
        a, b = predictions(first, col), predictions(second, col)
        acc1, acc2 = (100 * p.eq(first[REFERENCE]).mean() for p in (a, b))
        records.append({"Model": model, "Strategy": strategy, "Run 1 accuracy (%)": acc1,
                        "Run 2 accuracy (%)": acc2, "Difference (percentage points)": acc2-acc1,
                        "Identical valid assignments": int((a.between(1, 5) & a.eq(b)).sum())})
    return pd.DataFrame(records)


def ratio_ci(numerator, denominator, draws):
    """Percentile CI from resampled patient totals, omitting undefined ratios."""
    den = denominator[draws].sum(axis=1)
    num = numerator[draws].sum(axis=1)
    defined = den > 0
    if not defined.any():
        return np.nan, np.nan, np.nan
    low, high = np.percentile(100*num[defined]/den[defined], [2.5, 97.5])
    return 100*numerator.sum()/denominator.sum(), low, high


def cohort_metrics(path, sheet_name, analysis, seed=20261106):
    df = load_run(path, sheet_name)
    codes, patients = pd.factorize(df.ID, sort=False)
    draws = np.random.default_rng(seed).integers(len(patients), size=(10000, len(patients)))
    ref = df[REFERENCE]
    reference_max = ref.groupby(codes).max()
    records = []
    for col, model, strategy in methods():
        pred = predictions(df, col)
        valid = pred.between(1, 5)
        row = {"Model": model, "Strategy": strategy}
        if analysis == "threshold":
            row["Missed lesions"] = int(pred.isna().sum())
            row["Unclassifiable (0/6)"] = int(pred.isin([0, 6]).sum())
            for label, group, correct in [("Sensitivity", ref.ge(4), pred.ge(4)),
                                           ("Specificity", ref.lt(4), pred.lt(4))]:
                eligible = valid & group
                den = np.bincount(codes[eligible], minlength=len(patients))
                num = np.bincount(codes[eligible & correct], minlength=len(patients))
                row[label+" (%)"], row[label+" CI lower"], row[label+" CI upper"] = ratio_ci(num, den, draws)
        elif analysis == "patient-max":
            hits = pred.where(valid).groupby(codes).max().eq(reference_max).to_numpy(dtype=int)
            row["Patients correct"], row["Patients total"] = int(hits.sum()), len(hits)
            row["Accuracy (%)"], row["CI lower"], row["CI upper"] = ratio_ci(hits, np.ones_like(hits), draws)
        else:
            raise ValueError(f"Unknown analysis: {analysis}")
        records.append(row)
    return pd.DataFrame(records)
