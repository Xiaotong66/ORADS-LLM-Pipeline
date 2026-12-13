"""Align lesion predictions with reference rows for subsequent manual verification."""
import argparse
from pathlib import Path

import pandas as pd


def match_lesions(reference, predictions, result_column, legacy=False, *, reference_id=None):
    """Return a wide reference table and a category-blinded audit of both inputs.

    Only unique, complete, exact keys are paired. Excel row numbers start at 2.
    """
    if result_column in reference or result_column in ("reference_row", "prediction_row"):
        raise ValueError(f"Result column already exists or is reserved: {result_column}")
    ref = reference.reset_index(drop=True).copy()
    pred = predictions.reset_index(drop=True).rename(columns={
        "Region": "病灶位置", "病灶区域": "病灶位置", "Diameter": "病灶最大直径大小（cm）"})
    if "O-RADS" not in pred and "模型评分" in pred:
        pred = pred.rename(columns={"模型评分": "O-RADS"})
    if pred.columns.has_duplicates or "O-RADS" not in pred:
        raise ValueError("Expected unique prediction columns and an O-RADS column")

    def keys(frame, id_col):
        return pd.DataFrame({
            "report_id": frame[id_col].astype("string").str.strip().replace("", pd.NA),
            "diameter_cm": pd.to_numeric(frame["病灶最大直径大小（cm）"], errors="raise"),
            "病灶位置": frame["病灶位置"].astype("string").str.strip().replace("", pd.NA)})

    pred_id = "ID" if "ID" in pred else "study_id"
    ref_id = reference_id or (pred_id if pred_id in ref else "ID")
    left, right = keys(ref, ref_id), keys(pred, pred_id)
    columns = list(left)
    if len(right) and not set(left.report_id.dropna()).intersection(right.report_id.dropna()):
        raise ValueError("Report IDs do not overlap. Align study_id using the run manifest.")
    left["reference_row"] = left.index + 2
    right["prediction_row"] = right.index + 2

    def unique_keys(frame):
        return frame[columns].notna().all(axis=1) & ~frame.duplicated(columns, keep=False)

    pairs = left[unique_keys(left)].merge(right[unique_keys(right)], on=columns, validate="one_to_one")
    ref[result_column] = (left.reference_row.map(pairs.set_index("reference_row").prediction_row)
                          .map(pd.Series(pred["O-RADS"].values, index=right.prediction_row)))
    audit = pd.concat([
        pairs.assign(status="matched"),
        left[~left.reference_row.isin(pairs.reference_row)].assign(status="reference_requires_review"),
        right[~right.prediction_row.isin(pairs.prediction_row)].assign(status="prediction_requires_review")
    ], ignore_index=True)
    return ref, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "predictions", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--column", required=True, help="New model/strategy column in the aligned table")
    parser.add_argument("--reference-sheet")
    parser.add_argument("--reference-id", help="Reference ID column corresponding to prediction IDs")
    parser.add_argument("--legacy", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.output.resolve() in (args.reference.resolve(), args.predictions.resolve()):
        parser.error("Choose a separate output workbook")
    id_types = {"ID": str, "study_id": str}
    if args.reference_id:
        id_types[args.reference_id] = str
    reference = pd.read_excel(args.reference, sheet_name=args.reference_sheet or 0, dtype=id_types)
    with pd.ExcelFile(args.predictions) as workbook:
        if 'report_errors' in workbook.sheet_names and not workbook.parse('report_errors').empty:
            parser.error('Prediction workbook contains failed reports. Resolve report_errors before lesion matching.')
        predictions = workbook.parse(0, dtype=id_types)
    aligned, audit = match_lesions(reference, predictions, args.column, reference_id=args.reference_id)
    with pd.ExcelWriter(args.output) as out:
        aligned.to_excel(out, sheet_name="all-result", index=False)
        audit.to_excel(out, sheet_name="match_review", index=False)


if __name__ == "__main__":
    main()
