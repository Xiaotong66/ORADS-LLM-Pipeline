# -*- coding: utf-8 -*-
"""
O-RADS US Scoring Algorithm
This script assigns O-RADS categories from extracted ultrasound features.
Unclassifiable inputs use analysis code 0 with status='unclassifiable'. This
internal analysis convention does not establish a technically incomplete scan
(the clinical ACR definition of O-RADS 0).
"""

import pandas as pd
from pathlib import Path


def compute_O_RADS_US(lesion_data):
    """
    Calculates the O-RADS US score (0-5) based on given lesion attributes.

    Input: lesion_data (dict) containing the following keys (case-sensitive):
      - Location (str)                       e.g., "Left adnexa"
      - Size (float)                         Maximum diameter in cm
      - Physiologic (int)                    Physiologic cyst 1/0
      - Hemorrhagic (int)                    Hemorrhagic cyst 1/0
      - Postmenopausal (int or None)         0=premenopausal, 1=postmenopausal,
                                            None=unknown; never inferred from age
      - Dermoid (int)                        Dermoid cyst 1/0
      - Endometrioma (int)                   Endometrioma 1/0
      - Paraovarian (int)                    Paraovarian cyst 1/0
      - PeritonealInclusion (int)            Peritoneal inclusion cyst 1/0
      - Hydrosalpinx (int)                   Hydrosalpinx 1/0
      - Solid_component (int)                Solid component in cyst >=3mm 1/0
      - Solid_lesion (int)                   Solid lesion >=80% 1/0
      - Unilocular (int)                     Unilocular cyst 1/0
      - Bilocular (int)                      Bilocular cyst 1/0
      - Multilocular (int)                   Multilocular cyst 1/0
      - Smooth (int)                         Smooth margins 1/0
      - Irregular (int)                      Irregular margins 1/0
      - Shadowing (int)                      Acoustic shadowing 1/0
      - Papillary_projection (int)           Number of papillary projections (0 if none)
      - ColorScore (int or None)             Color Doppler score (1-4), can be None
      - Ascites_or_PeritNod (int)            Ascites or peritoneal nodularity 1/0

    Output: dict {
      "O-RADS": int (1-5 when assigned; 0 for unclassifiable inputs),
      "status": str ("assigned" or "unclassifiable"),
      "reason": str (Brief explanation of the triggered rule),
      "clinical_review_required": bool,
      "review_note": str,
      "solid_component_for_scoring": int,
      "feature_adjustment_note": str
    }

    Ascites/peritoneal-nodularity precedence (existing implementation):
      Physiologic and classic benign branches return before the combined flag
      is evaluated, including the size-based classic benign category 3 branch.
      The combined flag is evaluated before the remaining morphology branches.
      This is NOT a uniform rule that all otherwise category 1-2 lesions are
      protected from upgrading. The flag cannot determine the cause of ascites
      or distinguish ascites from peritoneal nodules. Positive flags therefore
      require clinical review; for category 1-2 results, consider other etiologies.
      Reference: ACR O-RADS US v2022 Assessment Categories Algorithm (ascites caveat).
    """

    # Extract values with safe defaults
    get = lambda k, d=0: lesion_data.get(k, d)
    Size = lesion_data.get('Size', None)
    if Size is not None and pd.isna(Size):
        Size = None
    Physiologic = int(bool(get('Physiologic', 0)))
    Hemorrhagic = int(bool(get('Hemorrhagic', 0)))
    Dermoid = int(bool(get('Dermoid', 0)))
    Endometrioma = int(bool(get('Endometrioma', 0)))
    Paraovarian = int(bool(get('Paraovarian', 0)))
    PeritonealInclusion = int(bool(get('PeritonealInclusion', 0)))
    Hydrosalpinx = int(bool(get('Hydrosalpinx', 0)))
    Solid_component = int(bool(get('Solid_component', 0)))
    Solid_lesion = int(bool(get('Solid_lesion', 0)))
    Unilocular = int(bool(get('Unilocular', 0)))
    Bilocular = int(bool(get('Bilocular', 0)))
    Multilocular = int(bool(get('Multilocular', 0)))
    Irregular = int(bool(get('Irregular', 0)))
    Shadowing = int(bool(get('Shadowing', 0)))
    pps = int(get('Papillary_projection', 0) or 0)
    # Deterministic descriptor relationship, before conflict checks/classification.
    # Preserve lesion_data and the original feature table for auditability.
    feature_adjustment_note = ""
    if pps > 0 and not Solid_lesion:
        if not Solid_component:
            feature_adjustment_note = (
                "Solid_component changed from 0 to 1 for scoring because "
                "Papillary_projection > 0 and Solid_lesion != 1; original input retained."
            )
        Solid_component = 1
    CS = get('ColorScore', None)  # 1-4 or None
    # Combined input: do not interpret this as etiologically confirmed ascites.
    Ascites = int(bool(get('Ascites_or_PeritNod', 0)))
    postmenopausal = parse_menopausal_status(lesion_data.get('Postmenopausal'))
    menopause_review = bool(Hemorrhagic and postmenopausal != 0)
    # Targeted input-consistency safeguards, not a comprehensive atypical-lesion
    # classifier. Do not assume either the diagnostic flag or morphology is right.
    benign_conflicts = []
    if Endometrioma and Irregular:
        benign_conflicts.append("Endometrioma flag with irregular morphology")
    if Dermoid and Multilocular and Solid_component and CS in (3, 4):
        benign_conflicts.append("Dermoid flag with multilocularity, a solid component and color score 3-4")
    if Hemorrhagic and Solid_lesion and Irregular and CS == 4:
        benign_conflicts.append("Hemorrhagic cyst flag with an irregular solid lesion and color score 4")

    # Helper function to format the return value
    def out(score, reason):
        review_note = ""
        if Ascites:
            if score in (1, 2):
                review_note = (
                    "Category 1-2 returned by the early physiologic/classic benign branch. "
                    "Ascites/peritoneal nodularity requires clinical review: consider other "
                    "etiologies of ascites. This engine has not established the etiology; "
                    "the combined input does not distinguish ascites from peritoneal nodules."
                )
            else:
                review_note = (
                    "Ascites/peritoneal nodularity requires clinical review. Confirm the "
                    "finding and assess other etiologies of ascites; this engine does not "
                    "perform that assessment. The combined input does not distinguish "
                    "ascites from peritoneal nodules."
                )
        if menopause_review:
            review_note = (review_note + " " if review_note else "") + (
                "Hemorrhagic cyst: menopausal status is postmenopausal or unknown. "
                "Automatic categorization is withheld pending clinical review. "
                "Confirm menopausal status and, if postmenopausal, time since menopause. "
                "For late postmenopause (>=5 years), reassess using other lexicon "
                "descriptors; do not automatically upgrade. For early postmenopause, "
                "confirm the diagnosis and apply the applicable ACR guidance. "
                "Code 0 is an internal unclassified analysis code, not a clinical O-RADS 0 diagnosis."
            )
        if benign_conflicts:
            review_note = (review_note + " " if review_note else "") + (
                "Conflicting classic benign lesion and descriptive features: "
                + "; ".join(benign_conflicts) + ". "
                "Automatic categorization is withheld. A clinician must verify the "
                "features and reassess using the applicable descriptors. "
                "Code 0 is an internal unclassified analysis code, not a clinical O-RADS 0 diagnosis."
            )
        return {"O-RADS": int(score), "reason": reason,
                "status": "unclassifiable" if score == 0 else "assigned",
                "clinical_review_required": bool(Ascites or menopause_review or benign_conflicts), "review_note": review_note,
                "solid_component_for_scoring": Solid_component,
                "feature_adjustment_note": feature_adjustment_note}

    # Check conflicts before ANY early benign return. All review notes are retained
    # if menopausal or ascites review is also required.
    if benign_conflicts:
        return out(0, "Conflicting classic benign features: " + "; ".join(benign_conflicts)
                   + "; clinician reassessment required; analysis code 0")

    # Conservative review gate: this dataset does not include years since menopause.
    # Apply before other classic flags so contradictory flags cannot bypass it.
    # This is an implementation safeguard, not an ACR rule assigning all
    # postmenopausal hemorrhagic cysts category 0 or a higher risk category.
    if menopause_review:
        return out(0, "Hemorrhagic cyst: menopausal eligibility requires clinical review; analysis code 0")

    # 1. Analysis code 0: insufficient input for this implementation.
    essential_present = (Size is not None) or any([
        Solid_component, Solid_lesion, Unilocular, Bilocular, Multilocular,
        Physiologic, Hemorrhagic, Dermoid, Endometrioma, Paraovarian,
        PeritonealInclusion, Hydrosalpinx, Ascites
    ])
    if not essential_present:
        return out(0, "Incomplete: no size and no descriptive features")

    # 2-4 return before the combined ascites/peritoneal-nodularity rule.
    # Positive flags remain visible through out()'s clinical-review fields.
    # 2. Physiologic cysts
    if Physiologic and (Size is not None):
        if Size <= 3:
            return out(1, "Physiologic cyst <=3 cm -> O-RADS 1")
        else:
            return out(2, "Physiologic cyst >3 cm -> O-RADS 2")

    # 3. Specific typical benign lesions -> O-RADS 2
    if Paraovarian or PeritonealInclusion or Hydrosalpinx:
        return out(2, "Typical benign lesion (Paraovarian/PeritonealInclusion/Hydrosalpinx) -> O-RADS 2")

    # 4. Typical benign lesions with size thresholds
    if Hemorrhagic or Dermoid or Endometrioma:
        if Size is None:
            return out(0, "Unclassifiable: size required for the classic benign lesion size threshold; analysis code 0")
        if Size < 10:
            return out(2, "Typical benign lesion (Hemorrhagic/Dermoid/Endometrioma) size < 10 cm -> O-RADS 2")
        else:
            return out(3, "Typical benign lesion (Hemorrhagic/Dermoid/Endometrioma) size >= 10 cm -> O-RADS 3")

    # 5. Existing combined-flag rule, preceding remaining morphology branches.
    # This branch does not establish that other etiologies have been excluded.
    if Ascites:
        return out(5, "Ascites or peritoneal nodularity present -> O-RADS 5")

    # 6. Solid lesion handling (>=80% solid)
    if Solid_lesion:
        # Irregular solid -> high risk
        if Irregular:
            return out(5, "Solid lesion & irregular -> O-RADS 5")
        # High blood flow (CS=4) -> high risk (with or without shadowing)
        if CS == 4:
            return out(5, "Solid lesion & ColorScore=4 -> O-RADS 5")
        # Solid, avascular/low flow with shadowing -> lower risk (O-RADS 3)
        if Shadowing:
            return out(3, "Solid lesion with shadowing (and not irregular/high-CS) -> O-RADS 3")
        # CS=1 (avascular) -> lower risk
        if CS == 1:
            return out(3, "Solid lesion with CS=1 (avascular) -> O-RADS 3")
        # Non-shadowing, moderate flow -> O-RADS 4
        if CS in (2, 3):
            return out(4, "Solid lesion non-shadowing with CS 2-3 -> O-RADS 4")

    # 7. Lesions with solid components (but <80% solid overall)
    if Solid_component:
        # Unilocular with solid component -> O-RADS 4 or 5 based on papillae
        if Unilocular:
            if pps >= 4:
                return out(5, "Unilocular with >=4 papillary projections -> O-RADS 5")
            else:
                return out(4, "Unilocular with <4 papillary projections -> O-RADS 4")

        # Bi- or multilocular with solid component -> O-RADS 4 or 5 based on color score
        if Bilocular or Multilocular:
            if CS in (3, 4):
                return out(5, "Bi-/Multilocular with solid component CS 3-4 -> O-RADS 5")
            else:
                return out(4, "Bi-/Multilocular with solid component CS 1-2 -> O-RADS 4")

        # Catch-all rules for unclassified locularity with solid components
        if pps >= 4:
            return out(5, "Solid_component with >=4 papillary projections -> O-RADS 5")
        if CS in (3, 4):
            return out(5, "Solid_component with CS 3-4 -> O-RADS 5")

        return out(4, "Solid_component (default intermediate) -> O-RADS 4")

    # 8. Cystic lesions without solid components

    # Irregular inner wall
    if Irregular:
        if Unilocular:
            return out(3, "Unilocular cyst with irregular inner wall -> O-RADS 3")
        if Bilocular or Multilocular:
            return out(4, "Bi-/Multilocular cyst with irregular inner wall -> O-RADS 4")

    # Uni- or bilocular smooth cysts
    if Unilocular or Bilocular:
        if not Irregular:
            if (Size is not None) and (Size >= 10):
                return out(3, "Uni-/Bilocular smooth cyst >= 10 cm -> O-RADS 3")
            if (Size is not None) and (Size < 10):
                return out(2, "Uni-/Bilocular smooth cyst < 10 cm -> O-RADS 2")

    # Multilocular smooth cysts
    if Multilocular:
        if not Irregular:
            if (Size is not None) and (Size < 10):
                if (CS is None) or (CS < 4):
                    return out(3, "Multilocular smooth < 10 cm and CS<4 -> O-RADS 3")
            else:
                if (Size is not None) and (Size >= 10):
                    return out(4, "Multilocular smooth >= 10 cm -> O-RADS 4")
            if CS == 4:
                return out(4, "Multilocular smooth with CS=4 -> O-RADS 4")

    # 9. Fallback (If no rules matched)
    return out(0, "Unclassifiable: available descriptors do not resolve a category in this implementation; analysis code 0")


BINARY_FEATURE_COLUMNS = {
    "Physiologic": "生理性囊肿",
    "Hemorrhagic": "出血性囊肿",
    "Dermoid": "畸胎瘤",
    "Endometrioma": "巧克力囊肿",
    "Paraovarian": "卵巢旁囊肿",
    "PeritonealInclusion": "腹膜包裹囊肿",
    "Hydrosalpinx": "输卵管积水",
    "Solid_component": "有实性成分",
    "Solid_lesion": "实性病变",
    "Unilocular": "单房囊性",
    "Bilocular": "双房囊性",
    "Multilocular": "多房囊性",
    "Irregular": "不规则",
    "Shadowing": "阴影",
    "Ascites_or_PeritNod": "腹水、腹膜结节",
}


def parse_binary_feature(value, column):
    """Read an explicitly coded 0/1 value; missing is not assumed absent."""
    if pd.isna(value) or (isinstance(value, str) and not value.strip()):
        raise ValueError(f"Missing binary feature in column {column!r}; expected explicit 0 or 1")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid binary feature in column {column!r}; expected 0 or 1") from exc
    if number not in (0.0, 1.0):
        raise ValueError(f"Invalid binary feature in column {column!r}; expected 0 or 1")
    return int(number)


def parse_menopausal_status(value):
    """Optional clinical metadata: 0/no=pre, 1/yes=post, missing=unknown."""
    if value is None or pd.isna(value):
        return None
    if isinstance(value, str):
        value = value.strip().lower()
        if value in ('', 'unknown', '未知', '不详'):
            return None
        if value in ('否', '未绝经', '绝经前', 'no', 'premenopausal'):
            return 0
        if value in ('是', '已绝经', '绝经后', 'yes', 'postmenopausal'):
            return 1
    return parse_binary_feature(value, '是否绝经 / Postmenopausal')


def row_to_lesion_data(row):
    """Convert a feature-table row without changing its explicit binary coding.

    Binary fields require 0 (absent) or 1 (present), as numbers or numeric strings.
    Blank cells, missing columns and other values raise an error. Legacy tables
    using blank-as-absent must be checked against their original coding protocol;
    they are not silently recoded here.
    """
    missing = [column for column in BINARY_FEATURE_COLUMNS.values() if column not in row]
    if missing:
        raise ValueError(f"Missing required binary feature columns: {', '.join(missing)}")
    lesion_data = {
        key: parse_binary_feature(row[column], column)
        for key, column in BINARY_FEATURE_COLUMNS.items()
    }
    # Numerical fields retain their existing separate conversion and defaults.
    # They must not be passed through the binary-feature reader.
    lesion_data.update({
        "Postmenopausal": parse_menopausal_status(row.get("是否绝经")),
        "Location": row.get("病灶位置"),
        "Size": float(row.get("病灶最大直径大小（cm）")) if pd.notna(row.get("病灶最大直径大小（cm）")) else None,
        "Papillary_projection": int(row.get("乳头状突起的个数")) if pd.notna(row.get("乳头状突起的个数")) else 0,
        "ColorScore": int(row.get("彩色多普勒血流评分")) if pd.notna(row.get("彩色多普勒血流评分")) else None,
    })
    return lesion_data


def score_feature_table(df):
    """Return a scored copy; stop on invalid binary coding before writing output."""
    lesions = []
    for excel_row, (_, row) in enumerate(df.iterrows(), start=2):
        try:
            lesions.append(row_to_lesion_data(row))
        except ValueError as exc:
            raise ValueError(f"Excel row {excel_row}: {exc}") from exc
    results = [compute_O_RADS_US(lesion) for lesion in lesions]
    scored = df.copy()
    scored["O-RADS"] = [result["O-RADS"] for result in results]
    scored["reason"] = [result["reason"] for result in results]
    scored["status"] = [result["status"] for result in results]
    scored["clinical_review_required"] = [result["clinical_review_required"] for result in results]
    scored["review_note"] = [result["review_note"] for result in results]
    scored["solid_component_for_scoring"] = [result["solid_component_for_scoring"] for result in results]
    scored["feature_adjustment_note"] = [result["feature_adjustment_note"] for result in results]
    return scored


# ==========================================
# Execution Block
# ==========================================
def score_workbook(input_file):
    output_file = input_file.with_name(input_file.stem + "_scored.xlsx")
    with pd.ExcelFile(input_file) as workbook:
        scored = score_feature_table(workbook.parse(0))
        errors = workbook.parse('report_errors', dtype=str) if 'report_errors' in workbook.sheet_names else None
    with pd.ExcelWriter(output_file) as writer:
        scored.to_excel(writer, sheet_name='Sheet1', index=False)
        if errors is not None:
            errors.to_excel(writer, sheet_name='report_errors', index=False)
    return output_file


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Score a Hybrid feature workbook.")
    parser.add_argument("--input", type=Path,
                        default=Path(__file__).resolve().parent / "data/structured_features.xlsx")
    print(score_workbook(parser.parse_args().input))
