# O-RADS US classification from ultrasound reports

This project assigns O-RADS US categories to lesions described in ultrasound reports.
It compares three reasoning strategies against expert report-based assignments.

| Strategy | How the category is assigned |
| --- | --- |
| Implicit-knowledge end-to-end | The LLM reads the report and assigns a category using its internal knowledge. |
| Rule-informed end-to-end | The LLM reads the report and applies the scoring rules included in the prompt. |
| Feature-based hybrid | The LLM extracts structured features, then a deterministic Python engine assigns the category. |

## Setup

Run the examples below from the repository directory.

```powershell
python -m pip install -r requirements.txt
```

Choose a model key from [model_configs.json](model_configs.json). The file records the API model
identifiers, temperature settings and internal run dates reported in Supplementary Table S1.
Set the environment variable for the provider you intend to use.

| Provider | Environment variable |
| --- | --- |
| OpenAI | `OPENAI_API_KEY` |
| Google Gemini | `GEMINI_API_KEY` |
| Anthropic | `CLAUDE_API_KEY` |
| DeepSeek | `DEEPSEEK_API_KEY` |
| Alibaba Cloud | `QWEN_API_KEY` |
| xAI | `GROK_API_KEY` |

## Prepare reports and run inference

Place one preprocessed UTF-8 text file per report in `data/preprocessed_reports/`.
Remove patient identifiers and original O-RADS assignments before inference.
Use the same files and discovery pattern for all three strategies.
The Chinese templates are in [prompt/](prompt/). The rule-informed template includes the scoring rules.

```powershell
python end_to_end_strategy.py --strategy implicit-knowledge --model gemini_3_6_flash
python end_to_end_strategy.py --strategy rule-informed --model gemini_3_6_flash
python hybrid_feature_extract.py --model gemini_3_6_flash
```

| Option | Use |
| --- | --- |
| `--input-dir` | Select a different report directory. |
| `--pattern` | Match nested files, for example `"**/enhanced_report.txt"`. |
| `--runs 2` | Perform two independent inference runs. The default is one. |
| `--dry-run` | Inventory the input files and model configuration without calling an API. |
| `--output-dir` | Change the output root from `outputs/`. |

## Inspect outputs

Each execution creates a timestamped strategy directory. Its `manifest.json` records model
settings and report IDs. Results for individual runs are stored in `run_01/`, `run_02/`, and so on.

| Run output | Contents |
| --- | --- |
| `orads_results.xlsx` | End-to-end predictions with lesion location, diameter and category. |
| `json_results/` | Hybrid feature extractions grouped by report. |
| `structured_features.xlsx` | Hybrid features, one row per lesion, with report ID and lesion index. |
| `structured_features_scored.xlsx` | Assigned category, scoring reason and clinical-review fields. |

Across all three strategies, an empty JSON array records zero predicted lesions. Failed reports,
including malformed outputs, are listed in the workbook's `report_errors` sheet when present.
Resolve these failures before matching predictions to reference lesions.

Hybrid inference automatically runs the scorer. To rescore an existing feature workbook:

```powershell
python computer_orads_us.py --input "path/to/structured_features.xlsx"
```

An internal code of `0` in the scored workbook indicates an unclassifiable result.
Consult the status, reason and review fields when interpreting these rows.

## Match lesions

The matcher pairs reference and predicted lesions by report ID, maximum diameter (cm)
and location. The reference workbook uses `ID`, `病灶最大直径大小（cm）` and `病灶位置`.
Use the manifest to link generated case IDs to the reference workbook's `study_id`.

```powershell
python lesion_matching.py reference.xlsx structured_features_scored.xlsx aligned.xlsx --column "Hybrid-Gemini 3.6 Flash"
```

For end-to-end output, supply `orads_results.xlsx`. If its `ID` corresponds to the reference
workbook's `study_id`, add `--reference-id study_id`. Verify ambiguous or unmatched rows
in the category-blinded `match_review` worksheet before analyzing the aligned results.

## Analyze classification performance

Prepare one verified workbook per cohort, with one row per reference lesion. For accuracy,
include the patient ID (`ID`), expert category (`专家重评结果`), original-report category
(`Original Report`), and all 24 model–strategy prediction columns. Use the column names
in `count_right()` in `paper_statistics.py`. Retain the same patient ID across that patient's lesions.

```powershell
python paper_statistics.py accuracy aligned_all_models.xlsx accuracy.xlsx
```

The default input is the first worksheet. Use `--sheet` to select another sheet.
Run `python paper_statistics.py --help` to list other analyses.

## Study and public-release versions

The manuscript analyses used saved experimental predictions. This public release includes prompt
clarifications and scoring safeguards added during peer review. The authors reviewed the affected
cases without rerunning inference with the revised prompts. 

Contact: Xiaotong Tan, Shenzhen University · 13763188515@163.com
