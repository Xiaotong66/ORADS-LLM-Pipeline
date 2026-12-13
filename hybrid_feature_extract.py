"""Structured feature extraction from the shared preprocessed report corpus."""
import json
import logging
import re
import pandas as pd
from computer_orads_us import BINARY_FEATURE_COLUMNS, row_to_lesion_data, score_workbook
from pipeline_runtime import BASE_DIR, Experiment, OutputFormatError, arguments, write_json

MAX_PARSE_RETRIES = 3
FEATURE_COLUMNS = ('病灶位置', '病灶最大直径大小（cm）', *BINARY_FEATURE_COLUMNS.values(),
                   '乳头状突起的个数', '彩色多普勒血流评分')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def extract_json(text):
    """Parse the complete response and normalize it to a list of lesions."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Remove only wrapping Markdown fences, preserving JSON array brackets.
        fenced = re.fullmatch(r'\s*```(?:json)?\s*([\s\S]*?)\s*```\s*', text)
        if not fenced:
            raise
        data = json.loads(fenced.group(1))
    if isinstance(data, dict):
        return [data]
    if isinstance(data, list) and all(isinstance(item, dict) for item in data):
        return data
    # Do not silently discard malformed entries in a multi-lesion response.
    raise ValueError('Expected a lesion object or an array of lesion objects')


def extract_features(report, template, json_template, experiment, run):
    # Inputs are already preprocessed; no extra strategy-specific redaction.
    prompt = template.format(JSON_TEMPLATE=json_template, report_text=report['text'])
    for attempt in range(1, MAX_PARSE_RETRIES + 1):
        content = experiment.call(prompt, report, run, parse_attempt=attempt)
        try:
            lesions = extract_json(content)
            for index, lesion in enumerate(lesions, start=1):
                missing = [key for key in FEATURE_COLUMNS if key not in lesion]
                if missing:
                    raise ValueError(f'Lesion {index}: missing fields: {", ".join(missing)}')
                row_to_lesion_data(lesion)
            return lesions
        except (ValueError, TypeError, OverflowError) as exc:
            logger.warning('Parse failed for %s (attempt %d)', report['study_id'], attempt)
            if attempt == MAX_PARSE_RETRIES:
                raise OutputFormatError(str(exc)) from exc


def main():
    args = arguments(__doc__)
    if args.dry_run:
        experiment = Experiment(args, 'hybrid', {})
        logger.info('Input/config manifest saved (prompts/API not loaded): %s', experiment.root)
        return
    prompt_dir = BASE_DIR / 'prompt'
    filename = 'Prompt (hybird).txt'
    json_template = (prompt_dir / 'json_template.txt').read_text(encoding='utf-8')
    prompt_template = (prompt_dir / filename).read_text(encoding='utf-8')
    experiment = Experiment(args, 'hybrid', {'json_template.txt': json_template, filename: prompt_template})
    experiment.manifest['max_parse_attempts'] = MAX_PARSE_RETRIES
    write_json(experiment.root / 'manifest.json', experiment.manifest)
    try:
        for run in range(1, args.runs + 1):
            rows = []
            failures = []
            for report in experiment.reports:
                try:
                    lesions = extract_features(report, prompt_template, json_template, experiment, run)
                    write_json(experiment.root / f'run_{run:02d}/json_results' / f"{report['study_id']}.json", lesions)
                    rows.extend({**lesion, 'study_id': report['study_id'], 'lesion_index': index}
                                for index, lesion in enumerate(lesions, start=1))
                    experiment.outcome(report, run, value=lesions)
                except Exception as exc:
                    experiment.outcome(report, run, error=exc)
                    failures.append({'ID': report['study_id'], 'error_type': type(exc).__name__,
                                     'reason': str(exc) if isinstance(exc, OutputFormatError) else None})
                    logger.error('Failed %s in run %d: %s', report['study_id'], run, type(exc).__name__)
            path = experiment.root / f'run_{run:02d}/structured_results.csv'
            path.parent.mkdir(parents=True, exist_ok=True)
            features = pd.DataFrame(rows) if rows else pd.DataFrame(
                columns=[*FEATURE_COLUMNS, 'study_id', 'lesion_index'])
            features.to_csv(path, index=False)
            workbook = path.with_name('structured_features.xlsx')
            with pd.ExcelWriter(workbook) as writer:
                features.to_excel(writer, sheet_name='Sheet1', index=False)
                if failures:
                    pd.DataFrame(failures).to_excel(writer, sheet_name='report_errors', index=False)
            logger.info('Scored Hybrid workbook: %s', score_workbook(workbook))
    finally:
        experiment.finish()
    logger.info('Results and execution records: %s', experiment.root)
    if experiment.manifest['failed_case_runs']:
        raise SystemExit('Some case-runs failed; see outcomes and manifest before evaluation')


if __name__ == '__main__':
    main()
