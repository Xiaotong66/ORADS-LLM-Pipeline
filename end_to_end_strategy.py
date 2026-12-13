"""End-to-end O-RADS assignment from the shared preprocessed report corpus."""
import json
import logging
import math
import re
import pandas as pd
from pipeline_runtime import BASE_DIR, Experiment, OutputFormatError, arguments

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
PROMPTS = {
    'implicit-knowledge': 'Prompt (implicit-knowledge end-to-end).txt',
    'rule-informed': 'Prompt (rule-informed end-to-end).txt',
}


def parse_json(text):
    return json.loads(re.sub(r'```(?:json)?\s*|\s*```', '', text).strip())


def extract_orads(report, prompt_template, experiment, run):
    prompt = prompt_template.replace('{report_text}', report['text'])
    response = experiment.call(prompt, report, run)
    try:
        data = parse_json(response)
    except json.JSONDecodeError as exc:
        raise OutputFormatError('Invalid JSON') from exc
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        raise OutputFormatError('Expected a lesion object or array')
    for index, lesion in enumerate(data, start=1):
        if not isinstance(lesion, dict):
            raise OutputFormatError(f'Lesion {index}: expected an object')
        fields = {key.strip(): value for key, value in lesion.items()}
        region = fields.get('病灶位置', fields.get('region'))
        if not isinstance(region, str) or not region.strip():
            raise OutputFormatError(f'Lesion {index}: missing or invalid location')
        diameter = fields.get('病灶最大直径大小（cm）', fields.get('maximum_diameter'))
        try:
            size = float(str(diameter))
        except (ValueError, OverflowError):
            size = math.nan
        if not math.isfinite(size) or size <= 0:
            raise OutputFormatError(f'Lesion {index}: expected a positive diameter in cm')
        score = fields.get('o_rads评分', fields.get('o_rads'))
        if not re.fullmatch(r'[1-5](?:\.0+)?', str(score).strip()):
            raise OutputFormatError(f'Lesion {index}: expected an O-RADS category from 1 to 5')
    return data


def main():
    args = arguments(__doc__, strategies=tuple(PROMPTS))
    if args.dry_run:
        experiment = Experiment(args, args.strategy, {})
        logger.info('Input/config manifest saved (prompts/API not loaded): %s', experiment.root)
        return
    filename = PROMPTS[args.strategy]
    prompt_template = (BASE_DIR / 'prompt' / filename).read_text(encoding='utf-8')
    experiment = Experiment(args, args.strategy, {filename: prompt_template})
    try:
        for run in range(1, args.runs + 1):
            rows = []
            failures = []
            for report in experiment.reports:
                try:
                    lesions = extract_orads(report, prompt_template, experiment, run)
                    experiment.outcome(report, run, value=lesions)
                    for lesion in lesions:
                        fields = {key.strip(): value for key, value in lesion.items()}
                        rows.append({'ID': report['study_id'],
                                     'Region': fields.get('病灶位置', fields.get('region')),
                                     'Diameter': fields.get('病灶最大直径大小（cm）', fields.get('maximum_diameter')),
                                     'O-RADS': fields.get('o_rads评分', fields.get('o_rads'))})
                except Exception as exc:
                    experiment.outcome(report, run, error=exc)
                    failures.append({'ID': report['study_id'], 'error_type': type(exc).__name__,
                                     'reason': str(exc) if isinstance(exc, OutputFormatError) else None})
                    logger.error('Failed %s in run %d: %s', report['study_id'], run, type(exc).__name__)
            path = experiment.root / f'run_{run:02d}/orads_results.xlsx'
            path.parent.mkdir(parents=True, exist_ok=True)
            with pd.ExcelWriter(path) as writer:
                pd.DataFrame(rows, columns=['ID', 'Region', 'Diameter', 'O-RADS']).to_excel(
                    writer, sheet_name='Sheet1', index=False)
                if failures:
                    pd.DataFrame(failures).to_excel(writer, sheet_name='report_errors', index=False)
    finally:
        experiment.finish()
    logger.info('Results and execution records: %s', experiment.root)
    if experiment.manifest['failed_case_runs']:
        raise SystemExit('Some case-runs failed; see outcomes and manifest before evaluation')


if __name__ == '__main__':
    main()
