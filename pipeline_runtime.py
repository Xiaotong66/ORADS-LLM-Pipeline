"""Shared model configuration, preprocessed inputs and prospective run records.

These records describe NEW executions, not the historical manuscript experiments.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


class OutputFormatError(ValueError):
    """The model response cannot be used as a structured prediction."""


PROVIDERS = {
    'openai': ('OPENAI_API_KEY', 'https://api.openai.com/v1'),
    'gemini': ('GEMINI_API_KEY', 'https://generativelanguage.googleapis.com/v1beta/openai/'),
    'qwen': ('QWEN_API_KEY', 'https://dashscope.aliyuncs.com/compatible-mode/v1'),
    'grok': ('GROK_API_KEY', 'https://api.x.ai/v1'),
    'deepseek': ('DEEPSEEK_API_KEY', 'https://api.deepseek.com/v1'),
    'claude': ('CLAUDE_API_KEY', 'https://api.anthropic.com'),
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def arguments(description, *, strategies=None):
    p = argparse.ArgumentParser(description=description)
    if strategies:
        p.add_argument('--strategy', required=True, choices=strategies)
    p.add_argument('--model', required=True, help='Key in model_configs.json')
    p.add_argument('--config', type=Path, default=BASE_DIR / 'model_configs.json')
    p.add_argument('--input-dir', type=Path, default=BASE_DIR / 'data/preprocessed_reports')
    p.add_argument('--pattern', default='*.txt', help='Same relative glob for BOTH strategies; e.g. **/enhanced_report.txt')
    p.add_argument('--output-dir', type=Path, default=BASE_DIR / 'outputs')
    p.add_argument('--runs', type=int, default=1, help='New independent runs; not API retries or majority voting')
    p.add_argument('--max-api-attempts', type=int, default=8)
    p.add_argument('--dry-run', action='store_true', help='Inventory inputs/config only; no API calls')
    return p.parse_args()


def load_reports(directory, pattern):
    """Load the same frozen, preprocessed UTF-8 text without strategy-specific edits."""
    directory = directory.resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f'Preprocessed report directory not found: {directory}')
    reports = []
    for path in sorted(directory.glob(pattern)):
        if path.is_file():
            relative = path.resolve().relative_to(directory).as_posix()
            text = path.read_text(encoding='utf-8')
            if not text.strip():
                raise ValueError(f'Empty report: {relative}')
            reports.append({'study_id': f'case_{len(reports):04d}',
                            'relative_path': relative, 'text': text,
                            'text_sha256': sha256(text)})
    if not reports:
        raise ValueError('No reports match the input pattern')
    return reports


def validate_config(cfg):
    if cfg.get('provider') not in PROVIDERS:
        raise ValueError('Unsupported provider')
    if not isinstance(cfg.get('model_id'), str) or not cfg['model_id'].strip():
        raise ValueError('Set the exact API model_id from the experiment records; manuscript labels are not API IDs')
    params = cfg.get('request_parameters', {})
    allowed = {'temperature', 'top_p', 'max_tokens', 'max_completion_tokens',
               'reasoning_effort', 'thinking', 'output_config', 'extra_body',
               'frequency_penalty', 'presence_penalty', 'seed'}
    if not isinstance(params, dict) or set(params) - allowed:
        raise ValueError('Unsupported request_parameters; model/messages/endpoints cannot be overridden here')
    extra = params.get('extra_body', {})
    if not isinstance(extra, dict) or set(extra) - {'thinking', 'google', 'enable_thinking'}:
        raise ValueError('extra_body is limited to provider-specific thinking settings')
    policy = cfg.get('temperature_policy')
    if policy == 'set':
        if not isinstance(params.get('temperature'), (int, float)):
            raise ValueError('temperature_policy=set requires a numeric temperature')
    elif policy in {'omit_unsupported', 'omit_provider_default'}:
        if 'temperature' in params:
            raise ValueError('Omitted/ineffective temperature must not be sent')
    else:
        raise ValueError('Confirm temperature_policy: set, omit_unsupported, or omit_provider_default')
    if not cfg.get('reasoning_description'):
        raise ValueError('Document explicit thinking settings or the use of provider defaults')
    if cfg['provider'] == 'claude' and not params.get('max_tokens'):
        raise ValueError('Anthropic Messages requires max_tokens')
    thinking = params.get('thinking', extra.get('thinking', {}))
    if not isinstance(thinking, dict):
        raise ValueError('thinking must be a JSON object')
    if cfg['provider'] == 'claude' and cfg['model_id'] == 'claude-fable-5':
        if policy != 'omit_unsupported' or any(k in params for k in ('temperature', 'top_p')):
            raise ValueError('Claude Fable 5 does not support temperature=0; omit sampling parameters')
        if thinking and thinking.get('type') != 'adaptive':
            raise ValueError('Claude Fable 5 uses adaptive thinking; do not disable it or set a manual budget')
    thinking_on = thinking.get('type') in {'enabled', 'adaptive'}
    if cfg['provider'] == 'deepseek' and (cfg['model_id'] == 'deepseek-reasoner' or thinking_on):
        if policy != 'omit_unsupported':
            raise ValueError('DeepSeek thinking mode: temperature has no effect; use omit_unsupported')


class Experiment:
    def __init__(self, args, strategy, prompt_sources):
        if args.runs < 1 or args.max_api_attempts < 1:
            raise ValueError('Runs and API attempts must be positive')
        self.args = args
        self.config = json.loads(args.config.read_text(encoding='utf-8'))['models'][args.model]
        self.reports = load_reports(args.input_dir, args.pattern)
        if not args.dry_run:
            validate_config(self.config)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        self.root = args.output_dir / f'{strategy}_{stamp}'
        self.root.mkdir(parents=True, exist_ok=False)
        for name, text in prompt_sources.items():
            (self.root / name).write_text(text, encoding='utf-8')
        versions = {}
        for pkg in ('openai', 'anthropic', 'pandas'):
            try:
                versions[pkg] = importlib.metadata.version(pkg)
            except importlib.metadata.PackageNotFoundError:
                versions[pkg] = None
        self.manifest = {'record_scope': 'prospective_execution_not_historical_evidence',
                         'started_utc': utc_now(), 'strategy': strategy,
                         'model_key': args.model, 'model_config': self.config,
                         'planned_runs': args.runs, 'dry_run': args.dry_run,
                         'max_api_attempts': args.max_api_attempts,
                         'input_directory': str(args.input_dir.resolve()), 'pattern': args.pattern,
                         'sdk_versions': versions,
                         'code_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                         for p in BASE_DIR.glob('*.py')},
                         'prompt_sha256': {k: sha256(v) for k, v in prompt_sources.items()},
                         'inputs': [{k: v for k, v in r.items() if k != 'text'} for r in self.reports]}
        write_json(self.root / 'manifest.json', self.manifest)
        self.client = None
        self.results = {r['study_id']: [] for r in self.reports}

    def create_client(self):
        provider = self.config['provider']
        key_env, endpoint = PROVIDERS[provider]
        key = os.getenv(key_env)
        if not key:
            raise ValueError(f'Missing environment variable: {key_env}')
        if provider == 'claude':
            import anthropic
            return anthropic.Anthropic(api_key=key, base_url=endpoint, max_retries=0, timeout=180)
        from openai import OpenAI
        return OpenAI(api_key=key, base_url=endpoint, max_retries=0, timeout=180)

    def call(self, prompt, report, run, parse_attempt=1):
        if self.args.dry_run:
            raise RuntimeError('API calls are disabled in dry-run mode')
        if self.client is None:
            self.client = self.create_client()
        cfg = self.config
        params = {'model': cfg['model_id'], 'messages': [{'role': 'user', 'content': prompt}],
                  **cfg['request_parameters']}
        for attempt in range(1, self.args.max_api_attempts + 1):
            record = {'started_utc': utc_now(), 'run': run, 'study_id': report['study_id'],
                      'report_sha256': report['text_sha256'], 'prompt_sha256': sha256(prompt),
                      'parse_attempt': parse_attempt, 'api_attempt': attempt,
                      'requested_model': cfg['model_id'], 'provider': cfg['provider'],
                      'endpoint': PROVIDERS[cfg['provider']][1],
                      'request_parameters': cfg['request_parameters'],
                      'temperature_policy': cfg['temperature_policy']}
            path = self.root / f'run_{run:02d}/responses' / f"{report['study_id']}_parse{parse_attempt}_api{attempt}.json"
            try:
                if cfg['provider'] == 'claude':
                    response = self.client.messages.create(**params)
                    text = ''.join(b.text for b in response.content if getattr(b, 'type', None) == 'text')
                else:
                    response = self.client.chat.completions.create(**params)
                    text = response.choices[0].message.content or ''
                record.update(status='success', finished_utc=utc_now(),
                              response=response.model_dump(mode='json'))
                write_json(path, record)
                if not text.strip():
                    raise OutputFormatError('Empty model text response')
                return text.strip()
            except Exception as exc:
                record.update(status='error', finished_utc=utc_now(), error_type=type(exc).__name__)
                write_json(path, record)
                if getattr(exc, 'status_code', None) != 429 or attempt == self.args.max_api_attempts:
                    raise
                time.sleep(min(2 ** (attempt - 1), 30))

    def outcome(self, report, run, value=None, error=None):
        item = {'run': run, 'status': 'failed' if error else 'success',
                'error_type': type(error).__name__ if error else None, 'parsed_output': value}
        if isinstance(error, OutputFormatError):
            item['error_detail'] = str(error)
        self.results[report['study_id']].append(item)
        write_json(self.root / f'run_{run:02d}/outcomes' / f"{report['study_id']}.json", item)

    def finish(self):
        summary = []
        for case, outcomes in self.results.items():
            ok = [x for x in outcomes if x['status'] == 'success']
            unique = {json.dumps(x['parsed_output'], sort_keys=True, ensure_ascii=False) for x in ok}
            summary.append({'study_id': case, 'successful_runs': len(ok),
                            'failed_runs': len(outcomes) - len(ok), 'distinct_parsed_outputs': len(unique),
                            'all_planned_runs_identical': len(unique) == 1
                            if len(ok) == self.args.runs and self.args.runs >= 2 else None})
        write_json(self.root / 'output_variability.json', {
            'scope': 'Exact parsed-output equality only; NOT lesion-level accuracy variability. '
                     'Single runs cannot estimate run-to-run variability. Parse/API retries are not independent runs.',
            'cases': summary})
        self.manifest['finished_utc'] = utc_now()
        self.manifest['failed_case_runs'] = sum(x['failed_runs'] for x in summary)
        write_json(self.root / 'manifest.json', self.manifest)
