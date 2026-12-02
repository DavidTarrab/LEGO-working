"""Freeze, qualify and measure cold-request AR/diffusion with paired offered traces.

All commands create new directories. Qualification failures remain results: they
never silently change the model, workload, quality target or selected settings.
"""
import argparse
import ast
import hashlib
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import subprocess
import time
from types import SimpleNamespace

from ar_backend import ar_server
from benchmark_native_migration import gpu_trace
from measure_http import http_json, measure, request_plan
from native_backend import native_server, sha
from profile_dllm import atomic_json, source_manifest
from response_contract import CONTROLLED_CONTRACT, evaluate_response, load_workload

ROOT = Path(__file__).parent
ENV_KEYS = ('NVIDIA_TF32_OVERRIDE', 'GGML_CUDA_CUBLAS_COMPUTE_TYPE',
            'GGML_CUDA_DISABLE_GRAPHS', 'GGML_CUDA_GRAPH_DEBUG', 'OMP_WAIT_POLICY')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def file_bindings(binary, model):
    binary, model = Path(binary), Path(model)
    return {'executable_sha256': sha(binary), 'model_weight_sha256': sha(model),
            'runtime_file_sha256': {p.name: sha(p) for p in sorted(binary.parent.glob('*.dll'))},
            'build_info_sha256': sha(binary.parent / 'build-info.json')}


def verify_launch(binding, launch):
    for key in ('executable_sha256', 'model_weight_sha256', 'runtime_file_sha256'):
        if binding[key] != launch[key]:
            raise ValueError('Qualification artifact changed: ' + key)


def performance_subset(workload, seed=88613):
    """Choose inputs before seeing outputs, balanced four per true action."""
    rng = random.Random(seed)
    cases = []
    for action in ('attack', 'dodge', 'retreat'):
        pool = [r for r in workload['cases'] if r['expected_action'] == action]
        cases.extend(rng.sample(pool, 4))
    rng.shuffle(cases)
    return {key: value for key, value in workload.items() if key != 'cases'} | {'cases': cases}


def paired_cells(rates, repetitions, seed=77191):
    """Adjacent AB/BA pairs; alternate first architecture within EVERY rate."""
    if not rates or len(set(rates)) != len(rates) or any(type(r) is not int or not 1 <= r <= 6000 for r in rates):
        raise ValueError('Require unique positive integer offered rates')
    if not 1 <= repetitions <= 20:
        raise ValueError('Invalid repetitions')
    rng = random.Random(seed)
    cells = []
    for repeat in range(1, repetitions + 1):
        order = list(rates)
        rng.shuffle(order)
        for rate in order:
            pair = len(cells) // 2
            architectures = ('native', 'ar') if (repeat+rates.index(rate))%2 else ('ar', 'native')
            for architecture in architectures:
                cells.append({'label': f'round-{repeat:02d}-apm-{rate:04d}-{architecture}',
                              'round': repeat, 'apm': rate, 'architecture': architecture,
                              'case_order_seed': seed + 1000 + pair,
                              'pair': pair, 'order_in_pair': architectures.index(architecture)})
    return cells


def require_clean():
    source = source_manifest()
    if source['dirty']:
        raise ValueError('Commit source before freezing or running the baseline')
    return source


def capture_source_bindings():
    tools=ROOT.parent/'tools'
    return {p.relative_to(ROOT.parent).as_posix():sha(p) for p in sorted(tools.rglob('*'))
            if p.is_file() and p.suffix.lower() in ('.ps1','.mjs','.py','.cpp','.h','.txt')}


def fixed_service_continuation(previous, current, previous_revision):
    """Prove that an orchestration repair did not select new settings on test data."""
    fields=('contract','quality_target','heldout_sha256','calibration_sha256','performance_workload_sha256',
            'performance_case_ids','subset_seed','deadline_ms','template_date','context','threads',
            'outstanding_requests','cross_request_prompt_cache','environment','native','ar','cache_dir','gpu',
            'gpu_sampler_sha256','rates','seconds','repetitions','preconditioning_seconds')
    if any(previous[key]!=current[key] for key in fields):
        raise ValueError('Continuation changed the pre-test selected model/service configuration')
    inference=('ar_backend.py','native_backend.py','measure_http.py','response_contract.py','runtime.py',
               'moe_routing.py','benchmark_native_migration.py')
    for name in inference:
        if previous['source']['source_sha256'][name]!=current['source']['source_sha256'][name]:
            raise ValueError('Continuation changed inference/measurement code: '+name)
    old_code=subprocess.check_output(['git','show',previous_revision+':dllm/controlled_baseline.py'],cwd=ROOT.parent,text=True)
    def functions(code):
        return {node.name:ast.dump(node,include_attributes=False) for node in ast.parse(code).body if isinstance(node,ast.FunctionDef)}
    old,new=functions(old_code),functions((ROOT/'controlled_baseline.py').read_text())
    for name in ('client_args','owned_server','check_response','performance_subset'):
        if old[name]!=new[name]:raise ValueError('Continuation changed service request/selection code: '+name)
    selected={key:current[key] for key in fields}
    return {'unchanged_service_sha256':hashlib.sha256(json.dumps(selected,sort_keys=True).encode()).hexdigest(),
            'unchanged_fields':list(fields),'unchanged_inference_modules':list(inference),
            'unchanged_request_functions':['client_args','owned_server','check_response','performance_subset'],
            'scope':'Same pre-test-selected models/service; orchestration/status/reporting repair only. No test-set retuning.'}


def freeze(args):
    directory = args.output_dir
    directory.mkdir(parents=True, exist_ok=False)
    status = {'success': None, 'phase': 'freezing-before-heldout'}
    atomic_json(directory / 'status.json', status)
    try:
        source = require_clean()
        native_status = read(args.native_validation / 'status.json')
        validation = read(args.native_validation / 'validation.json')
        native_launch = read(args.native_validation / 'cuda/server-launch.json')
        ar_status = read(args.ar_calibration / 'status.json')
        attention_status=read(args.native_attention_calibration/'status.json')
        attention_config=read(args.native_attention_calibration/'config.json')
        if native_status['success'] is not True or validation['success'] is not True or validation['source']['dirty']:
            raise ValueError('Native clean validation did not complete')
        if validation['protocol'] != 'native-v2-retained-cuda-logit-reference' or (validation['tokens'], validation['steps']) != (args.tokens, args.steps):
            raise ValueError('Native v2 validation does not match selected canvas/steps')
        config = native_launch['configuration']
        if config['logits_mode'] != 'masked' or config['flash_attention'] != 'off' or config['max_total_tokens'] != 512 or config['threads'] != 8:
            raise ValueError('Native qualification runtime differs from selected baseline')
        if not validation['encoder_output_qualification']['qualified_as_output_equivalent_optimization']:
            raise ValueError('Selected readback mode has no output-equivalence qualification')
        if ar_status['success'] is not True:
            raise ValueError('AR calibration did not complete')
        calibration_path=args.workload_file
        calibration,calibration_digest=load_workload(calibration_path)
        if attention_status['success'] is not True or attention_status['selected']['flash_attention']!='off' or attention_config['workload_sha256']!=calibration_digest:
            raise ValueError('Selected native attention lacks matching calibration evidence')
        verify_launch(file_bindings(args.native_binary,args.native_model),read(args.native_attention_calibration/'off/server/server-launch.json'))
        ar_calibration_config=read(args.ar_calibration/'config.json')
        if ar_calibration_config['workload_sha256']!=calibration_digest:
            raise ValueError('AR attention was selected with a different calibration workload')
        canvas_config=read(args.native_calibration/'config.json')
        canvas_status=read(args.native_calibration/'status.json')
        if canvas_status['success'] is not True or canvas_config['workload_sha256']!=calibration_digest or canvas_config['logits_mode']!='masked':
            raise ValueError('Native canvas selection lacks matching calibration evidence')
        candidates={}
        for row in canvas_status['completed']:
            candidates.setdefault((row['tokens'],row['steps']),[]).append(row)
        best=max(candidates,key=lambda k:(min(r['valid']/r['actions'] for r in candidates[k]),
            -sum(r['mean_application_latency_ms'] for r in candidates[k])/len(candidates[k])))
        if best!=(args.tokens,args.steps):
            raise ValueError('Selected canvas differs from predeclared max-quality, then minimum-latency calibration rule')
        selected = ar_status['selected']
        ar_launch = read(args.ar_calibration / selected['flash_attention'] / 'server/server-launch.json')
        native_binding = file_bindings(args.native_binary, args.native_model)
        ar_binding = file_bindings(args.ar_binary, args.ar_model)
        verify_launch(native_binding, native_launch)
        verify_launch(ar_binding, ar_launch)
        if native_binding['runtime_file_sha256'] != ar_binding['runtime_file_sha256']:
            raise ValueError('Use the same runtime DLL set for the controlled baseline')
        for launch in (native_launch, ar_launch):
            for key, value in launch['runtime_environment'].items():
                if os.environ.get(key) != value:
                    raise ValueError('Qualification environment changed: ' + key)
        heldout = args.heldout_file
        workload, digest = load_workload(heldout)
        if workload.get('calibration_examples')!=calibration.get('calibration_examples') or workload.get('contract')!=calibration['contract']:
            raise ValueError('Calibration and held-out service definitions differ')
        calibration_pairs={(r['state']['health'],r['state']['distance_m']) for r in calibration['cases']}
        if any((r['state']['health'],r['state']['distance_m']) in calibration_pairs for r in workload['cases']):
            raise ValueError('Calibration and held-out health/distance pairs overlap')
        subset = performance_subset(workload)
        atomic_json(directory / 'performance-workload.json', subset)
        # This file is finalized before any held-out request is constructed/sent.
        frozen = {'schema_version': 1, 'source': source,'capture_source_sha256':capture_source_bindings(),
                  'frozen_utc': datetime.now(timezone.utc).isoformat(),
                  'contract': CONTROLLED_CONTRACT, 'quality_target': .95,
                  'heldout': str(heldout.resolve()), 'heldout_sha256': digest,
                  'calibration_sha256':calibration_digest,'native_calibration_status_sha256':sha(args.native_calibration/'status.json'),
                  'native_attention_calibration':attention_status['completed'],
                  'canvas_selection_rule':'Highest minimum accepted fraction across calibration rounds, then lowest mean latency',
                  'canvas_calibration_result':candidates[best],
                  'performance_workload_sha256': sha(directory / 'performance-workload.json'),
                  'performance_case_ids': [r['id'] for r in subset['cases']], 'subset_seed': 88613,
                  'deadline_ms': 5000, 'template_date': '02 Dec 2026',
                  'context': 512, 'threads': 8, 'outstanding_requests': 1,
                  'cross_request_prompt_cache': False,
                  'environment': {key: os.environ.get(key) for key in ENV_KEYS},
                  'cache_dir': str(args.cache_dir), 'gpu_sampler': str(args.gpu_sampler.resolve()),
                  'gpu_sampler_sha256': sha(args.gpu_sampler),
                  'gpu': subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'], text=True).strip(),
                  'native': {'binary': str(args.native_binary.resolve()), 'model': str(args.native_model.resolve()),
                             'tokens': args.tokens, 'steps': args.steps, 'logits_mode': 'masked', 'flash_attention': 'off',
                             'binding': native_binding, 'validation_sha256': sha(args.native_validation / 'validation.json')},
                  'ar': {'binary': str(args.ar_binary.resolve()), 'model': str(args.ar_model.resolve()),
                         'tokens': 64, 'flash_attention': selected['flash_attention'], 'binding': ar_binding,
                         'calibration_status_sha256': sha(args.ar_calibration / 'status.json'),
                         'calibration_result': selected},
                  'rates': [12, 48, 96, 192, 384], 'seconds': 120, 'repetitions': 3,
                  'preconditioning_seconds': 30,
                  'cell_plan': paired_cells([12, 48, 96, 192, 384], 3),
                  'acceptance': 'Natural EOS, exact controlled-language format, correct action and true branch explanation; no held-out retuning',
                  'scope': 'Standalone optimized implementations; game contention/admission require separate captures'}
        if args.prior_frozen_dir:
            original=read(args.prior_frozen_dir/'frozen.json')
            prior_status=read(args.prior_frozen_dir/'status.json')
            if prior_status['success'] is not True or original['source']['dirty'] or prior_status['frozen_sha256']!=sha(args.prior_frozen_dir/'frozen.json'):
                raise ValueError('Original pre-test freeze changed')
            proof=fixed_service_continuation(original,frozen,original['source']['git_revision'])
            frozen['continuation_of_pretest_freeze']=proof|{'parent_frozen_sha256':sha(args.prior_frozen_dir/'frozen.json'),
                'original_service_frozen_utc':original['frozen_utc'],'original_source_revision':original['source']['git_revision']}
        atomic_json(directory / 'frozen.json', frozen)
        status.update(success=True, phase='frozen', frozen_sha256=sha(directory / 'frozen.json'),
                      heldout_evaluated=bool(args.prior_frozen_dir),
                      scope='Continuation of the identical pre-test-selected service' if args.prior_frozen_dir else 'Configuration frozen before held-out responses')
    except BaseException as exc:
        status.update(success=False, error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        atomic_json(directory / 'status.json', status)


def verify_frozen(directory, *, allow_publication_revision=False):
    frozen = read(directory / 'frozen.json')
    ready = read(directory / 'status.json')
    if ready['success'] is not True or sha(directory / 'frozen.json') != ready['frozen_sha256']:
        raise ValueError('Freeze did not complete or was changed')
    source = require_clean()
    if source != frozen['source'] and not (allow_publication_revision and source['source_sha256']==frozen['source']['source_sha256']):
        raise ValueError('Source changed after freeze; preserve this configuration and freeze a new one')
    if capture_source_bindings()!=frozen['capture_source_sha256']:
        raise ValueError('Capture/measurement source changed after freeze')
    for key, value in frozen['environment'].items():
        if os.environ.get(key) != value:
            raise ValueError('Frozen environment changed: ' + key)
    for architecture in ('ar', 'native'):
        config = frozen[architecture]
        if file_bindings(config['binary'], config['model']) != config['binding']:
            raise ValueError('Frozen runtime changed: ' + architecture)
    if sha(Path(frozen['heldout'])) != frozen['heldout_sha256'] or sha(directory / 'performance-workload.json') != frozen['performance_workload_sha256']:
        raise ValueError('Frozen workload changed')
    if sha(Path(frozen['gpu_sampler'])) != frozen['gpu_sampler_sha256']:
        raise ValueError('GPU sampler changed')
    if subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip()!=frozen['gpu']:
        raise ValueError('GPU/driver changed after freeze')
    return frozen


def owned_server(frozen, architecture, directory):
    config = frozen[architecture]
    options = {'flash_attention': config['flash_attention'], 'threads': frozen['threads']}
    if architecture == 'native':
        return native_server(Path(config['binary']), Path(config['model']), directory,
                             cache_dir=frozen['cache_dir'], tokens=config['tokens'], steps=config['steps'],
                             logits_mode=config['logits_mode'], max_total_tokens=frozen['context'], **options)
    return ar_server(Path(config['binary']), Path(config['model']), directory, context=frozen['context'], **options)


def client_args(frozen, architecture, uri, output, workload, seconds=120, apm=12, seed=1):
    config = frozen[architecture]
    return SimpleNamespace(server=uri, output_dir=output, seconds=seconds, apm=apm,
                           deadline_ms=frozen['deadline_ms'], case_order_seed=seed,
                           tokens=config['tokens'], steps=config.get('steps'),
                           template_date=frozen['template_date'], workload_file=workload,
                           prompt_format='model-chat', prompt='unused', warmup=1, window_file=None)


def check_response(architecture, response):
    if architecture == 'ar':
        if not response.get('tokens') or response['timings'].get('cache_n') != 0:
            raise ValueError('Missing AR output IDs or unexpected cross-request cache reuse')
    elif not response.get('diffusion', {}).get('canvas_ids'):
        raise ValueError('Missing native canvas IDs')


def qualify(args):
    frozen = verify_frozen(args.frozen_dir)
    directory = args.output_dir
    directory.mkdir(parents=True, exist_ok=False)
    status = {'success': None, 'phase': 'heldout', 'completed': []}
    atomic_json(directory / 'status.json', status)
    reference=getattr(args,'reference_qualification',None)
    try:
        if reference:
            if read(reference/'status.json')['success'] is not True or read(reference/'config.json')['frozen_sha256']!=frozen.get('continuation_of_pretest_freeze',{}).get('parent_frozen_sha256'):
                raise ValueError('Repeated evaluation is not bound to the original pre-test service')
        atomic_json(directory / 'config.json', {'frozen_sha256': sha(args.frozen_dir / 'frozen.json'),
                                               'order': ['ar', 'native'], 'purpose': 'Held-out quality evaluation, not latency comparison',
                                               'repeat_of_original_status_sha256':sha(reference/'status.json') if reference else None,
                                               'independent_quality_sample':not bool(reference)})
        for architecture in ('ar', 'native'):
            block = directory / architecture
            block.mkdir()
            with owned_server(frozen, architecture, block / 'server') as (uri, health):
                options = client_args(frozen, architecture, uri, block, Path(frozen['heldout']))
                plan = request_plan(options, health)
                atomic_json(block / 'request-plan.json', plan)
                rows = []
                for case in plan['cases']:
                    started = time.perf_counter_ns()
                    response = http_json(uri + '/completion', case['request'])
                    check_response(architecture, response)
                    rows.append({'case_id': case['case_id'], 'response': response,
                                 'application_latency_ms': (time.perf_counter_ns() - started) / 1e6,
                                 'evaluation': evaluate_response(response, case['expected_action'], plan['workload_contract'])})
                    atomic_json(block / 'responses.json', rows)
                    status.update(phase=architecture, actions=len(rows))
                    atomic_json(directory / 'status.json', status)
                result = {'architecture': architecture, 'actions': len(rows),
                          'valid': sum(r['evaluation']['valid'] for r in rows),
                          'complete': sum(r['evaluation']['complete'] for r in rows)}
                result['accepted_fraction'] = result['valid'] / result['actions']
                result['quality_target_met'] = result['accepted_fraction'] >= frozen['quality_target']
                if reference:
                    original={r['case_id']:r for r in read(reference/architecture/'responses.json')}
                    if set(original)!={r['case_id'] for r in rows}:raise ValueError('Repeated evaluation case set changed')
                    def ids(response):return response['diffusion']['canvas_ids'] if architecture=='native' else response['tokens']
                    for row in rows:
                        before=original[row['case_id']]
                        if ids(before['response'])!=ids(row['response']) or before['response']['content']!=row['response']['content'] or before['evaluation']!=row['evaluation']:
                            raise AssertionError('Original/repeated fixed-service outputs differ: '+row['case_id'])
                    result.update(original_output_ids_and_scores_match=True,repeated_same_cases_not_new_quality_samples=True)
                status['completed'].append(result)
                atomic_json(directory / 'status.json', status)
                print(json.dumps(result), flush=True)
        status.update(success=True, phase='complete', matched_quality_target_met=all(r['quality_target_met'] for r in status['completed']),
                      paper_ready=False, interpretation='Completed evaluation can fail the quality target; do not retune on these outputs')
    except BaseException as exc:
        status.update(success=False, error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        atomic_json(directory / 'status.json', status)


def verify_offered_pair(first, second):
    for key in ('requested_apm', 'seconds', 'deadline_ms', 'offered_case_ids', 'case_order_seed'):
        if first[key] != second[key]:
            raise ValueError('Paired offered traces differ: ' + key)


def matrix(args):
    frozen = verify_frozen(args.frozen_dir)
    qualification = read(args.qualification / 'status.json')
    if qualification['success'] is not True or read(args.qualification / 'config.json')['frozen_sha256'] != sha(args.frozen_dir / 'frozen.json'):
        raise ValueError('Require completed held-out qualification bound to this freeze')
    directory = args.output_dir
    directory.mkdir(parents=True, exist_ok=False)
    status = {'success': None, 'completed': [], 'phase': 'starting'}
    atomic_json(directory / 'status.json', status)
    atomic_json(directory / 'config.json', {'frozen_sha256': sha(args.frozen_dir / 'frozen.json'), 'frozen': frozen,
                                          'heldout_result': qualification,
                                          'gpu_scope': 'Whole-device NVML every 200 ms; not kernel causality or per-process energy',
                                          'gpu_utc_offset':datetime.now().astimezone().strftime('%z'),
                                          'warmup': 'One retained completed reply before 30-s preconditioning and one before the 120-s measurement; identical protocol'})
    try:
        previous = None
        for cell in frozen['cell_plan']:
            if (directory / 'STOP').exists():
                raise RuntimeError('STOP requested: drained current cell and stopped before another launch')
            # Keep every launch manifest clean and identical to the frozen source.
            if require_clean() != frozen['source']:
                raise ValueError('Source changed during matrix')
            block = directory / cell['label']
            block.mkdir()
            status.update(phase=cell['label'])
            atomic_json(directory / 'status.json', status)
            with owned_server(frozen, cell['architecture'], block / 'server') as (uri, health), gpu_trace(Path(frozen['gpu_sampler']), block):
                for name, seconds in (('preconditioning', frozen['preconditioning_seconds']), ('measurement', frozen['seconds'])):
                    options = client_args(frozen, cell['architecture'], uri, block / name,
                                          args.frozen_dir / 'performance-workload.json', seconds, cell['apm'], cell['case_order_seed'])
                    measure(options)
                    summary = read(block / name / 'summary.json')
                    if summary['success'] is not True:
                        raise ValueError('Client failed; preserve cell')
                    with (block / name / 'responses.jsonl').open() as responses:
                        for line in responses:
                            check_response(cell['architecture'], json.loads(line)['response'])
                actual = read(block / 'measurement/config.json')
                if previous and previous['pair'] == cell['pair']:
                    verify_offered_pair(previous['client'], actual)
                previous = {'pair': cell['pair'], 'client': actual}
            result = cell | read(block / 'measurement/summary.json')
            status['completed'].append(result)
            atomic_json(directory / 'status.json', status)
            print(json.dumps(result), flush=True)
        status.update(success=True, phase='complete', matched_quality_target_met=qualification['matched_quality_target_met'], paper_ready=False,
                      scope='Standalone offered-load results; no game or renderer-admission claim')
    except BaseException as exc:
        status.update(success=False, error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        atomic_json(directory / 'status.json', status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('freeze')
    for name in ('native-binary', 'native-model', 'ar-binary', 'ar-model', 'native-validation', 'native-calibration', 'native-attention-calibration', 'ar-calibration', 'gpu-sampler', 'cache-dir', 'workload-file', 'heldout-file', 'output-dir'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--tokens',type=int,required=True);p.add_argument('--steps',type=int,required=True)
    p.add_argument('--prior-frozen-dir',type=Path,help='Prove unchanged pre-test service when repairing orchestration/reporting after evaluation')
    p.set_defaults(function=freeze)
    for name, function in (('qualify', qualify), ('matrix', matrix)):
        p = commands.add_parser(name)
        p.add_argument('--frozen-dir', type=Path, required=True)
        p.add_argument('--output-dir', type=Path, required=True)
        if name == 'matrix':
            p.add_argument('--qualification', type=Path, required=True)
        else:p.add_argument('--reference-qualification',type=Path,help='Require exact output-ID/content/score repeat of the original fixed-service evaluation')
        p.set_defaults(function=function)
    args = parser.parse_args()
    args.function(args)


if __name__ == '__main__':
    main()
