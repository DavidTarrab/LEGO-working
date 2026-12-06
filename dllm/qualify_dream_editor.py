"""Qualify actual CUDA bucketed editing and retain one preselected Saria example."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.error

sys.path.insert(0, str(Path(__file__).resolve().parent))
from controlled_baseline import require_clean
from dream_editor_backend import BUCKETS, bucket_for, check_edit_response, editor_server, make_edit_request
from dream_work import same_output
from measure_http import http_json
from model_profiles import PROFILES
from native_backend import sha
from primary_pair import bindings, read
from profile_dllm import atomic_json
from qualify_dense_pair import wait_control


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('binary', 'manifest', 'dataset', 'output-dir'):
        p.add_argument('--' + key, type=Path, required=True)
    a = p.parse_args()
    source = require_clean()
    manifest = read(a.manifest)
    if bindings(Path(manifest['binary_dir']), Path(manifest['models_root'])) != manifest['bindings']:
        raise ValueError('Protected primary runtime/models changed')
    if read(a.dataset / 'status.json')['success'] is not True:
        raise ValueError('Require completed private dataset')
    data_manifest = read(a.dataset / 'manifest.json')
    for name, digest in data_manifest['files'].items():
        if sha(a.dataset / name) != digest:
            raise ValueError('Private dataset changed: ' + name)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(Path(manifest['sources_root']) / 'dream'),
                                              trust_remote_code=True, local_files_only=True)
    eos_ids = set(PROFILES['dream']['eos_ids'])
    cases = []
    for bucket in BUCKETS:
        for repetitions in range(1, 40):
            text = ('The forest gate opens at dawn. ' * repetitions).strip()
            try:
                selected = bucket_for(len(tokenizer.encode(text, add_special_tokens=False)))
            except ValueError:
                continue
            if selected == bucket:
                break
        else:
            raise ValueError('Could not prepare bucket fixture')
        ids = tokenizer.encode(text, add_special_tokens=False)
        prompt = 'Edit the editable end of the following dialogue to sound stern. Preserve its information. Return only the dialogue.\n' + text
        for steps in (16, 24):
            request = make_edit_request(tokenizer, text, prompt, steps=steps,
                                        protected_ranges=((0, len(ids) - 1),))
            cases.append(dict(id=f'bucket-{bucket}-passes-{steps}', request=request, original=text))
    text = 'The forest gate opens at dawn.'
    ids = tokenizer.encode(text, add_special_tokens=False)
    cases.append(dict(id='identity-no-forward', original=text,
                      request=make_edit_request(tokenizer, text, 'Keep the line unchanged.',
                                                protected_ranges=((0, len(ids)),))))
    example_case = next(c for c in read(a.dataset / 'editing-workload.json')['cases']
                        if c['id'] == 'oot-saria-0882-angry')
    example_ids = tokenizer.encode(example_case['original_dialogue'], add_special_tokens=False)
    if len(example_ids) != 11:
        raise ValueError('Preselected example tokenizer alignment changed')
    example_request = make_edit_request(tokenizer, example_case['original_dialogue'], example_case['prompt'],
                                        protected_ranges=((0, 1), (6, 11)), steps=16)
    cases.append(dict(id='saria-preselected', request=example_request,
                      original=example_case['original_dialogue']))
    a.output_dir.mkdir(parents=True, exist_ok=False)
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                                   '--format=csv,noheader'], text=True).strip()
    atomic_json(a.output_dir / 'config.json', dict(source=source, gpu=gpu,
        manifest_sha256=sha(a.manifest), dataset_manifest_sha256=sha(a.dataset / 'manifest.json'),
        binary_sha256=sha(a.binary), buckets=list(BUCKETS), planned_cases=cases,
        example_case_id=example_case['id'], example_protected_ranges=[[0, 1], [6, 11]],
        scope='Structural/numerical editing qualification and one demonstration. No semantic benchmark, deadline policy or comparative performance claim.'))
    state = dict(success=None, phase='starting', completed=[])
    atomic_json(a.output_dir / 'status.json', state)
    references = {}

    def check(request, response):
        return check_edit_response(request, response, eos_ids)

    def controls(uri, request, reference):
        schedule = reference['diffusion']['transfer_counts']
        first_real = next(i for i, n in enumerate(schedule) if n) + 1
        with ThreadPoolExecutor(max_workers=1) as pool:
            running = pool.submit(http_json, uri + '/completion', request)
            wait_control(uri, lambda c: c['running'] and c['completed_chunks'] >= first_real)
            paused = http_json(uri + '/control', {'action': 'pause', 'wait_ms': 5000})
            if not paused['paused'] or paused['completed_chunks'] < first_real:
                raise ValueError('Editor did not pause after real progress')
            time.sleep(.2)
            held = http_json(uri + '/status')['control']
            if not held['paused'] or held['completed_chunks'] != paused['completed_chunks']:
                raise ValueError('Editing progressed while paused')
            http_json(uri + '/control', {'action': 'resume'})
            resumed = running.result(timeout=180)
            check(request, resumed)
            if not same_output(reference, resumed):
                raise ValueError('Resume changed edited output')
            http_json(uri + '/control', {'action': 'pause'})
            pending = pool.submit(http_json, uri + '/completion', request)
            wait_control(uri, lambda c: c['paused'])
            http_json(uri + '/control', {'action': 'stop'})
            try:
                pending.result(timeout=20)
            except urllib.error.HTTPError as exc:
                if exc.code != 409:
                    raise
            else:
                raise ValueError('Stopped editing request returned success')
        recovered = http_json(uri + '/completion', request)
        check(request, recovered)
        if not same_output(reference, recovered):
            raise ValueError('Recovery changed edited output')
        return dict(success=True, pause=paused, held=held, resumed=resumed,
                    stop_while_paused_http=409, recovered=recovered)

    try:
        for label, backend, verify in [('cpu-reference', 'cpu', False), ('cuda-verified', 'cuda-f64', True),
                                        ('cuda-production', 'cuda-f64', False)]:
            state['phase'] = label
            atomic_json(a.output_dir / 'status.json', state)
            print(json.dumps(dict(phase=label)), flush=True)
            block = a.output_dir / label
            rows = []
            with editor_server(a.binary, manifest, block / 'server', backend=backend, verify=verify) as (uri, health):
                for case in cases:
                    response = http_json(uri + '/completion', case['request'])
                    row = dict(case_id=case['id'], request=case['request'], response=response,
                               structural_check=check(case['request'], response))
                    rows.append(row)
                    atomic_json(block / 'responses.json', rows)
                    if label == 'cpu-reference':
                        references[case['id']] = response
                    elif not same_output(references[case['id']], response):
                        raise ValueError('Editing CUDA/CPU canvas/IDs/content differ: ' + case['id'])
                if label == 'cuda-production':
                    native_ids = http_json(uri + '/tokenize', {'prompt': example_case['prompt']})
                    hf_ids = tokenizer.apply_chat_template([
                        {'role': 'system', 'content': 'You are a helpful AI assistant.'},
                        {'role': 'user', 'content': example_case['prompt']}], tokenize=True, add_generation_prompt=True)
                    if native_ids['input_ids'] != hf_ids:
                        raise ValueError('Native/HF example prompt tokenization differs')
                    atomic_json(block / 'tokenizer-check.json', dict(native=native_ids, hf_ids=hf_ids, match=True))
                    invalid = []
                    for field in ('bad-mask', 'bad-token', 'wrong-bucket', 'bad-steps'):
                        bad = deepcopy(example_request)
                        if field == 'bad-mask': bad['edit']['editable_mask'][0] = 1
                        if field == 'bad-token': bad['edit']['source_ids'][0] = tokenizer.mask_token_id
                        if field == 'wrong-bucket': bad['n_predict'] = 64
                        if field == 'bad-steps': bad['steps'] = 7
                        try:
                            http_json(uri + '/completion', bad)
                        except urllib.error.HTTPError as exc:
                            if exc.code != 400: raise
                            invalid.append(dict(kind=field, http_status=exc.code))
                        else:
                            raise ValueError('Invalid editing request accepted')
                    atomic_json(block / 'invalid-requests.json', invalid)
                    result = controls(uri, example_request, references['saria-preselected'])
                    atomic_json(block / 'controls.json', result)
                    response = http_json(uri + '/completion', example_request)
                    structure = check(example_request, response)
                    if not same_output(references['saria-preselected'], response):
                        raise ValueError('Final example changed after controls')
                    atomic_json(a.output_dir / 'example.json', dict(case_id=example_case['id'],
                        original=example_case['original_dialogue'], edited_angry=response['content'],
                        request=example_request, response=response, structural_check=structure,
                        accuracy_scored=False, quality_selection_performed=False,
                        scope='One preselected real CUDA editing example; no general tone/accuracy or performance claim.'))
            state['completed'].append(dict(mode=label, cases=len(rows), all_structural_checks_passed=True,
                                            cpu_reference_outputs_exact=label != 'cpu-reference'))
            atomic_json(a.output_dir / 'status.json', state)
        state.update(success=True, phase='complete', paper_ready=False)
    except BaseException as exc:
        state.update(success=False, error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        atomic_json(a.output_dir / 'status.json', state)


if __name__ == '__main__':
    main()
