"""Frozen ten-entry GPU dialogue pass sweep; retain every output without retries."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from controlled_baseline import require_clean
from dream_editor_backend import PASSES, check_edit_response, editor_server, make_dialogue_edit_request, verify_editor_build
from measure_http import http_json
from model_profiles import PROFILES
from native_backend import sha
from primary_pair import bindings, read
from profile_dllm import atomic_json


CASE_IDS = ('oot-saria-0709-angry', 'oot-saria-0725-angry', 'oot-saria-0779-angry',
            'oot-saria-0780-angry', 'oot-saria-0815-angry', 'oot-saria-0851-angry',
            'oot-saria-0879-angry', 'oot-saria-0882-angry', 'oot-saria-0225-angry',
            'oot-saria-1900-angry')
INSTRUCTION = (
    "Saria is angry with Link. Rewrite her dialogue in an irritated, scolding voice directed at Link. "
    "Preserve the names, facts, relationships and gameplay instructions in the original. "
    "Keep approximately the same length. Return only the complete spoken dialogue, with no explanation."
    "\n\nOriginal dialogue:\n")


def check(request, reply, tokenizer):
    """Empty is a retained failed edit; every other canvas/work invariant must pass."""
    nonempty = bool(reply['content'].strip())
    candidate = reply
    if not nonempty:
        try:
            check_edit_response(request, reply, set(PROFILES['dream']['eos_ids']), terminal_eos=False)
        except ValueError as exc:
            if 'empty visible' not in str(exc):
                raise
        else:
            raise ValueError('Empty output incorrectly accepted')
        candidate = copy.deepcopy(reply)
        candidate['content'] = '<excluded empty output>'
    structure = check_edit_response(request, candidate, set(PROFILES['dream']['eos_ids']), terminal_eos=False)
    diffusion = reply['diffusion']
    canvas = diffusion['canvas_ids']
    end = next((i for i, token in enumerate(canvas) if token in PROFILES['dream']['eos_ids']), len(canvas))
    if diffusion['output_ids'] != canvas[:end]:
        raise ValueError('Visible IDs differ from first-EOS canvas')
    decoded = tokenizer.decode(diffusion['output_ids'], skip_special_tokens=True,
                               clean_up_tokenization_spaces=False).strip(' \t\r\n')
    if decoded != reply['content'] or diffusion['content'] != reply['content']:
        raise ValueError('Saved visible text differs from decoded output IDs')
    compact = diffusion['compact_prediction']
    sampling = compact['sampling']
    if (sampling['algorithm'], sampling['temperature'], sampling['top_p'], sampling['seed']) != (
            request['sampling_alg'], request['temperature'], request['top_p'], request['seed']):
        raise ValueError('Actual sampler differs from requested settings')
    if sampling['gpu_nucleus_calls'] != diffusion['executed_forwards'] or compact['raw_logit_d2h_bytes']:
        raise ValueError('Sampling did not remain on GPU for each actual forward')
    expected_prompt = tokenizer.encode(request['prompt'], add_special_tokens=False)
    if len(expected_prompt) != diffusion['prompt_tokens']:
        raise ValueError('Official formatted prompt length differs')
    return dict(**structure, nonempty=nonempty, usable_structure=nonempty,
                decoded_output_verified=True, formatted_prompt_tokens=len(expected_prompt),
                raw_logit_d2h_bytes=0, generation_wall_ms=diffusion['generation_wall_ms'])


def audit(directory, tokenizer, manifest, binary):
    config, state, rows = (read(directory / name) for name in ('config.json', 'status.json', 'responses.json'))
    if state['success'] is not True or config['source']['dirty'] or config['manifest_sha256'] != sha(manifest) or config['worker_sha256'] != sha(binary):
        raise ValueError('Incomplete or changed sweep provenance')
    if config['case_ids'] != list(CASE_IDS) or config['passes'] != list(PASSES):
        raise ValueError('Frozen selection changed')
    planned = [(case['id'], request) for case in config['cases'] for request in case['requests']]
    if len(rows) != 70 or [(row['case_id'], row['request']) for row in rows] != planned:
        raise ValueError('Missing, duplicate or altered sweep cells')
    cases = {case['id']: case for case in config['cases']}
    summaries = []
    for row in rows:
        result = check(row['request'], row['response'], tokenizer)
        if row['check'] != result or row['source_unchanged'] != (row['response']['content'] == cases[row['case_id']]['original']):
            raise ValueError('Saved output classification differs')
        summaries.append(dict(case_id=row['case_id'], passes=row['request']['steps'],
            source_unchanged=row['source_unchanged'], output_sha256=hashlib.sha256(row['response']['content'].encode()).hexdigest(),
            canvas_sha256=hashlib.sha256(json.dumps(row['response']['diffusion']['canvas_ids']).encode()).hexdigest(), **result))
    server_state, launch = read(directory / 'server/status.json'), read(directory / 'server/server-launch.json')
    runtime = read(manifest)
    if server_state['success'] is not True or tuple(server_state['runtime']['placement']) != ('29', '29') or server_state['runtime']['flash_attention_effective'] != 'enabled':
        raise ValueError('CUDA placement/attention/cleanup gate missing')
    expected_dlls = {k: v for k, v in runtime['bindings']['files'].items() if k.endswith('.dll')}
    if launch['executable_sha256'] != sha(binary) or launch['model_weight_sha256'] != runtime['bindings']['models']['dream'] or launch['runtime_file_sha256'] != expected_dlls:
        raise ValueError('Measured model/runtime binding differs')
    return dict(success=True, requested_cells=70, completed_cells=70, original_entries=10,
        displayed_cells=80, case_ids=list(CASE_IDS), passes=list(PASSES),
        seed=11, target_tone='angry', sampler='origin', temperature=.6, top_p=.95,
        worker_sha256=sha(binary), manifest_sha256=sha(manifest), source=config['source'],
        rows=summaries, nonempty=sum(row['nonempty'] for row in summaries),
        empty=sum(not row['nonempty'] for row in summaries), unchanged=sum(row['source_unchanged'] for row in summaries),
        semantic_accuracy_scored=False, cpu_model_reference_run=False, game_capture=False,
        all_canvases_structurally_complete=True, all_output_ids_decoded_and_checked=True,
        same_prompt_positions_seed_within_each_entry=True,
        files={name:sha(directory/name) for name in ('config.json','status.json','responses.json','comparison.md','server/server-launch.json','server/status.json','server/health.json','server/native-config.json')},
        scope='One predeclared sample per entry/pass, no retries or best-of. Development outputs, not a balanced latency or semantic benchmark.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('binary', 'manifest', 'dataset', 'origin-qualification', 'output-dir'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--audit-output', type=Path)
    a = parser.parse_args()
    manifest = read(a.manifest)
    verify_editor_build(a.binary, manifest)
    if bindings(Path(manifest['binary_dir']), Path(manifest['models_root'])) != manifest['bindings']:
        raise ValueError('Protected primary model/runtime bytes changed')
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(Path(manifest['sources_root']) / 'dream'),
        local_files_only=True, trust_remote_code=True)
    if a.audit_only:
        if not a.audit_output or a.audit_output.exists():
            raise ValueError('Use a fresh audit-output path')
        atomic_json(a.audit_output, audit(a.output_dir, tokenizer, a.manifest, a.binary))
        print(json.dumps(dict(success=True, phase='saved-audit-complete')))
        return
    source = require_clean()
    qualified = read(a.origin_qualification / 'config.json')
    if read(a.origin_qualification / 'status.json')['success'] is not True or qualified['worker_sha256'] != sha(a.binary) or qualified['manifest_sha256'] != sha(a.manifest):
        raise ValueError('Matching GPU origin/control qualification required')
    workload = {case['id']:case for case in read(a.dataset / 'editing-workload.json')['cases']}
    cases = []
    for case_id in CASE_IDS:
        original = workload[case_id]['original_dialogue']
        requests = [make_dialogue_edit_request(tokenizer, original, INSTRUCTION + original,
                    steps=steps, seed=11) for steps in PASSES]
        invariant = [{k:v for k,v in request.items() if k != 'steps'} for request in requests]
        if any(request != invariant[0] for request in invariant):
            raise ValueError('More than pass count varies within entry')
        cases.append(dict(id=case_id, original=original, original_sha256=hashlib.sha256(original.encode()).hexdigest(),
                          source_tokens=len(requests[0]['edit']['source_ids']), bucket=requests[0]['n_predict'], requests=requests))
    a.output_dir.mkdir(parents=True, exist_ok=False)
    atomic_json(a.output_dir/'config.json', dict(source=source, worker_sha256=sha(a.binary),
        manifest_sha256=sha(a.manifest), dataset_manifest_sha256=sha(a.dataset/'manifest.json'),
        origin_qualification_sha256=sha(a.origin_qualification/'status.json'),
        case_ids=list(CASE_IDS), cases=cases, passes=list(PASSES),
        instruction=INSTRUCTION, ordering='entry-major, ascending pass count',
        selection='Ten predeclared short/medium Saria entries covering greeting, leaving, safety, friendship, separation, music and instructions; no output-based selection.',
        cpu_model_reference_run=False, semantic_quality_scored=False, repeated_timing_benchmark=False))
    state = dict(success=None, phase='starting', completed_cells=0, planned_cells=70)
    atomic_json(a.output_dir/'status.json', state)
    rows = []
    try:
        with editor_server(a.binary, manifest, a.output_dir/'server', terminal_eos=False) as (uri, health):
            for case in cases:
                for request in case['requests']:
                    state.update(phase=case['id'], passes=request['steps'])
                    atomic_json(a.output_dir/'status.json', state)
                    reply = http_json(uri+'/completion', request)
                    row = dict(case_id=case['id'], request=request, response=reply,
                               source_unchanged=reply['content']==case['original'])
                    rows.append(row)
                    atomic_json(a.output_dir/'responses.json', rows)
                    row['check'] = check(request, reply, tokenizer)
                    atomic_json(a.output_dir/'responses.json', rows)
                    state['completed_cells'] += 1
                    atomic_json(a.output_dir/'status.json', state)
                print(json.dumps(dict(case_id=case['id'], completed=state['completed_cells'])), flush=True)
        lines = ['# Private Dream dialogue pass sweep', '',
                 'Angry tone; origin; temperature0.6; top_p0.95; seed11. Raw outputs, no retries. Empty results marked explicitly.', '']
        for i, case in enumerate(cases, 1):
            lines += [f"## {i}. {case['id']} ({case['source_tokens']} source tokens; {case['bucket']} positions)", '',
                      '**Original:** ' + case['original'], '']
            for row in rows:
                if row['case_id'] == case['id']:
                    text = row['response']['content'] or '[EMPTY OUTPUT]'
                    lines += [f"**{row['request']['steps']} passes:** {text}", '']
        (a.output_dir/'comparison.md').write_text('\n'.join(lines), encoding='utf-8')
        state.update(success=True, phase='complete', semantic_quality_scored=False)
    except BaseException as exc:
        state.update(success=False, error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        atomic_json(a.output_dir/'status.json', state)
    atomic_json(a.output_dir/'audit.json', audit(a.output_dir, tokenizer, a.manifest, a.binary))
    print(json.dumps(dict(success=True, completed=70, phase='complete-and-audited')), flush=True)


if __name__ == '__main__':
    main()
