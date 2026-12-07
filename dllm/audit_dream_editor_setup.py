"""Recheck saved GPU editor setup evidence without rerunning the model."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dream_editor_backend import check_edit_response, verify_editor_build
from dream_work import same_output
from model_profiles import PROFILES
from native_backend import sha
from primary_pair import bindings, read
from profile_dllm import atomic_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('source-root', 'run-root', 'manifest', 'build-root', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('Preserve preceding audits')
    manifest = read(a.manifest)
    if bindings(Path(manifest['binary_dir']), Path(manifest['models_root'])) != manifest['bindings']:
        raise ValueError('Primary runtime/model bytes changed')
    files, revisions, builds, results = {}, set(), {}, []
    eos = set(PROFILES['dream']['eos_ids'])

    def remember(path):
        files[path.relative_to(a.run_root).as_posix()] = sha(path)

    def source(config):
        saved = config['source']
        if saved['dirty']:
            raise ValueError('Dirty measured source')
        revision = saved['git_revision']
        for name, digest in saved['source_sha256'].items():
            current = a.source_root / 'dllm' / name
            if current.exists() and sha(current) == digest:
                continue
            blob = subprocess.check_output(['git', 'show', revision + ':dllm/' + name], cwd=a.source_root)
            if hashlib.sha256(blob).hexdigest() != digest:
                raise ValueError('Historical measured source differs: ' + name)
        revisions.add(revision)
        if 'manifest_sha256' in config and config['manifest_sha256'] != sha(a.manifest):
            raise ValueError('Measured primary manifest changed')

    for number, revision in ((2, '1b65e77'), (3, '4c9f051')):
        full = subprocess.check_output(['git', 'rev-parse', revision], cwd=a.source_root, text=True).strip()
        binary = a.build_root / f'dream-editing-20261206-{number:02}' / 'bin/lego-dream-editor.exe'
        verify_editor_build(binary, manifest, source_revision=full)
        builds[number] = dict(binary=binary, sha256=sha(binary), source_revision=full)

    def server(path, number):
        config = read(path / 'server-launch.json')
        state = read(path / 'status.json')
        source(config)
        if state['success'] is not True or tuple(state['runtime']['placement']) != ('29', '29') or state['runtime']['flash_attention_effective'] != 'enabled':
            raise ValueError('Missing CUDA placement/clean completion')
        expected = {k: v for k, v in manifest['bindings']['files'].items() if k.endswith('.dll')}
        if config['executable_sha256'] != builds[number]['sha256'] or config['model_weight_sha256'] != manifest['bindings']['models']['dream'] or config['runtime_file_sha256'] != expected:
            raise ValueError('Measured worker/model/DLL bytes differ')
        for name in ('server-launch.json', 'status.json', 'native-config.json'):
            remember(path / name)

    def response(request, reply, terminal, *, allow_empty=False):
        nonempty = bool(reply['content'].strip())
        candidate = reply
        if not nonempty:
            if not allow_empty:
                raise ValueError('Unexpected empty dialogue')
            try:
                check_edit_response(request, reply, eos, terminal_eos=terminal)
            except ValueError as exc:
                if 'empty visible' not in str(exc):
                    raise
            else:
                raise ValueError('Empty output was accepted')
            # Audit the remaining canvas/work invariants without classifying this
            # rejected output as usable. Do not mutate the saved response.
            candidate = copy.deepcopy(reply)
            candidate['content'] = '<excluded empty output>'
        structural = check_edit_response(request, candidate, eos, terminal_eos=terminal)
        diffusion = reply['diffusion']
        canvas = diffusion['canvas_ids']
        end = next((i for i, token in enumerate(canvas) if token in eos), len(canvas))
        if diffusion['output_ids'] != canvas[:end] or (not nonempty and end != 0):
            raise ValueError('Visible IDs differ from first-EOS canvas')
        compact = diffusion['compact_prediction']
        sampling = compact.get('sampling', {})
        if request.get('temperature', 0):
            if sampling['algorithm'] != request['sampling_alg'] or sampling['temperature'] != request['temperature'] or sampling['top_p'] != request['top_p'] or sampling['seed'] != request['seed']:
                raise ValueError('Sampling settings changed')
            if sampling['gpu_nucleus_calls'] != diffusion['executed_forwards'] or compact['raw_logit_d2h_bytes'] != 0:
                raise ValueError('Sampling did not stay on GPU for every actual call')
        return dict(**structural, nonempty=nonempty, usable_structure=nonempty,
                    generation_wall_ms=diffusion['generation_wall_ms'],
                    output_sha256=hashlib.sha256(reply['content'].encode()).hexdigest(),
                    raw_logit_d2h_bytes=compact['raw_logit_d2h_bytes'])

    for label, number, expected_count in (('setup-ablation-01', 2, 11), ('origin-recipe-01', 3, 6)):
        block = a.run_root / label
        config, state, rows = (read(block / name) for name in ('config.json', 'status.json', 'responses.json'))
        source(config)
        if state['success'] is not True or not config['gpu_only'] or config['cpu_model_reference_run'] or config['worker_sha256'] != builds[number]['sha256']:
            raise ValueError('Study provenance differs')
        planned = [(group['padding'], condition) for group in config['plan'] for condition in group['conditions']]
        if len(rows) != expected_count or [(row['padding'], row['condition']) for row in rows] != planned:
            raise ValueError('Study differs from frozen complete matrix')
        for group in config['plan']:
            server(block / group['padding'] / 'server', number)
        for row in rows:
            condition, request = row['condition'], row['request']
            expected = {key: condition[key] for key in ('temperature', 'top_p', 'seed', 'steps')}
            for key, value in expected.items():
                if request.get(key, 1 if key == 'top_p' else None) != value:
                    raise ValueError('Request differs from frozen condition')
            if request.get('sampling_alg', 'maskgit_plus') != condition['algorithm']:
                raise ValueError('Request algorithm differs')
            checked = response(request, row['response'], row['padding'] == 'fixed-eos-legacy', allow_empty=True)
            if checked['nonempty'] != row['output_nonempty'] or (row['response']['content'] == config['original']) != row['source_unchanged']:
                raise ValueError('Saved output classification differs')
            results.append(dict(study=label, padding=row['padding'], condition=condition,
                                source_unchanged=row['source_unchanged'], **checked))
        if label == 'origin-recipe-01':
            if not all(row['output_nonempty'] and not row['source_unchanged'] for row in rows) or not same_output(rows[1]['response'], rows[-1]['response']):
                raise ValueError('Origin repeat/nonempty result changed')
        else:
            preceding = read(a.run_root / 'demo-08/cuda-production/response.json')
            if not same_output(preceding, rows[0]['response']):
                raise ValueError('Legacy greedy regression changed')
        for name in ('config.json', 'status.json', 'responses.json'):
            remember(block / name)

    block = a.run_root / 'origin-controls-01'
    source(read(block / 'config.json'))
    state = read(block / 'status.json')
    if state['success'] is not True or state['render_admission']:
        raise ValueError('Origin control status differs')
    server(block / 'server', 3)
    rows = read(block / 'bucket-responses.json')
    buckets = [response(row['request'], row['response'], False)['bucket'] for row in rows]
    if buckets != [16, 32, 64, 96]:
        raise ValueError('Incomplete bucket controls')
    reference, controls = read(block / 'reference-response.json'), read(block / 'controls.json')
    response(reference['request'], reference['response'], False)
    if not controls['success'] or controls['stop_while_paused_http'] != 409 or not controls['pause']['paused'] or not controls['held']['paused'] or controls['pause']['completed_chunks'] != controls['held']['completed_chunks']:
        raise ValueError('Pause/hold/abort gate differs')
    for key in ('resumed', 'recovered'):
        response(reference['request'], controls[key], False)
        if not same_output(reference['response'], controls[key]):
            raise ValueError('Controls changed seeded canvas')
    for name in ('config.json', 'status.json', 'bucket-responses.json', 'reference-response.json', 'controls.json'):
        remember(block / name)

    block = a.run_root / 'demo-11'
    config, example, state = (read(block / name) for name in ('config.json', 'example.json', 'status.json'))
    source(config)
    server(block / 'cuda-production/server', 3)
    reply = read(block / 'cuda-production/response.json')
    request = config['request']
    if state['success'] is not True or not config['gpu_only'] or config['legacy_greedy'] or config['binary_sha256'] != builds[3]['sha256'] or config['origin_qualification_sha256'] != sha(a.run_root / 'origin-controls-01/status.json'):
        raise ValueError('Corrected default is not bound to its GPU qualification')
    if request['prompt_format'] != 'rendered-instruct-template' or request['sampling_alg'] != 'origin' or request['temperature'] != .6 or request['top_p'] != .95 or example['cpu_reference_compared'] or not same_output(reply, example['response']):
        raise ValueError('Corrected high-level GPU default differs')
    results.append(dict(study='demo-11', **response(request, reply, False)))
    for name in ('config.json', 'example.json', 'status.json', 'cuda-production/response.json'):
        remember(block / name)
    atomic_json(a.output, dict(success=True, primary_manifest_sha256=sha(a.manifest),
        builds={str(k): {key: value for key, value in b.items() if key != 'binary'} for k, b in builds.items()},
        source_revisions=sorted(revisions), setup_rows=results,
        ablation_empty_outputs=sum(not row['nonempty'] for row in results if row['study'] == 'setup-ablation-01'),
        origin_recipe_nonempty_changed=6, origin_repeat_exact=True,
        origin_control_buckets=buckets, control_responses_checked=7, pause_hold_resume_abort_recovery=True,
        total_saved_responses_checked=len(results) + 7,
        cpu_model_reference_run=False, semantic_accuracy_scored=False,
        game_scheduler_implemented=False, deadline_finalization_implemented=False, paper_ready=False, files=files))
    print(json.dumps(dict(success=True, saved_responses=len(results) + 7)))


if __name__ == '__main__':
    main()
