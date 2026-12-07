"""Opt-in bucketed native Dream token editor; active primary manifest is unchanged."""
from contextlib import contextmanager
import hashlib
from pathlib import Path
import re
import socket
import subprocess
import time

from ar_backend import startup_metadata
from measure_http import http_json
from model_profiles import dream_transfer_schedule
from native_backend import prepare, sha
from primary_pair import read
from profile_dllm import atomic_json

ROOT = Path(__file__).resolve().parents[1]
BUCKETS = (16, 32, 64, 96)
PASSES = (4, 8, 16, 24, 32, 64, 96)


def bucket_for(length, buckets=BUCKETS, minimum_growth=8):
    if type(length) is not int or length < 1:
        raise ValueError('Positive original token count required')
    if type(minimum_growth) is not int or minimum_growth < 0:
        raise ValueError('Nonnegative integer growth reserve required')
    if not buckets or any(type(n) is not int or not 1 <= n <= 2048 for n in buckets) or list(buckets) != sorted(set(buckets)):
        raise ValueError('Unique sorted positive bounded buckets required')
    required = length + max(minimum_growth, (length + 3) // 4) + 1
    for count in buckets:
        if count >= required:
            return count
    raise ValueError('Dialogue and growth allowance exceed available buckets')


def make_edit_request(tokenizer, dialogue, prompt, *, steps=16, protected_ranges=(), buckets=BUCKETS,
                      temperature=0, top_p=1, sampling_alg='maskgit_plus', seed=1):
    """Low-level request builder; greedy defaults preserve historical numerical tests."""
    if type(steps) is not int or steps not in PASSES:
        raise ValueError('Unsupported editing pass budget')
    if not isinstance(dialogue, str) or not dialogue.strip() or not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('Original dialogue and editing instruction required')
    ids = tokenizer.encode(dialogue, add_special_tokens=False)
    if any(i in tokenizer.all_special_ids for i in ids):
        raise ValueError('Dialogue contains special/control token IDs')
    editable = [True] * len(ids)
    for begin, end in protected_ranges:
        if type(begin) is not int or type(end) is not int or not 0 <= begin < end <= len(ids):
            raise ValueError('Invalid fixed token range')
        editable[begin:end] = [False] * (end - begin)
    count = bucket_for(len(ids), buckets)
    result = dict(prompt=prompt, n_predict=count, steps=steps, temperature=temperature, seed=seed,
                  stream=False, cache_prompt=False, edit=dict(source_ids=ids, editable_mask=editable))
    if temperature or sampling_alg != 'maskgit_plus' or top_p != 1:
        result.update(top_p=top_p, sampling_alg=sampling_alg)
    return result


def make_dialogue_edit_request(tokenizer, dialogue, prompt, *, steps=24, protected_ranges=(), seed=11):
    """Publisher-style development profile: official chat template, origin, T=.6, p=.95.

    Pass count is caller-selected; 24 is a reference setting, not a selected optimum.
    The fixed seed makes development reproducible; quality evaluation must vary seeds.
    Include the original passage in prompt: dialogue supplies canvas constraints,
    and a fully editable canvas initially contains masks rather than source text.
    """
    rendered = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}],
                                             tokenize=False, add_generation_prompt=True)
    request = make_edit_request(tokenizer, dialogue, rendered, steps=steps,
                                protected_ranges=protected_ranges, temperature=.6,
                                top_p=.95, sampling_alg='origin', seed=seed)
    request['prompt_format'] = 'rendered-instruct-template'
    return request


def transfer_tables(buckets=BUCKETS, passes=PASSES):
    bucket_for(1, buckets)
    if not passes or any(type(s) is not int or not 1 <= s <= 2048 for s in passes) or len(set(passes)) != len(passes):
        raise ValueError('Unique bounded pass budgets required')
    return {str(n): {str(s): dream_transfer_schedule(n, s) if n else [0] * s for s in passes}
            for n in range(max(buckets) + 1)}


def origin_probabilities(passes=PASSES):
    import torch
    result = {}
    for steps in passes:
        t = torch.linspace(1, .001, steps + 1, dtype=torch.float32, device='cpu')
        result[str(steps)] = [float(1 - t[i + 1] / t[i]) if i < steps - 1 else 1. for i in range(steps)]
    return result


def counter_uniform(seed, step, position):
    mask = (1 << 64) - 1
    x = (seed ^ (((step + 1) * 0x9e3779b97f4a7c15) & mask) ^ (((position + 1) * 0xd1b54a32d192ed03) & mask)) & mask
    x = ((x ^ (x >> 30)) * 0xbf58476d1ce4e5b9) & mask
    x = ((x ^ (x >> 27)) * 0x94d049bb133111eb) & mask
    x ^= x >> 31
    return ((x >> 11) + .5) / 9007199254740992.


def origin_counts(editable, probabilities, seed):
    remaining = list(editable)
    counts = []
    for step, p in enumerate(probabilities):
        selected = [i for i in remaining if step == len(probabilities) - 1 or counter_uniform(seed ^ 0xa0761d6478bd642f, step, i) < p]
        counts.append(len(selected))
        remaining = [i for i in remaining if i not in selected]
    return counts


def check_edit_response(request, response, eos_ids, *, terminal_eos=None):
    if not isinstance(response.get('content'), str) or not response['content'].strip():
        raise ValueError('Editing returned empty visible dialogue')
    source = request['edit']['source_ids']
    mask = request['edit']['editable_mask']
    reported_terminal = response['diffusion']['editing'].get('terminal_eos_reserved', True)
    if terminal_eos is not None and reported_terminal != (terminal_eos or not any(mask)):
        raise ValueError('Native edit padding policy differs')
    count = bucket_for(len(source))
    any_edit = any(mask)
    editable = [
        i for i in range(count) if (mask[i] if i < len(source) else any_edit and (i < count - 1 or not reported_terminal))]
    fixed = [i for i in range(count) if i not in editable]
    initial = source + [min(eos_ids)] * (count - len(source))
    for i in editable:
        initial[i] = 151666
    diffusion = response['diffusion']
    editing = diffusion['editing']
    canvas = diffusion['canvas_ids']
    sampling = diffusion['compact_prediction'].get('sampling', {})
    if sampling.get('algorithm') == 'origin':
        probabilities = origin_probabilities((request['steps'],))[str(request['steps'])]
        if sampling['origin_transfer_probabilities'] != probabilities:
            raise ValueError('Origin transfer probabilities differ from publisher float32 schedule')
        expected = origin_counts(editable, probabilities, request['seed'])
    else:
        expected = dream_transfer_schedule(len(editable), request['steps']) if editable else [0] * request['steps']
    if diffusion['requested_tokens'] != count or diffusion['transfer_counts'] != expected:
        raise ValueError('Actual editing canvas or transfer schedule differs')
    if editing['initial_canvas_ids'] != initial or editing['source_ids'] != source or editing['editable_positions'] != editable or editing['fixed_positions'] != fixed:
        raise ValueError('Native initialization or fixed/editable map differs')
    if len(canvas) != count or 151666 in canvas or any(canvas[i] != initial[i] for i in fixed):
        raise ValueError('Incomplete edit or changed fixed tokens')
    end = next((i for i, token in enumerate(canvas) if token in eos_ids), count)
    if any(i >= end for i in fixed if i < len(source)):
        raise ValueError('EOS hides fixed source text')
    executed = [i for i, n in enumerate(expected) if n]
    work = diffusion['work_policy']
    if diffusion['executed_forwards'] != len(executed) or work['executed_forward_step_indices'] != executed or work['forward_policy'] != 'skip-no-transfer':
        raise ValueError('Editing actual-forward ledger differs')
    if work['skipped_zero_transfer_step_indices'] != [i for i, n in enumerate(expected) if not n] or work['diagnostic_forced_forward_step_indices']:
        raise ValueError('Editing skipped-step ledger differs')
    remaining = len(editable)
    rows = []
    for n in expected:
        if n:
            rows.append(remaining)
        remaining -= n
    compact = diffusion['compact_prediction']
    if compact['prediction_rows_per_forward'] != rows:
        raise ValueError('Actual masked-row ledger differs')
    if compact['confidence_backend'] == 'cuda-f64' and compact['observed_output_callbacks'] != len(executed):
        raise ValueError('Actual CUDA forward callback count differs')
    if compact['verify_compact'] and compact['verified_steps'] != len(executed):
        raise ValueError('Not every actual editing forward was verified')
    if not editing['complete'] or not editing['fixed_tokens_preserved'] or editing['completion_kind'] != 'normal':
        raise ValueError('Unexpected editor completion status')
    return dict(success=True, bucket=count, editable_positions=len(editable), fixed_positions=len(fixed),
                scheduled_passes=request['steps'], actual_forwards=len(executed))


def verify_editor_build(binary, manifest, *, source_revision=None):
    build = read(binary.parent / 'build-info.json')
    feature = build['editor']
    def source_matches(relative, expected):
        if source_revision is None:
            return sha(ROOT / relative) == expected
        if not re.fullmatch(r'[0-9a-f]{40}', source_revision):
            raise ValueError('Historical source revision must be a full Git SHA')
        blob = subprocess.check_output(['git', 'show', source_revision + ':' + relative], cwd=ROOT)
        candidates = [blob]
        if relative.endswith('.ps1'):
            candidates.append(blob.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n'))
        return any(hashlib.sha256(data).hexdigest() == expected for data in candidates)
    if not source_matches('tools/Build-DreamEditor.ps1', feature['builder_sha256']):
        archived_builder=binary.parent.parent/'build-script.ps1'
        if source_revision is not None or not archived_builder.exists() or sha(archived_builder)!=feature['builder_sha256']:
            raise ValueError('Editor builder changed after compilation without its matching archive')
    for name, digest in feature['source_inputs'].items():
        if not source_matches('tools/' + name, digest):
            raise ValueError('Editor source changed after build: ' + name)
    protocol_sha = feature.get('game_admission_protocol_sha256') or feature['generated_source']['files'].get('LegoGameAdmissionState.h')
    if protocol_sha and not source_matches(
            'scheduler/UnrealEngine/Engine/Source/Runtime/SchedulingSystem/TaskDetector/Public/LegoGameAdmissionState.h',
            protocol_sha):
        raise ValueError('Game admission protocol changed after build')
    for name, digest in feature['generated_source']['files'].items():
        if sha(binary.parent.parent / 'source' / name) != digest:
            raise ValueError('Generated editor source changed: ' + name)
    dlls = {p.name: sha(p) for p in binary.parent.glob('*.dll')}
    expected = {k: v for k, v in manifest['bindings']['files'].items() if k.endswith('.dll')}
    if dlls != expected or dlls != feature['primary_dll_sha256']:
        raise ValueError('Editor runtime differs from original primary DLLs')
    status = read(binary.parent.parent / 'status.json')
    if status['success'] is not True or status['worker_sha256'] != sha(binary):
        raise ValueError('Editor compilation/unit gate missing or worker changed')
    return build


@contextmanager
def editor_server(binary, manifest, directory, *, backend='cuda-f64', verify=False, port=8089,
                  terminal_eos=None, game_admission_mapping=None):
    with socket.socket() as check:
        if check.connect_ex(('127.0.0.1', port)) == 0:
            raise RuntimeError('Port occupied; refusing unrelated server')
    build = verify_editor_build(binary, manifest)
    if terminal_eos is None:
        terminal_eos = not build['editor'].get('publisher_masked_padding', False)
    command = prepare(binary, Path(manifest['models_root']) / 'dream/dream-Q4_K_M.gguf', directory,
                      profile='dream', tokenizer_dir=Path(manifest['sources_root']) / 'dream',
                      tokens=32, steps=16, flash_attention='on', threads=8,
                      max_total_tokens=512, logits_mode='masked', port=port)
    config = read(directory / 'native-config.json')
    config.update(confidence_backend=backend, verify_compact=verify, forward_policy='skip-no-transfer',
                  editor_buckets=list(BUCKETS), editor_steps=list(PASSES), editor_minimum_growth=8,
                  editor_terminal_eos=terminal_eos,
                  editor_origin_transfer_probabilities=origin_probabilities(),
                  editor_transfer_schedules=transfer_tables())
    if game_admission_mapping:
        config.update(game_admission_mapping=game_admission_mapping, game_admission_timeout_ms=10000)
    atomic_json(directory / 'native-config.json', config)
    launch = read(directory / 'server-launch.json')
    launch.update(configuration=config, editor_implementation=build['editor'])
    atomic_json(directory / 'server-launch.json', launch)
    status = dict(success=None, phase='starting')
    atomic_json(directory / 'status.json', status)
    with (directory / 'stdout.log').open('x') as stdout, (directory / 'stderr.log').open('x') as stderr:
        process = subprocess.Popen(command, stdout=stdout, stderr=stderr)
        uri = f'http://127.0.0.1:{port}'
        try:
            deadline = time.monotonic() + 180
            while True:
                try:
                    health = http_json(uri + '/health', timeout=2)
                    if health.get('status') == 'ok':
                        break
                except Exception:
                    pass
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError('Editor startup failed')
                time.sleep(.2)
            runtime = startup_metadata((directory / 'stderr.log').read_text(encoding='utf-8', errors='replace'))
            if tuple(runtime['placement']) != ('29', '29') or runtime['flash_attention_effective'] != 'enabled':
                raise ValueError('Editor placement/attention differs')
            if health['model']['editing']['buckets'] != list(BUCKETS) or health['model']['editing']['allowed_steps'] != list(PASSES) or health['model']['confidence_reduction'] != backend:
                raise ValueError('Editor actual configuration differs')
            if health['model']['editing']['terminal_eos_reserved'] != terminal_eos:
                raise ValueError('Editor actual padding differs')
            status.update(phase='ready', pid=process.pid, runtime=runtime)
            atomic_json(directory / 'status.json', status)
            atomic_json(directory / 'health.json', health)
            yield uri, health
            status.update(success=True, phase='complete')
        except BaseException as exc:
            status.update(success=False, error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            if process.poll() is None:
                try:
                    http_json(uri + '/control', {'action': 'stop'}, timeout=2)
                except Exception:
                    pass
                process.terminate()
            try:
                process.wait(10)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait()
            atomic_json(directory / 'status.json', status)
