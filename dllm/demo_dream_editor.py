"""Run a documented follow-up example after structural editor qualification."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from controlled_baseline import require_clean
from dream_editor_backend import check_edit_response, editor_server, make_dialogue_edit_request, make_edit_request
from dream_work import same_output
from measure_http import http_json
from model_profiles import PROFILES
from native_backend import sha
from primary_pair import read
from profile_dllm import atomic_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('binary', 'manifest', 'dataset', 'qualification', 'output-dir'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--protection', choices=('item-name', 'none'), default='item-name')
    p.add_argument('--preceding-demo', type=Path)
    p.add_argument('--case-id', default='oot-saria-0882-angry')
    p.add_argument('--explicit-anger', action='store_true')
    p.add_argument('--gpu-only', action='store_true')
    p.add_argument('--with-cpu-reference', action='store_false', dest='gpu_only')
    p.add_argument('--legacy-greedy', action='store_true')
    p.add_argument('--origin-qualification', type=Path)
    p.set_defaults(gpu_only=True)
    p.add_argument('--steps', type=int, choices=(16, 24, 32, 64, 96), default=24)
    p.add_argument('--protect-token-range', type=int, nargs=2, action='append')
    a = p.parse_args()
    if not a.gpu_only and not a.legacy_greedy:
        p.error('CPU-model reference mode is only supported for the legacy greedy sampler')
    source = require_clean()
    if read(a.qualification / 'status.json')['success'] is not True:
        raise ValueError('Complete structural qualification required')
    if a.legacy_greedy:
        if read(a.qualification / 'config.json')['binary_sha256'] != sha(a.binary):
            raise ValueError('Qualified legacy editor worker changed')
    elif not a.origin_qualification or read(a.origin_qualification / 'status.json')['success'] is not True or read(a.origin_qualification / 'config.json')['worker_sha256'] != sha(a.binary):
        raise ValueError('Require matching completed GPU origin/control qualification')
    previous = read(a.qualification / 'example.json')
    if previous['original'] != previous['edited_angry']:
        raise ValueError('Follow-up protocol requires retained unchanged first example')
    manifest = read(a.manifest)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(Path(manifest['sources_root']) / 'dream'),
                                              trust_remote_code=True, local_files_only=True)
    case = next(c for c in read(a.dataset / 'editing-workload.json')['cases']
                if c['id'] == a.case_id)
    prompt = ("Rewrite the following line as Saria speaking angrily to Link. "
              "She is irritated with his careless attitude toward her ocarina. "
              "Make her anger obvious through a direct rebuke or sharp question. "
              "Keep the reference to her ocarina. Do not copy the original unchanged. "
              "Return only one or two complete dialogue sentences.\nOriginal:\n"
              + case['original_dialogue'])
    if a.case_id == 'oot-saria-0709-angry':
        prompt = ("Saria recognizes Link but is angry with him. Rewrite her cheerful greeting "
                  "as a sharp, irritated greeting or rebuke addressed to Link. "
                  "Keep Link's name. Return only ONE short spoken line, with no explanation.\n"
                  "Original greeting:\n" + case['original_dialogue'])
    elif a.case_id != 'oot-saria-0882-angry':
        prompt = (case['prompt'] + '\nMake Saria sound clearly irritated and scolding toward Link. '
                  'Keep the locations, important information and gameplay instructions. '
                  'Write a complete passage of approximately the original length.')
    if a.explicit_anger:
        prompt = "The edited spoken line must explicitly use the word angry to express Saria's emotion.\n" + prompt
    protected = ((7, 10),) if a.protection == 'item-name' else ()
    if a.protect_token_range:
        protected = tuple(tuple(r) for r in a.protect_token_range)
    factory = make_edit_request if a.legacy_greedy else make_dialogue_edit_request
    request = factory(tokenizer, case['original_dialogue'], prompt,
                      steps=a.steps, protected_ranges=protected)
    predecessor = None
    if a.preceding_demo:
        predecessor = read(a.preceding_demo / 'example.json')
        if a.case_id == 'oot-saria-0882-angry' and predecessor['edited_angry'] != predecessor['original']:
            raise ValueError('Full rewrite amendment expects the retained unchanged constrained edit')
    a.output_dir.mkdir(parents=True, exist_ok=False)
    state = dict(success=None, phase='starting', completed=[])
    atomic_json(a.output_dir / 'config.json', dict(source=source, binary_sha256=sha(a.binary),
        manifest_sha256=sha(a.manifest), dataset_manifest_sha256=sha(a.dataset / 'manifest.json'),
        preceding_qualification_sha256=sha(a.qualification / 'status.json'),
        preceding_example_sha256=sha(a.qualification / 'example.json'),
        origin_qualification_sha256=sha(a.origin_qualification / 'status.json') if a.origin_qualification else None,
        case_id=case['id'], request=request, protected_source_ranges=list(protected),
        preceding_demo_example_sha256=sha(a.preceding_demo / 'example.json') if predecessor else None,
        amendment=('First demonstration retained the original wording. This development follow-up '
                   + ('fixes only the item name and strengthens the anger instruction.' if protected else
                      'allows the entire line to change because fixed-position item-name infilling also reproduced the source.')
                   + ' All preceding outputs are retained. No benchmark accuracy selection or speedup claim.'),
        development_case_changed=a.case_id != 'oot-saria-0882-angry',
        explicit_emotion_word_requested=a.explicit_anger, gpu_only=a.gpu_only,
        legacy_greedy=a.legacy_greedy,
        cpu_reference_comparison_planned=not a.gpu_only))
    atomic_json(a.output_dir / 'status.json', state)
    reference = None
    try:
        modes = ([('cuda-production', 'cuda-f64', False)] if a.gpu_only else
                 [('cpu-reference', 'cpu', False), ('cuda-verified', 'cuda-f64', True),
                  ('cuda-production', 'cuda-f64', False)])
        for label, backend, verify in modes:
            state['phase'] = label
            atomic_json(a.output_dir / 'status.json', state)
            print(json.dumps(dict(phase=label)), flush=True)
            with editor_server(a.binary, manifest, a.output_dir / label / 'server',
                               backend=backend, verify=verify) as (uri, health):
                response = http_json(uri + '/completion', request)
                atomic_json(a.output_dir / label / 'response.json', response)
                check = check_edit_response(request, response, set(PROFILES['dream']['eos_ids']))
                if reference is None:
                    reference = response
                elif not same_output(reference, response):
                    raise ValueError('Follow-up CPU/CUDA outputs differ')
                if label == 'cuda-production':
                    atomic_json(a.output_dir / 'example.json', dict(case_id=case['id'],
                        original=case['original_dialogue'], edited_angry=response['content'],
                        request=request, response=response, structural_check=check,
                        preceding_unchanged_example_preserved=True, accuracy_scored=False,
                        development_case_changed=a.case_id != 'oot-saria-0882-angry',
                        cpu_reference_compared=not a.gpu_only,
                        scope='Development example after an explicitly documented prompt/edit-mask amendment; not an independent quality result or comparative timing.'))
            state['completed'].append(dict(mode=label, cpu_reference_compared=not a.gpu_only,
                                            exact_reference_match=None if a.gpu_only else True))
            atomic_json(a.output_dir / 'status.json', state)
        state.update(success=True, phase='complete', paper_ready=False)
    except BaseException as exc:
        state.update(success=False, error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        atomic_json(a.output_dir / 'status.json', state)


if __name__ == '__main__':
    main()
