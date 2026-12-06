"""GPU-only setup ablation informed by Dream's official sampler and EOS guidance."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from controlled_baseline import require_clean
from dream_editor_backend import check_edit_response, editor_server, make_edit_request
from dream_work import same_output
from measure_http import http_json
from model_profiles import PROFILES
from native_backend import sha
from primary_pair import bindings, read
from profile_dllm import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('binary','manifest','dataset','previous-empty-demo','output-dir'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--origin-recipe',action='store_true')
    a=p.parse_args();source=require_clean();manifest=read(a.manifest)
    if bindings(Path(manifest['binary_dir']),Path(manifest['models_root']))!=manifest['bindings']:
        raise ValueError('Protected runtime/model bytes changed')
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(Path(manifest['sources_root'])/'dream'),trust_remote_code=True,local_files_only=True)
    case=next(c for c in read(a.dataset/'editing-workload.json')['cases'] if c['id']=='oot-saria-0876-angry')
    preceding=read(a.previous_empty_demo/'example.json')
    old_request=preceding['request'];original=case['original_dialogue']
    if preceding['original']!=original or preceding['response']['content']!='':raise ValueError('Wrong preceding empty example')
    clear_prompt=("Saria is angry that Link kept her waiting. Rewrite her dialogue in an irritated, scolding voice. "
                  "Preserve every location, relationship detail and instruction about music and the forest spirits. "
                  "Write a complete passage of similar length. Return only Saria's dialogue.\n\nOriginal dialogue:\n"+original)
    conditions=[
        dict(id='legacy-greedy',temperature=0,top_p=1,algorithm='maskgit_plus',seed=1,prompt='legacy',steps=24),
        dict(id='legacy-prompt-entropy02',temperature=.2,top_p=.95,algorithm='entropy',seed=11,prompt='legacy',steps=24),
        dict(id='legacy-prompt-entropy06',temperature=.6,top_p=.95,algorithm='entropy',seed=11,prompt='legacy',steps=24),
        dict(id='legacy-prompt-entropy10',temperature=1.,top_p=.95,algorithm='entropy',seed=11,prompt='legacy',steps=24),
        dict(id='legacy-prompt-maskgit06',temperature=.6,top_p=.95,algorithm='maskgit_plus',seed=11,prompt='legacy',steps=24),
    ]
    conditions += [dict(id=f'clear-entropy06-seed{seed}',temperature=.6,top_p=.95,algorithm='entropy',seed=seed,prompt='official-template-clear',steps=24) for seed in (11,22,33)]
    conditions.append(dict(id='clear-entropy06-96pass',temperature=.6,top_p=.95,algorithm='entropy',seed=11,prompt='official-template-clear',steps=96))
    plan=[dict(padding='fixed-eos-legacy',conditions=[conditions[0],conditions[2]]),dict(padding='publisher-masked',conditions=conditions)]
    if a.origin_recipe:
        conditions=[dict(id='origin-legacy-prompt',temperature=.6,top_p=.95,algorithm='origin',seed=11,prompt='legacy',steps=24)]
        conditions += [dict(id=f'origin-clear-seed{seed}',temperature=.6,top_p=.95,algorithm='origin',seed=seed,prompt='official-template-clear',steps=24) for seed in (11,22,33)]
        conditions.append(dict(id='origin-clear-96pass',temperature=.6,top_p=.95,algorithm='origin',seed=11,prompt='official-template-clear',steps=96))
        conditions.append(dict(conditions[1],id='origin-clear-seed11-repeat'))
        plan=[dict(padding='publisher-masked',conditions=conditions)]
    a.output_dir.mkdir(parents=True,exist_ok=False)
    atomic_json(a.output_dir/'config.json',dict(source=source,worker_sha256=sha(a.binary),manifest_sha256=sha(a.manifest),
        dataset_manifest_sha256=sha(a.dataset/'manifest.json'),preceding_empty_example_sha256=sha(a.previous_empty_demo/'example.json'),
        case_id=case['id'],original=original,clear_prompt=clear_prompt,plan=plan,
        official_sources=['https://github.com/DreamLM/Dream/blob/main/README.md','https://github.com/DreamLM/Dream/blob/main/demo_token_control.py',
                          'https://github.com/DreamLM/Dream/issues/5#issuecomment-2782998812'],
        gpu_only=True,cpu_model_reference_run=False,
        numerical_scope='Same Q4_K_M CUDA model. Stochastic FP64 nucleus/entropy uses a counter RNG, not publisher Torch RNG or output-ID equivalence.',
        scope='Predeclared development setup ablation; all outputs retained, no accuracy or comparative latency benchmark.'))
    state=dict(success=None,phase='starting',completed=[]);atomic_json(a.output_dir/'status.json',state)
    all_rows=[];repeat_reference=None
    try:
        for group in plan:
            padding=group['padding'];terminal=padding=='fixed-eos-legacy';state['phase']=padding
            atomic_json(a.output_dir/'status.json',state)
            with editor_server(a.binary,manifest,a.output_dir/padding/'server',terminal_eos=terminal) as (uri,health):
                for condition in group['conditions']:
                    state['phase']=padding+'/'+condition['id'];atomic_json(a.output_dir/'status.json',state)
                    print(json.dumps(dict(phase=state['phase'])),flush=True)
                    prompt=old_request['prompt'] if condition['prompt']=='legacy' else clear_prompt
                    request=make_edit_request(tokenizer,original,prompt,steps=condition['steps'],
                        temperature=condition['temperature'],top_p=condition['top_p'],sampling_alg=condition['algorithm'],seed=condition['seed'])
                    if condition['prompt']=='official-template-clear':
                        rendered=tokenizer.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True)
                        request.update(prompt=rendered,prompt_format='rendered-instruct-template')
                    response=http_json(uri+'/completion',request)
                    row=dict(padding=padding,condition=condition,request=request,response=response,
                             output_nonempty=bool(response['content'].strip()),source_unchanged=response['content']==original)
                    all_rows.append(row);atomic_json(a.output_dir/'responses.json',all_rows)
                    try:row['structure']=check_edit_response(request,response,set(PROFILES['dream']['eos_ids']),terminal_eos=terminal)
                    except ValueError as exc:
                        if 'empty visible' not in str(exc):raise
                        row['structure']=dict(success=False,reason='empty visible dialogue')
                    sampling=response['diffusion']['compact_prediction']['sampling']
                    if (sampling['temperature'],sampling['top_p'],sampling['algorithm'],sampling['seed'])!=(condition['temperature'],condition['top_p'],condition['algorithm'],condition['seed']):
                        raise ValueError('Actual sampling configuration differs')
                    if condition['temperature']>0 and sampling['gpu_nucleus_calls']!=response['diffusion']['executed_forwards']:
                        raise ValueError('GPU sampling did not execute for every forward')
                    if padding=='fixed-eos-legacy' and condition['id']=='legacy-greedy' and not same_output(preceding['response'],response):
                        raise ValueError('New worker changed legacy greedy baseline')
                    if condition['prompt']=='official-template-clear':
                        expected_ids=tokenizer.encode(request['prompt'],add_special_tokens=False)
                        if len(expected_ids)!=response['diffusion']['prompt_tokens']:raise ValueError('Official rendered prompt length differs')
                        row['formatted_prompt_ids']=expected_ids
                    if condition['id']=='origin-clear-seed11':repeat_reference=response
                    if condition['id']=='origin-clear-seed11-repeat' and not same_output(repeat_reference,response):
                        raise ValueError('Seeded origin sampling changed across requests')
                    atomic_json(a.output_dir/'responses.json',all_rows)
                    state['completed'].append(dict(padding=padding,id=condition['id'],nonempty=row['output_nonempty'],source_unchanged=row['source_unchanged']))
                    atomic_json(a.output_dir/'status.json',state)
        state.update(success=True,phase='complete',paper_ready=False)
    except BaseException as exc:
        state.update(success=False,error=f'{type(exc).__name__}: {exc}')
        raise
    finally:atomic_json(a.output_dir/'status.json',state)


if __name__=='__main__':main()
