"""Owned post-activation serve-context smoke; no comparative timing claim."""
import argparse
import json
from pathlib import Path
import sys
import urllib.error


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','manifest','study','output-dir'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();sys.path.insert(0,str(a.source/'dllm'))
    from primary_pair import read,bindings,SETTINGS,diffusion_server
    from native_backend import sha
    from ar_backend import ar_server
    from controlled_baseline import require_clean
    from measure_http import http_json
    from profile_dllm import atomic_json
    from response_contract import load_workload
    source=require_clean();m=read(a.manifest);study=read(a.study);selection=read(Path(study['selection']))
    if m['settings_sha256']!=sha(SETTINGS) or m['settings']!=read(SETTINGS):raise ValueError('Active settings differ')
    if bindings(Path(m['binary_dir']),Path(m['models_root']))!=m['bindings']:raise ValueError('Model/runtime bytes changed')
    d=m['settings']['diffusion']
    if (d['positions'],d['steps'],d['supported_steps'])!=(32,32,[4,8,16,32]):raise ValueError('Unexpected fixed/default/enabled budget')
    a.output_dir.mkdir(parents=True,exist_ok=False)
    status=dict(success=None,phase='dream');atomic_json(a.output_dir/'status.json',status)
    try:
        config=read(Path(study['step_qualification'])/'config.json');workload,_=load_workload(Path(config['workload']));case=workload['cases'][0]
        refs={int(s):{r['case_id']:r['response'] for r in read(Path(path))} for s,path in config['reference_files'].items()}
        dream=[]
        with diffusion_server(m,a.output_dir/'dream/server') as (uri,health):
            if health['model']['fixed_positions']!=32 or health['model']['allowed_steps']!=[4,8,16,32] or health['model']['confidence_reduction']!='cuda-f64':raise ValueError('Default primary service does not use qualified static CUDA sampler')
            for steps in (None,4,8,16,32):
                body=dict(prompt=case['prompt'],temperature=0,seed=1,stream=False,cache_prompt=False)
                if steps is not None:body.update(n_predict=32,steps=steps)
                response=http_json(uri+'/completion',body);expected=refs[32 if steps is None else steps][case['id']]
                if any(response['diffusion'][key]!=expected['diffusion'][key] for key in ('canvas_ids','output_ids','transfer_counts')) or response['content']!=expected['content']:raise ValueError('Activated default or selectable pass output differs')
                dream.append(dict(request=body,response=response));atomic_json(a.output_dir/'dream/responses.json',dream)
            try:http_json(uri+'/completion',dict(prompt=case['prompt'],n_predict=64,steps=32))
            except urllib.error.HTTPError as exc:
                if exc.code!=400:raise
            else:raise ValueError('Activated primary service accepted mutable positions')
        status['phase']='qwen';atomic_json(a.output_dir/'status.json',status)
        original=read(Path(study['reference_manifest']));old_qwen=Path(original['qualification'])/'qwen'
        plan=read(old_qwen/'request-plan.json');request=plan['cases'][0];expected=next(r['response'] for r in read(old_qwen/'responses.json') if r['case_id']==request['case_id'])
        settings=m['settings']
        with ar_server(Path(m['binary_dir'])/'llama-server.exe',Path(m['models_root'])/'qwen/qwen-Q4_K_M.gguf',a.output_dir/'qwen/server',
            context=settings['context'],threads=settings['threads'],flash_attention=settings['ar']['flash_attention']) as (uri,health):
            response=http_json(uri+'/completion',request['request'])
            if response['tokens']!=expected['tokens'] or response['content']!=expected['content'] or response['timings']['cache_n']!=0:raise ValueError('Unchanged AR default output/cache differs')
            atomic_json(a.output_dir/'qwen/response.json',response)
        atomic_json(a.output_dir/'config.json',dict(source=source,manifest_sha256=sha(a.manifest),study_sha256=sha(a.study),selection_sha256=sha(Path(study['selection'])),
            scope='Actual default primary serve contexts, omitted/default and explicit step budgets, static-canvas rejection, unchanged AR output with cold prompt cache. No new performance measurement.'))
        status.update(success=True,phase='complete',dream_requests=5,qwen_requests=1,static_positions_rejected=True)
    except BaseException as exc:status.update(success=False,error=f'{type(exc).__name__}: {exc}');raise
    finally:atomic_json(a.output_dir/'status.json',status)


if __name__=='__main__':main()
