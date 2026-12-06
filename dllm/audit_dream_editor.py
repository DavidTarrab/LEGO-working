"""Audit saved editor qualification and preserve every development example."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source-root','run-root','manifest','binary','output'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--gpu-demo',type=Path)
    p.add_argument('--excluded-empty-demo',type=Path)
    p.add_argument('--build-source-revision')
    a=p.parse_args();sys.path.insert(0,str(a.source_root/'dllm'))
    from dream_editor_backend import check_edit_response,verify_editor_build
    from dream_work import same_output
    from model_profiles import PROFILES
    from native_backend import sha
    from primary_pair import read,bindings
    from profile_dllm import atomic_json
    if a.output.exists():raise ValueError('Preserve preceding audit')
    manifest=read(a.manifest);root=a.run_root;qual=root/'qualification-01';cfg=read(qual/'config.json')
    binary=a.binary
    verify_editor_build(binary,manifest,source_revision=a.build_source_revision)
    if bindings(Path(manifest['binary_dir']),Path(manifest['models_root']))!=manifest['bindings']:raise ValueError('Protected runtime/model bytes differ')
    if sha(a.manifest)!=cfg['manifest_sha256'] or sha(binary)!=cfg['binary_sha256']:raise ValueError('Frozen primary manifest or editor changed')
    files={};sources=set()
    def remember(path):files[path.relative_to(root).as_posix()]=sha(path)
    def source_check(config):
        source=config['source'];revision=source['git_revision']
        if source['dirty']:raise ValueError('Dirty measurement source')
        for name,digest in source['source_sha256'].items():
            current=a.source_root/'dllm'/name
            if current.exists() and sha(current)==digest:continue
            blob=subprocess.check_output(['git','show',revision+':dllm/'+name],cwd=a.source_root)
            import hashlib
            if hashlib.sha256(blob).hexdigest()!=digest:raise ValueError('Saved source differs: '+name)
        sources.add(revision)
    def server(block):
        launch=read(block/'server/server-launch.json');state=read(block/'server/status.json')
        source_check(launch)
        if state['success'] is not True or tuple(state['runtime']['placement'])!=('29','29') or state['runtime']['flash_attention_effective']!='enabled':raise ValueError('Server placement or clean completion missing')
        if launch['executable_sha256']!=sha(binary) or launch['model_weight_sha256']!=manifest['bindings']['models']['dream']:raise ValueError('Server executable/weights changed')
        expected={k:v for k,v in manifest['bindings']['files'].items() if k.endswith('.dll')}
        if launch['runtime_file_sha256']!=expected:raise ValueError('Server runtime differs')
        remember(block/'server/server-launch.json');remember(block/'server/status.json')
    source_check(cfg);remember(qual/'config.json');remember(qual/'status.json')
    if read(qual/'status.json')['success'] is not True:raise ValueError('Incomplete structural qualification')
    planned={r['id']:r for r in cfg['planned_cases']};references={};rows_checked=0;max_error=0
    for mode in ('cpu-reference','cuda-verified','cuda-production'):
        block=qual/mode;server(block);rows=read(block/'responses.json')
        if len(rows)!=10 or {r['case_id'] for r in rows}!=set(planned):raise ValueError('Incomplete qualification matrix')
        for row in rows:
            case=planned[row['case_id']]
            if row['request']!=case['request']:raise ValueError('Frozen request differs')
            check_edit_response(row['request'],row['response'],set(PROFILES['dream']['eos_ids']))
            if mode=='cpu-reference':references[row['case_id']]=row['response']
            elif not same_output(references[row['case_id']],row['response']):raise ValueError('CPU/CUDA output differs')
            if row['case_id']=='identity-no-forward' and (row['response']['content']!=case['original'] or row['response']['diffusion']['executed_forwards']!=0):raise ValueError('Identity edit changed source or ran model')
            max_error=max(max_error,row['response']['diffusion']['compact_prediction']['maximum_confidence_abs_error']);rows_checked+=1
        remember(block/'responses.json')
    control=read(qual/'cuda-production/controls.json')
    if control['success'] is not True or control['stop_while_paused_http']!=409 or not control['pause']['paused'] or not control['held']['paused'] or control['pause']['completed_chunks']!=control['held']['completed_chunks']:raise ValueError('Editing control gate differs')
    request=planned['saria-preselected']['request']
    for key in ('resumed','recovered'):
        check_edit_response(request,control[key],set(PROFILES['dream']['eos_ids']))
        if not same_output(references['saria-preselected'],control[key]):raise ValueError('Control recovery changed output')
    if read(qual/'cuda-production/tokenizer-check.json')['match'] is not True:raise ValueError('Tokenizer check missing')
    invalid=read(qual/'cuda-production/invalid-requests.json')
    if len(invalid)!=4 or any(r['http_status']!=400 for r in invalid):raise ValueError('Invalid requests accepted')
    for name in ('controls.json','tokenizer-check.json','invalid-requests.json'):remember(qual/'cuda-production'/name)
    initial=read(qual/'example.json')
    if initial['original']!=initial['edited_angry']:raise ValueError('Initial unchanged example not retained')
    remember(qual/'example.json');examples=[]
    for label in ('demo-02','demo-04','demo-05','demo-06'):
        block=root/label;config=read(block/'config.json');source_check(config)
        if read(block/'status.json')['success'] is not True:raise ValueError('Incomplete demonstration')
        reference=None
        for mode in ('cpu-reference','cuda-verified','cuda-production'):
            server(block/mode);response=read(block/mode/'response.json')
            check_edit_response(config['request'],response,set(PROFILES['dream']['eos_ids']))
            if reference is None:reference=response
            elif not same_output(reference,response):raise ValueError('Demonstration CUDA/CPU differs')
            remember(block/mode/'response.json');rows_checked+=1
        example=read(block/'example.json')
        if not same_output(reference,example['response']):raise ValueError('Published example differs from saved model output')
        examples.append(dict(attempt=label,case_id=example['case_id'],source_unchanged=example['original']==example['edited_angry'],
                             original_sha256=__import__('hashlib').sha256(example['original'].encode()).hexdigest(),
                             output_sha256=__import__('hashlib').sha256(example['edited_angry'].encode()).hexdigest(),
                             bucket=example['structural_check']['bucket'],actual_forwards=example['structural_check']['actual_forwards']))
        for name in ('config.json','status.json','example.json'):remember(block/name)
    paired_rows=rows_checked;gpu_rows=0
    if a.gpu_demo:
        block=a.gpu_demo;config=read(block/'config.json');state=read(block/'status.json');source_check(config)
        if state['success'] is not True or config.get('gpu_only') is not True or len(state['completed'])!=1 or state['completed'][0]['cpu_reference_compared'] is not False:raise ValueError('GPU-only development provenance differs')
        server(block/'cuda-production');response=read(block/'cuda-production/response.json')
        check_edit_response(config['request'],response,set(PROFILES['dream']['eos_ids']))
        example=read(block/'example.json')
        if example['cpu_reference_compared'] is not False or not same_output(response,example['response']):raise ValueError('GPU example differs or falsely claims CPU reference')
        for name in ('config.json','status.json','example.json','cuda-production/response.json'):remember(block/name)
        rows_checked+=1;gpu_rows=1
    excluded=[]
    if a.excluded_empty_demo:
        block=a.excluded_empty_demo;config=read(block/'config.json');source_check(config)
        server(block/'cuda-production');response=read(block/'cuda-production/response.json')
        if response['content'].strip() or response['diffusion']['unresolved_masks']!=0:raise ValueError('Excluded empty output differs')
        try:check_edit_response(config['request'],response,set(PROFILES['dream']['eos_ids']))
        except ValueError as exc:
            if 'empty visible' not in str(exc):raise
        else:raise ValueError('Empty output acceptance gate did not reject')
        excluded.append(dict(attempt=block.name,reason='Empty visible dialogue despite mask-complete canvas',usable_edit=False))
        for name in ('config.json','status.json','example.json','cuda-production/response.json'):remember(block/name)
    atomic_json(a.output,dict(success=True,worker_sha256=sha(binary),manifest_sha256=sha(a.manifest),
        source_revisions=sorted(sources),retained_response_rows=rows_checked,qualification_response_rows=30,
        maximum_verified_qualification_confidence_error=max_error,all_fixed_tokens_preserved=True,
        identity_zero_forward_verified=True,all_compared_cpu_cuda_canvases_ids_contents_match=True,
        paired_response_rows=paired_rows,gpu_only_development_response_rows=gpu_rows,
        excluded_outputs=excluded,
        pause_resume_stop_recovery=True,invalid_requests_rejected=4,examples=examples,files=files,
        semantic_accuracy_scored=False,deadline_finalization_implemented=False,game_scheduler_implemented=False,paper_ready=False,
        scope='Saved native structural/numerical/input/runtime/control evidence; all development attempts retained. No semantic-quality or comparative performance claim.'))
    print(json.dumps(dict(success=True,response_rows=rows_checked)))


if __name__=='__main__':main()
