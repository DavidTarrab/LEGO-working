"""Activate or serve the qualified dense Dream/Qwen primary pair.

The private runtime manifest is created only after successful migration checks.
Historical Llama/MoE experiment freezes are never rewritten or reused.
"""
import argparse
import json
import os
from pathlib import Path
import time

from ar_backend import ar_server
from native_backend import native_server, sha
from profile_dllm import atomic_json, source_manifest

SETTINGS=Path(__file__).parent/'configs/primary_pair.json'


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def bindings(binary_dir,models_root):
    return {'files':{p.name:sha(p) for p in sorted(binary_dir.iterdir()) if p.suffix.lower() in ('.exe','.dll') or p.name=='build-info.json'},
            'models':{name:sha(models_root/name/(name+'-Q4_K_M.gguf')) for name in ('dream','qwen')}}


def diffusion_server(manifest,directory,*,port=8087):
    settings=manifest['settings'];diffusion=settings['diffusion'];backend=diffusion.get('confidence_backend','cpu')
    if backend=='cuda-f64':
        from dream_compact_backend import compact_server
        feature=manifest.get('optimization',{})
        if feature.get('qualified') is not True:raise ValueError('Compact primary sampler is not qualified')
        binary=Path(feature['binary']);gate=Path(feature['qualification'])
        if sha(binary)!=feature['worker_sha256'] or sha(gate/'status.json')!=feature['qualification_status_sha256'] or read(gate/'status.json')['success'] is not True:
            raise ValueError('Compact primary qualification changed')
        if feature.get('qualification_config_sha256') and sha(gate/'config.json')!=feature['qualification_config_sha256']:raise ValueError('Compact primary qualification configuration changed')
        config=read(gate/'config.json')
        if (config['positions'],config['steps'])!=(diffusion['positions'],diffusion['steps']):raise ValueError('Compact primary budget changed')
        if (settings['context'],settings['threads'],diffusion['flash_attention'],diffusion['logits_mode'])!=(512,8,'on','masked'):
            raise ValueError('Compact primary settings differ from qualification')
        extra={}
        policy=diffusion.get('forward_policy','preserve')
        if policy!='preserve':
            if policy!='skip-no-transfer':raise ValueError('Unsupported primary forward policy')
            if not feature.get('execution_qualification') or not feature.get('execution_qualification_status_sha256') or not feature.get('execution_qualification_config_sha256'):raise ValueError('Forward-elision qualification is missing')
            execution_gate=Path(feature['execution_qualification'])
            if sha(execution_gate/'status.json')!=feature['execution_qualification_status_sha256'] or sha(execution_gate/'config.json')!=feature['execution_qualification_config_sha256'] or read(execution_gate/'status.json')['success'] is not True:raise ValueError('Forward-elision qualification changed')
            execution_config=read(execution_gate/'config.json')
            if execution_config['worker_sha256']!=feature['worker_sha256'] or (execution_config['positions'],execution_config['steps'],execution_config['forward_policy'])!=(diffusion['positions'],diffusion['steps'],policy):raise ValueError('Forward-elision budget/policy differs from qualification')
            extra['forward_policy']=policy
        if 'supported_steps' in diffusion:
            if not feature.get('step_qualification') or not feature.get('step_qualification_status_sha256'):raise ValueError('Adjustable-pass qualification is missing')
            step_gate=Path(feature['step_qualification'])
            if sha(step_gate/'status.json')!=feature['step_qualification_status_sha256'] or read(step_gate/'status.json')['success'] is not True:raise ValueError('Adjustable-pass qualification changed')
            if feature.get('step_qualification_config_sha256') and sha(step_gate/'config.json')!=feature['step_qualification_config_sha256']:raise ValueError('Adjustable-pass qualification configuration changed')
            step_config=read(step_gate/'config.json')
            if step_config['worker_sha256']!=feature['worker_sha256'] or (step_config['positions'],step_config['default_steps'],step_config['supported_steps'])!=(diffusion['positions'],diffusion['steps'],diffusion['supported_steps']):raise ValueError('Enabled pass budgets differ from qualification')
            if policy!='preserve' and step_config.get('forward_policy')!=policy:raise ValueError('Mixed-pass gate did not qualify this forward policy')
            extra['allowed_steps']=diffusion['supported_steps']
        return compact_server(binary,manifest,directory,positions=diffusion['positions'],steps=diffusion['steps'],port=port,**extra)
    if backend!='cpu':raise ValueError('Unsupported primary confidence backend')
    return native_server(Path(manifest['binary_dir'])/'lego-diffusion-worker.exe',Path(manifest['models_root'])/'dream/dream-Q4_K_M.gguf',directory,
        profile='dream',tokenizer_dir=Path(manifest['sources_root'])/'dream',port=port,max_total_tokens=settings['context'],threads=settings['threads'],
        tokens=diffusion['positions'],steps=diffusion['steps'],flash_attention=diffusion['flash_attention'],logits_mode=diffusion['logits_mode'])


def activate(args):
    state=read(args.qualification/'status.json');config=read(args.qualification/'config.json')
    settings=read(SETTINGS)
    if state['success'] is not True or state['phase']!='complete' or config['source']['dirty'] or config['settings']!=settings:
        raise ValueError('Require successful clean-source qualification of the current primary settings')
    if len(state['completed'])!=2 or any(r['complete']!=r['actions'] for r in state['completed']):
        raise ValueError('Primary migration requires every calibration response to be fully formed and naturally ended')
    if read(args.qualification/'dream/controls.json')['success'] is not True or read(args.qualification/'dream/sampler-validation.json')['success'] is not True:
        raise ValueError('Dream sampler/control qualification missing')
    qwen_inputs=read(args.qualification/'qwen/tokenizer-checks.json')
    dream_inputs=read(args.qualification/'dream/tokenizer-checks.json')
    shared_inputs=[(r['case_id'],r['hf_ids'],r['native_ids']) for r in qwen_inputs]==[(r['case_id'],r['hf_ids'],r['native_ids']) for r in dream_inputs]
    if not shared_inputs or not qwen_inputs or not all(r['match'] and r['hf_ids']==r['native_ids'] for r in qwen_inputs+dream_inputs):
        raise ValueError('Qualified primary tokenized inputs differ')
    current=bindings(args.binary_dir,args.models_root)
    for name in ('qwen','dream'):
        launch=read(args.qualification/name/'server/server-launch.json')
        executable='llama-server.exe' if name=='qwen' else 'lego-diffusion-worker.exe'
        if launch['model_weight_sha256']!=current['models'][name] or launch['executable_sha256']!=current['files'][executable]:
            raise ValueError('Model/binary changed after qualification')
        if launch['runtime_file_sha256']!={p.name:sha(p) for p in sorted(args.binary_dir.glob('*.dll'))}:
            raise ValueError('Runtime libraries changed after qualification')
    if args.manifest.exists():raise ValueError('Preserve the previous primary manifest; choose a new manifest explicitly')
    atomic_json(args.manifest,{'schema_version':1,'pair':settings['pair'],'settings_sha256':sha(SETTINGS),
        'activation_source':source_manifest(),
        'settings':settings,'binary_dir':str(args.binary_dir.resolve()),'models_root':str(args.models_root.resolve()),
        'sources_root':str(args.sources_root.resolve()),'bindings':current,'qualification':str(args.qualification.resolve()),
        'qualification_status_sha256':sha(args.qualification/'status.json'),'migration_qualified':True,
        'calibration_scores':[r|{'shared_prompt_ids_match':True} for r in state['completed']],
        'shared_prompt_ids_match':True,'heldout_quality_qualified':False,'paper_ready':False,
        'scope':'New primary dense pair. Scheduling/admission and fresh blind response quality remain separate milestones.'})
    print(json.dumps({'activated':True,'pair':settings['pair'],'paper_ready':False}))


def serve(args):
    manifest=read(args.manifest)
    if manifest['migration_qualified'] is not True or manifest['settings_sha256']!=sha(SETTINGS):raise ValueError('Primary manifest/settings not qualified')
    binary=Path(manifest['binary_dir']);models=Path(manifest['models_root']);sources=Path(manifest['sources_root'])
    if bindings(binary,models)!=manifest['bindings']:raise ValueError('Qualified primary runtime/model bytes changed')
    settings=manifest['settings'];args.output_dir.parent.mkdir(parents=True,exist_ok=True)
    launch=(ar_server(binary/'llama-server.exe',models/'qwen/qwen-Q4_K_M.gguf',args.output_dir,
                      port=args.port,context=settings['context'],threads=settings['threads'],flash_attention=settings['ar']['flash_attention'])
            if args.architecture=='ar' else diffusion_server(manifest,args.output_dir,port=args.port))
    with launch as (uri,health):
        print(json.dumps({'ready':True,'architecture':args.architecture,'pair':settings['pair'],'server':uri}),flush=True)
        try:
            while True:time.sleep(30)
        except KeyboardInterrupt:pass


def main():
    p=argparse.ArgumentParser(description=__doc__)
    storage=Path(os.environ.get('LEGO_STORAGE_ROOT',Path(__file__).resolve().parents[1]/'local'))
    p.add_argument('--manifest',type=Path,default=storage/'models/primary-pair.json')
    sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('activate')
    for key in ('qualification','binary-dir','models-root','sources-root'):a.add_argument('--'+key,type=Path,required=True)
    a.set_defaults(function=activate)
    a=sub.add_parser('serve');a.add_argument('--architecture',choices=('ar','diffusion'),required=True)
    a.add_argument('--output-dir',type=Path,required=True);a.add_argument('--port',type=int,default=8087);a.set_defaults(function=serve)
    args=p.parse_args();args.function(args)


if __name__=='__main__':main()
