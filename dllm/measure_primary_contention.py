"""Hash-bound dense-pair unrestricted contention; no renderer admission policy."""
import argparse
import ctypes
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

from ar_backend import ar_server
from benchmark_native_migration import gpu_trace
from controlled_baseline import require_clean,verify_offered_pair,capture_source_bindings
from controlled_game import package_bindings,powershell,audit_trial,verify_model_control
from measure_http import measure
from native_backend import native_server,sha
from primary_pair import read,bindings,SETTINGS,diffusion_server
from profile_dllm import atomic_json

ROOT=Path(__file__).resolve().parents[1]
WORKLOAD=ROOT/'dllm/workloads/fighter_controlled_calibration_v4_three_shot.json'

def cells(rounds):
    names=['render','ar','dream']
    return [{'round':r+1,'architecture':names[(i+r)%3],'case_order_seed':2026120200+r,
             'label':f'r{r+1:02}-'+names[(i+r)%3]} for r in range(rounds) for i in range(3)]

def prepare(a):
    source=require_clean();manifest=read(a.manifest)
    if not manifest['migration_qualified'] or manifest['settings_sha256']!=sha(SETTINGS):raise ValueError('Active pair is not qualified')
    if bindings(Path(manifest['binary_dir']),Path(manifest['models_root']))!=manifest['bindings']:raise ValueError('Active runtime/model changed')
    scene=read(a.scene_validation/'config.json')
    if read(a.scene_validation/'status.json')['success'] is not True or package_bindings(a.game_exe)!=scene['package_file_sha256']:
        raise ValueError('Qualified game package changed')
    probe=read(a.gpu_probe_validation)
    if probe['success'] is not True or probe['game_package_bindings']!=scene['package_file_sha256']:
        raise ValueError('Require successful GPU/frame capture qualification for this exact package')
    a.output_dir.mkdir(parents=True,exist_ok=False)
    plan={'source':source,'manifest':str(a.manifest.resolve()),'manifest_sha256':sha(a.manifest),'settings':manifest['settings'],
      'game_exe':str(a.game_exe.resolve()),'game_package_bindings':scene['package_file_sha256'],
      'gpu_probe_validation_sha256':sha(a.gpu_probe_validation),
      'presentmon':str(a.presentmon.resolve()),'presentmon_sha256':sha(a.presentmon),
      'gpu_sampler':str(a.gpu_sampler.resolve()),'gpu_sampler_sha256':sha(a.gpu_sampler),
      'workload':str(WORKLOAD),'workload_sha256':sha(WORKLOAD),'capture_source_sha256':capture_source_bindings(),
      'seconds':a.seconds,'rounds':a.rounds,'apm':48,'deadline_ms':5000,'arrival_offset_seconds':15,
      'game_seconds':a.seconds+60,'settings_game':{'screen_percentage':200,'width':1920,'height':1080,'fps':60,'scene_warmup':20,'camera_yaw_rate':3},
      'cells':cells(a.rounds),'quality_status':'Known calibration states; not blind or equal-quality qualified',
      'scope':'Ordinary unrestricted same-demand contention and resident-idle lead-ins, no new scheduling policy'}
    atomic_json(a.output_dir/'plan.json',plan)
    atomic_json(a.output_dir/'status.json',{'success':True,'phase':'prepared-not-run','plan_sha256':sha(a.output_dir/'plan.json')})

def options(plan,architecture,uri,output,seed):
    diffusion=plan.get('settings',{}).get('diffusion',{})
    return SimpleNamespace(output_dir=output,server=uri,seconds=plan['seconds'],apm=plan['apm'],tokens=diffusion.get('positions',64) if architecture=='dream' else 64,
       steps=diffusion.get('steps',32) if architecture=='dream' else None,prompt='unused',warmup=1,window_file=None,
       workload_file=Path(plan['workload']),prompt_format='model-chat',deadline_ms=5000,
       case_order_seed=seed,template_date='02 Dec 2026',require_focus_gate=False,arrival_offset_seconds=0)

def verify_saved_responses(directory,architecture,manifest):
    import json
    reference=read(Path(manifest['qualification'])/architecture/'responses.json')
    ids={r['case_id']:r['response']['diffusion']['canvas_ids'] if architecture=='dream' else r['response']['tokens'] for r in reference}
    count=0
    for line in (directory/'responses.jsonl').read_text(encoding='utf-8').splitlines():
        row=json.loads(line);r=row['response'];actual=r['diffusion']['canvas_ids'] if architecture=='dream' else r['tokens']
        if actual!=ids[row['case_id']]:raise ValueError('Output changed under contention: '+row['case_id'])
        if architecture=='qwen' and r['timings'].get('cache_n')!=0:raise ValueError('AR prompt cache was reused')
        count+=1
    return {'success':True,'responses':count,'exact_migration_reference_ids':True,'ar_cache_n_zero':architecture=='qwen'}

def run(a):
    if not ctypes.windll.shell32.IsUserAnAdmin():raise PermissionError('Administrator ETW capture required')
    state=read(a.plan_dir/'status.json');plan=read(a.plan_dir/'plan.json')
    if state['phase']!='prepared-not-run' or state['plan_sha256']!=sha(a.plan_dir/'plan.json'):raise ValueError('Plan changed')
    if sha(Path(plan['manifest']))!=plan['manifest_sha256'] or sha(Path(plan['workload']))!=plan['workload_sha256']:
        raise ValueError('Model/workload plan changed')
    if capture_source_bindings()!=plan['capture_source_sha256']:raise ValueError('Capture tools changed since preparation')
    if package_bindings(Path(plan['game_exe']))!=plan['game_package_bindings']:raise ValueError('Game changed')
    manifest=read(Path(plan['manifest']));binary=Path(manifest['binary_dir']);models=Path(manifest['models_root'])
    if bindings(binary,models)!=manifest['bindings']:raise ValueError('Qualified runtime/model bytes changed')
    if sha(Path(plan['presentmon']))!=plan['presentmon_sha256'] or sha(Path(plan['gpu_sampler']))!=plan['gpu_sampler_sha256']:
        raise ValueError('Capture executables changed')
    a.output_dir.mkdir(parents=True,exist_ok=False)
    status={'success':None,'completed':[],'phase':'starting'}
    atomic_json(a.output_dir/'config.json',{'plan':plan,'source':require_clean()})
    atomic_json(a.output_dir/'status.json',status)
    common={'GameExe':plan['game_exe'],'Seconds':plan['game_seconds'],'PresentMon':plan['presentmon'],'Map':'/Game/Maps/Landscape_Map',
       'CaptureController':'world-subsystem','ScreenPercentage':200,'CameraYawRate':3,'SceneWarmup':20,'ResX':1920,'ResY':1080,'FPS':60}
    try:
        for cell in plan['cells']:
            if (a.output_dir/'STOP').exists():raise RuntimeError('Stop marker requested; completed captures preserved')
            block=a.output_dir/cell['label'];status['phase']=cell['label'];atomic_json(a.output_dir/'status.json',status)
            if cell['architecture']=='render':
                powershell('Run-LegoTrial.ps1',common|{'OutputDirectory':block,'Mode':'RenderOnly','PresentMonV2':True,'WprGpu':True,
                    'Purpose':'Dense pair game-only unrestricted control'},a.output_dir/(cell['label']+'.log'))
                audit=audit_trial(block,render_only=True)
                if not audit['eligible']:raise ValueError('Game-only fixed-window audit failed')
            else:
                block.mkdir();architecture='qwen' if cell['architecture']=='ar' else 'dream'
                launch=(ar_server(binary/'llama-server.exe',models/'qwen/qwen-Q4_K_M.gguf',block/'server',flash_attention='on') if architecture=='qwen' else
                    diffusion_server(manifest,block/'server'))
                with launch as (uri,health):
                    with gpu_trace(Path(plan['gpu_sampler']),block):
                        measure(options(plan,architecture,uri,block/'model-only',cell['case_order_seed']))
                    shutil.copyfile(block/'gpu.csv',block/'model-only/gpu.csv')
                    model_audit=verify_saved_responses(block/'model-only',architecture,manifest)
                    capture=common|{'OutputDirectory':block/'concurrent','Seconds':plan['seconds'],'ServerUri':uri,'APM':48,'Tokens':manifest['settings']['diffusion']['positions'] if architecture=='dream' else 64,
                      'DeadlineMs':5000,'CaseOrderSeed':cell['case_order_seed'],'TemplateDate':'02 Dec 2026','WorkloadFile':plan['workload'],
                      'PromptFormat':'model-chat','ArrivalOffsetSeconds':15,'Purpose':'Dense pair unrestricted contention, known quality limitations'}
                    if architecture=='dream':capture['DiffusionSteps']=manifest['settings']['diffusion']['steps']
                    powershell('Run-LegoExternalTrial.ps1',capture,block/'capture.log')
                    trial=block/'concurrent/trial'
                    verify_model_control(read(block/'model-only/config.json'),read(trial/'llm/external/config.json'))
                    concurrent_audit=verify_saved_responses(trial/'llm/external',architecture,manifest)
                    audit=audit_trial(trial)
                    if not audit['eligible']:raise ValueError('Concurrent fixed-window audit failed')
                    atomic_json(block/'response-audits.json',{'model_only':model_audit,'concurrent':concurrent_audit})
            status['completed'].append(cell|{'capture_audit':audit});atomic_json(a.output_dir/'status.json',status)
        status.update(success=True,phase='complete',paper_ready=False,scope=plan['scope'])
    except BaseException as exc:status.update(success=False,error=f'{type(exc).__name__}: {exc}');raise
    finally:atomic_json(a.output_dir/'status.json',status)

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('prepare')
    for key in ('manifest','game-exe','scene-validation','gpu-probe-validation','presentmon','gpu-sampler','output-dir'):q.add_argument('--'+key,type=Path,required=True)
    q.add_argument('--seconds',type=int,choices=(30,120),default=120);q.add_argument('--rounds',type=int,choices=(1,3),default=3);q.set_defaults(function=prepare)
    q=sub.add_parser('run');q.add_argument('--plan-dir',type=Path,required=True);q.add_argument('--output-dir',type=Path,required=True);q.set_defaults(function=run)
    a=p.parse_args();a.function(a)

if __name__=='__main__':main()
