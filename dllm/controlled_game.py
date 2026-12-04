"""Prepared, hash-bound unrestricted game contention after standalone qualification.

Run requires foreground assistance and an elevated terminal for Windows ETW.
Expected overload/incorrect replies are retained as outcomes, not capture failures.
"""
import argparse
import ctypes
import shutil
from pathlib import Path
import subprocess

from controlled_baseline import (ROOT, client_args, owned_server,
    paired_cells, read, require_clean, sha, verify_frozen, verify_offered_pair)
from measure_http import measure
from profile_dllm import atomic_json
from benchmark_native_migration import gpu_trace


def package_bindings(game):
    package=game.parents[3]
    return {p.relative_to(package).as_posix():sha(p) for p in sorted(package.rglob('*'))
            if p.is_file() and p.suffix.lower() in ('.pak','.exe','.dll','.ini')}


def verify_model_control(first,second):
    verify_offered_pair(first,second)
    for key in ('tokens','diffusion_steps','template_date','workload_sha256','workload_contract',
                'response_evaluator_version','request_plan','prompt_format','warmup_actions','cache_prompt',
                'parallel_requests','timing_source'):
        if first.get(key)!=second.get(key):raise ValueError('Matched model control differs: '+key)


def prepare(args):
    frozen=verify_frozen(args.frozen_dir,allow_publication_revision=True)
    quality=read(args.qualification/'status.json')
    if quality['success'] is not True or read(args.qualification/'config.json')['frozen_sha256']!=sha(args.frozen_dir/'frozen.json'):
        raise ValueError('Require completed quality evaluation for the frozen settings')
    if not quality['matched_quality_target_met'] and not args.quality_failure_diagnostic:
        raise ValueError('Held-out quality target failed; only an explicitly labeled quality-failure diagnostic can proceed')
    foreground=read(args.foreground_validation/'status.json')
    scene=read(args.scene_validation/'status.json')
    scene_config=read(args.scene_validation/'config.json')
    if foreground['success'] is not True or scene['success'] is not True or scene_config['game_sha256'].lower()!=sha(args.game_exe).lower():
        raise ValueError('Game foreground/scene qualification is missing or belongs to another package')
    if read(args.foreground_validation/'config.json')['game_sha256'].lower()!=sha(args.game_exe).lower():
        raise ValueError('Foreground qualification belongs to a different game executable')
    package=package_bindings(args.game_exe)
    if package!=scene_config['package_file_sha256']:
        raise ValueError('Game package changed after scene qualification')
    selected=next((r for r in scene['completed'] if r['case']==f'scale-{args.screen_percentage}'),None)
    if not selected or not selected['focus']['eligible']:
        raise ValueError('Selected render load lacks a complete foreground qualification')
    if selected['native_window'].get('player_input_processing_disabled') is not True:
        raise ValueError('Game still processes gameplay input; qualify the corrected input-disabled package')
    args.output_dir.mkdir(parents=True,exist_ok=False)
    plan={'source':require_clean(),'frozen_dir':str(args.frozen_dir.resolve()),'frozen_sha256':sha(args.frozen_dir/'frozen.json'),
          'quality':quality,'quality_failure_diagnostic':args.quality_failure_diagnostic,
          'game_exe':str(args.game_exe.resolve()),'game_package_sha256':package,'presentmon':str(args.presentmon.resolve()),
          'presentmon_sha256':sha(args.presentmon),'scene_validation_status_sha256':sha(args.scene_validation/'status.json'),
          'settings':{'map':'/Game/Maps/Landscape_Map','screen_percentage':args.screen_percentage,
                      'camera_yaw_rate':3,'scene_warmup':20,'width':1920,'height':1080,'fps':60},
          'seconds':120,'repetitions':3,'rates':args.rates,'cells':paired_cells(args.rates,3),
          'render_control':'One game-only control before every adjacent AR/diffusion pair; all use the same scene phase and settings',
          'model_control':'Fresh paired model-only control per cell, one retained warmup; game trial uses one matching retained external warmup',
          'scope':'Unrestricted external contention only; does not implement renderer-controlled diffusion admission'}
    atomic_json(args.output_dir/'plan.json',plan)
    atomic_json(args.output_dir/'status.json',{'success':True,'phase':'prepared-not-run','plan_sha256':sha(args.output_dir/'plan.json'),'paper_ready':False})


def powershell(script, options, log):
    argv=['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(ROOT.parent/'tools'/script)]
    for key,value in options.items():
        argv.append('-'+key)
        if value is not True:argv.append(str(value))
    with log.open('x') as output:
        subprocess.run(argv,cwd=ROOT.parent,stdout=output,stderr=subprocess.STDOUT,check=True,
                       creationflags=subprocess.CREATE_NO_WINDOW)


def audit_trial(trial, *, render_only=False):
    output=trial/'controlled-audit.json'
    subprocess.run(['node',str(ROOT.parent/'tools/Audit-LegoControlledGame.mjs'),str(trial),str(output),
                    *(['--render-only'] if render_only else [])],cwd=ROOT.parent,check=True,capture_output=True,text=True)
    return read(output)


def run(args):
    ready=read(args.plan_dir/'status.json');plan=read(args.plan_dir/'plan.json')
    if ready['success'] is not True or ready['phase']!='prepared-not-run' or ready['plan_sha256']!=sha(args.plan_dir/'plan.json'):
        raise ValueError('Plan incomplete, changed or already launched')
    frozen=verify_frozen(Path(plan['frozen_dir']),allow_publication_revision=True)
    if sha(Path(plan['frozen_dir'])/'frozen.json')!=plan['frozen_sha256']:
        raise ValueError('Frozen configuration changed')
    if package_bindings(Path(plan['game_exe']))!=plan['game_package_sha256'] or sha(Path(plan['presentmon']))!=plan['presentmon_sha256']:
        raise ValueError('Game package or capture tool changed')
    if not ctypes.windll.shell32.IsUserAnAdmin():
        raise PermissionError('Windows ETW requires running this prepared batch from Administrator PowerShell')
    args.output_dir.mkdir(parents=True,exist_ok=False)
    status={'success':None,'completed':[],'phase':'starting'};atomic_json(args.output_dir/'status.json',status)
    atomic_json(args.output_dir/'config.json',{'plan':plan,'source':require_clean(),'plan_sha256':sha(args.plan_dir/'plan.json')})
    settings=plan['settings']
    common={'GameExe':plan['game_exe'],'Seconds':plan['seconds'],'PresentMon':plan['presentmon'],'Map':settings['map'],
            'CaptureController':'world-subsystem','ScreenPercentage':settings['screen_percentage'],'CameraYawRate':settings['camera_yaw_rate'],
            'SceneWarmup':settings['scene_warmup'],'ResX':settings['width'],'ResY':settings['height'],'FPS':settings['fps']}
    previous=None
    try:
        for cell in plan['cells']:
            if (args.output_dir/'STOP').exists():raise RuntimeError('STOP requested; previous captures retained')
            verify_frozen(Path(plan['frozen_dir']),allow_publication_revision=True)
            block=args.output_dir/cell['label'];block.mkdir()
            status['phase']=cell['label'];atomic_json(args.output_dir/'status.json',status)
            control=args.output_dir/f"render-pair-{cell['pair']:02d}"
            if cell['order_in_pair']==0:
                powershell('Run-LegoTrial.ps1',common|{'OutputDirectory':control,'Mode':'RenderOnly','PresentMonV2':True,
                    'WprPresent':True,'Purpose':'Controlled game-only baseline'},args.output_dir/(control.name+'.log'))
                render_audit=audit_trial(control,render_only=True)
                if not render_audit['eligible']:raise ValueError('Game-only capture/focus gate failed; retain and inspect')
            with owned_server(frozen,cell['architecture'],block/'server') as (uri,health):
                options=client_args(frozen,cell['architecture'],uri,block/'model-only',Path(plan['frozen_dir'])/'performance-workload.json',
                                    plan['seconds'],cell['apm'],cell['case_order_seed'])
                with gpu_trace(Path(frozen['gpu_sampler']),block):measure(options)
                shutil.copyfile(block/'gpu.csv',block/'model-only/gpu.csv')
                model_config=read(block/'model-only/config.json')
                capture_options=common|{'OutputDirectory':block/'concurrent','ServerUri':uri,'APM':cell['apm'],
                    'Tokens':frozen[cell['architecture']]['tokens'],'DeadlineMs':frozen['deadline_ms'],'CaseOrderSeed':cell['case_order_seed'],
                    'TemplateDate':frozen['template_date'],'WorkloadFile':Path(plan['frozen_dir'])/'performance-workload.json',
                    'PromptFormat':'model-chat','Purpose':'Controlled unrestricted contention; retain incorrect replies and overload'}
                if cell['architecture']=='native':capture_options['DiffusionSteps']=frozen['native']['steps']
                powershell('Run-LegoExternalTrial.ps1',capture_options,block/'capture.log')
                trial=block/'concurrent/trial'
                actual=read(trial/'llm/external/config.json');verify_model_control(model_config,actual)
                if previous and previous['pair']==cell['pair']:verify_offered_pair(previous['client'],actual)
                previous={'pair':cell['pair'],'client':actual}
                meta=read(trial/'experiment.json')
                subprocess.run(['node',str(ROOT.parent/'tools/Analyze-ConcurrentRun.mjs'),str(trial),'--fps',str(settings['fps']),
                    '--llm-baseline',str(block/'model-only'),'--game-baseline',str(control),'--gpu-utc-offset',meta['gpu_utc_offset']],check=True,capture_output=True)
                audit=audit_trial(trial)
                if not audit['eligible']:raise ValueError('Fixed-window focus/frame gate failed; retain and inspect')
                if audit['render_settings']!=render_audit['render_settings']:raise ValueError('Scene settings differ from rendering control')
            status['completed'].append(cell|{'capture_audit':audit,'summary':read(trial/'llm/external/summary.json')})
            atomic_json(args.output_dir/'status.json',status)
        status.update(success=True,phase='complete',paper_ready=False,scope=plan['scope'])
    except BaseException as exc:status.update(success=False,error=f'{type(exc).__name__}: {exc}');raise
    finally:atomic_json(args.output_dir/'status.json',status)


def main():
    p=argparse.ArgumentParser(description=__doc__);commands=p.add_subparsers(dest='command',required=True)
    parser=commands.add_parser('prepare')
    for key in ('frozen-dir','qualification','foreground-validation','scene-validation','game-exe','presentmon','output-dir'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--screen-percentage',type=int,choices=(100,150,200),required=True)
    parser.add_argument('--rates',type=int,nargs='+',default=[12,48,96])
    parser.add_argument('--quality-failure-diagnostic',action='store_true')
    parser.set_defaults(function=prepare)
    parser=commands.add_parser('run');parser.add_argument('--plan-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True);parser.set_defaults(function=run)
    args=p.parse_args();args.function(args)


if __name__=='__main__':main()
