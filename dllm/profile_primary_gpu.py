"""Profile qualified primary-pair GPU execution; never ordinary APM.

Graph-level replay timing and graph-disabled individual-kernel diagnostics are
separate conditions. Run audit_primary_gpu.py before accepting a capture.
"""
import argparse
import ctypes
import http.client
import json
import os
from pathlib import Path
import re
import socket
import sqlite3
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
STORAGE=Path(os.environ.get('LEGO_STORAGE_ROOT',ROOT/'local'))
from ar_backend import command as ar_command,startup_metadata
from controlled_baseline import require_clean,capture_source_bindings
from controlled_game import package_bindings
from measure_http import QpcClock,game_origin,http_json
from native_backend import sha
from primary_pair import read,bindings,SETTINGS
from profile_dllm import atomic_json

class OwnedTarget:
    """Hold the actual target object so cleanup cannot act on a reused PID."""
    def __init__(self,pid,executable):
        self.kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        self.kernel.OpenProcess.argtypes=[ctypes.c_uint32,ctypes.c_int,ctypes.c_uint32]
        self.kernel.OpenProcess.restype=ctypes.c_void_p
        self.kernel.QueryFullProcessImageNameW.argtypes=[ctypes.c_void_p,ctypes.c_uint32,ctypes.c_wchar_p,ctypes.POINTER(ctypes.c_uint32)]
        self.kernel.GetExitCodeProcess.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_uint32)]
        self.kernel.TerminateProcess.argtypes=[ctypes.c_void_p,ctypes.c_uint32]
        self.kernel.WaitForSingleObject.argtypes=[ctypes.c_void_p,ctypes.c_uint32]
        self.kernel.CloseHandle.argtypes=[ctypes.c_void_p]
        self.handle=self.kernel.OpenProcess(0x00100000|0x00001000|0x00000001,False,pid)
        if not self.handle:raise ctypes.WinError(ctypes.get_last_error())
        text=ctypes.create_unicode_buffer(32768);size=ctypes.c_uint32(len(text))
        if not self.kernel.QueryFullProcessImageNameW(self.handle,0,text,ctypes.byref(size)) or Path(text.value).resolve()!=executable.resolve():
            self.kernel.CloseHandle(self.handle);self.handle=None
            raise RuntimeError('Profiler target identity changed before ownership was retained')

    def close(self):
        try:
            code=ctypes.c_uint32()
            if not self.kernel.GetExitCodeProcess(self.handle,ctypes.byref(code)):raise ctypes.WinError(ctypes.get_last_error())
            if code.value==259:
                if not self.kernel.TerminateProcess(self.handle,1):raise ctypes.WinError(ctypes.get_last_error())
                if self.kernel.WaitForSingleObject(self.handle,10000)!=0:raise RuntimeError('Owned target did not exit')
        finally:self.kernel.CloseHandle(self.handle);self.handle=None

def wait_health(process,uri):
    deadline=time.monotonic()+100
    while time.monotonic()<deadline and process.poll() is None:
        try:
            value=http_json(uri+'/health',timeout=1)
            if value.get('status')=='ok':return value
        except (OSError,ValueError):pass
        time.sleep(.2)
    raise RuntimeError('Owned diagnostic server failed to start')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--architecture',choices=['qwen','dream'],required=True)
    p.add_argument('--mode',choices=['standalone','combined'],required=True)
    p.add_argument('--graph-origin',choices=['host-only','host-and-device'],default='host-only')
    p.add_argument('--cuda-trace-mode',choices=['cuda','cuda-sw'],default='cuda')
    p.add_argument('--nsys',type=Path,required=True)
    p.add_argument('--manifest',type=Path,default=STORAGE/'models/primary-pair.json')
    p.add_argument('--game-plan',type=Path,help='Prepared primary contention plan.json; required for combined capture')
    p.add_argument('--diagnostic-bin',type=Path,help='Qualified Dream measurement build; required for Dream')
    p.add_argument('--graph-granularity',choices=['node','graph'],default='graph')
    p.add_argument('--disable-graphs',action='store_true')
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    if os.name!='nt':p.error('This capture workflow requires Windows')
    if a.mode=='combined' and not a.game_plan:p.error('Combined capture requires --game-plan')
    if a.mode=='combined' and a.cuda_trace_mode!='cuda':p.error('Combined capture currently requires the CUDA trace mode used by Run-LegoTrial')
    if a.architecture=='dream' and not a.diagnostic_bin:p.error('Dream requires --diagnostic-bin from its completed qualification')
    out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(Path(__file__),out/'driver-source.py')
    status={'success':None,'phase':'verifying'};atomic_json(out/'status.json',status)
    server=None;runner=None;logs=[];connection=None;model_pid=None;owned_target=None
    try:
        manifest=read(a.manifest);binary=Path(manifest['binary_dir']);models=Path(manifest['models_root'])
        if a.architecture=='dream' and manifest['settings']['diffusion'].get('confidence_backend','cpu')!='cpu':
            raise ValueError('This historical diagnostic worker does not support compact sampling; use compact-specific measurements or the archived 64/32 reference manifest/settings')
        if not manifest['migration_qualified'] or manifest['settings_sha256']!=sha(SETTINGS):raise ValueError('Require qualified current primary settings')
        if bindings(binary,models)!=manifest['bindings']:raise ValueError('Primary pair bytes changed')
        if a.mode=='combined' and not ctypes.windll.shell32.IsUserAnAdmin():raise PermissionError('Administrator CUDA system-wide/ETW capture required')
        with socket.socket() as check:
            if check.connect_ex(('127.0.0.1',8087))==0:raise RuntimeError('Existing server; refusing reuse')
        qualified=Path(manifest['qualification']);name=a.architecture
        cases=read(qualified/name/'request-plan.json')['cases'][:3]
        references={r['case_id']:r['response']['tokens'] if name=='qwen' else r['response']['diffusion']['canvas_ids'] for r in read(qualified/name/'responses.json')}
        nsys=a.nsys.resolve();plan=read(a.game_plan) if a.game_plan else None
        if plan:
            if sha(a.manifest)!=plan['manifest_sha256']:raise ValueError('Prepared game plan belongs to another primary manifest')
            if capture_source_bindings()!=plan['capture_source_sha256']:raise ValueError('Game capture tools changed since preparation')
            if package_bindings(Path(plan['game_exe']))!=plan['game_package_bindings']:raise ValueError('Game package changed')
        if name=='qwen':
            exe=binary/'llama-server.exe';command=ar_command(exe,models/'qwen/qwen-Q4_K_M.gguf',flash_attention='on')
        else:
            diagnostic=a.diagnostic_bin.resolve()
            build=read(diagnostic/'measurement-build.json')
            if any(sha(diagnostic/k)!=v for k,v in build['files'].items()):raise ValueError('Diagnostic build changed')
            if {f.name:sha(f) for f in diagnostic.glob('*.dll')}!={f.name:sha(f) for f in binary.glob('*.dll')}:raise ValueError('Diagnostic DLL mismatch')
            exe=diagnostic/'lego-dream-measurements.exe';config=read(qualified/'dream/server/native-config.json')
            config['model_path']=str(models/'dream/dream-Q4_K_M.gguf')
            (out/'probes').mkdir();config.update(probe_directory=str(out/'probes'),measurement_observer='none',measurement_retain_ranges=False,measurement_nvtx=True)
            atomic_json(out/'native-config.json',config);command=[str(exe),'--config',str(out/'native-config.json')]
        child_env=os.environ.copy()
        if a.disable_graphs:child_env['GGML_CUDA_DISABLE_GRAPHS']='1'
        record={'architecture':name,'mode':a.mode,'source':require_clean(),'capture_source_sha256':capture_source_bindings(),
          'manifest_sha256':sha(a.manifest),'bindings':manifest['bindings'],'command':command,
          'worker_sha256':sha(exe),'nsys_sha256':sha(nsys),'nsys_binary':str(nsys),'driver_script_sha256':sha(Path(__file__)),'cases':cases,'ordinary_performance':False,
          'scope':'Separate profiled back-to-back stress, no offered APM, no admission scheduler',
          'warmup_cases':[c['case_id'] for c in cases],
          'graph_origin':a.graph_origin,
          'cuda_trace_mode':a.cuda_trace_mode,
          'graph_granularity':a.graph_granularity,'graphs_disabled':child_env.get('GGML_CUDA_DISABLE_GRAPHS')=='1',
          'game_package_bindings':plan['game_package_bindings'] if plan else None,'game_active_offset_seconds':15,'active_seconds':30,
          'runtime_environment':{k:child_env.get(k) for k in ['GGML_CUDA_DISABLE_GRAPHS','NVIDIA_TF32_OVERRIDE','GGML_CUDA_CUBLAS_COMPUTE_TYPE','OMP_WAIT_POLICY']}}
        atomic_json(out/'config.json',record)
        def spawn(argv,label):
            stdout=(out/(label+'.stdout.log')).open('x');stderr=(out/(label+'.stderr.log')).open('x');logs.extend([stdout,stderr])
            # Preserve the hidden inherited console. Target output is also
            # verified independently from SQLite ProcessStreams after export.
            return subprocess.Popen([str(x) for x in argv],stdout=stdout,stderr=stderr,env=child_env,
                creationflags=0 if label=='profiler' else subprocess.CREATE_NO_WINDOW)
        if a.mode=='combined':
            trial=out/'trial'
            opts={'OutputDirectory':trial,'Mode':'RenderOnly','Seconds':60,'FPS':60,'GameExe':plan['game_exe'],
              'Map':'/Game/Maps/Landscape_Map','CaptureController':'world-subsystem','SceneWarmup':20,'ScreenPercentage':200,
              'CameraYawRate':3,'ResX':1920,'ResY':1080,'PresentMon':plan['presentmon'],
              'PresentMonV2':True,'WprGpu':True,'Nsight':nsys,'NsightSystemWideCuda':True,'NsightDiagnosticDetails':True,
              'NsightCudaGraphGranularity':a.graph_granularity,'NsightCudaGraphOrigin':a.graph_origin,
              'Purpose':'Separate profiled back-to-back dense-pair stress; no ordinary APM or scheduler claim'}
            argv=['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',ROOT/'tools/Run-LegoTrial.ps1']
            for k,v in opts.items():
                argv.append('-'+k)
                if v is not True:argv.append(v)
            runner=spawn(argv,'game-runner');deadline=time.monotonic()+60
            while True:
                if runner.poll() is not None or time.monotonic()>deadline:raise RuntimeError('Game/collector did not start')
                try:
                    game=read(trial/'experiment.json')
                    if game.get('game_process_id') and game.get('nsight_system_wide_cuda'):break
                except (FileNotFoundError,PermissionError,json.JSONDecodeError):pass
                time.sleep(.1)
            atomic_json(out/'collector-before-model.json',{'game_pid':game['game_process_id'],'system_wide_cuda':game['nsight_system_wide_cuda']})
            server=spawn(command,'server');model_pid=server.pid
        else:
            actual=[nsys,'profile','--show-output=true','--trace='+a.cuda_trace_mode+',nvtx','--cuda-graph-trace='+a.graph_granularity+':'+a.graph_origin,'--sample=none','--cpuctxsw=none',
              '--duration=55','--stop-on-exit=false','--kill=true','--export=sqlite','--output='+str(out/'trace'),*command]
            atomic_json(out/'collector-command.json',{'command':[str(x) for x in actual]})
            server=spawn(actual,'profiler');model_pid=None
        atomic_json(out/'processes.json',{'model_pid':model_pid,'server_or_profiler_pid':server.pid,'game_runner_pid':runner.pid if runner else None})
        uri='http://127.0.0.1:8087';health=wait_health(server,uri);atomic_json(out/'health.json',health)
        if a.mode=='standalone':
            query=subprocess.run(['powershell.exe','-NoProfile','-Command',
                'Get-Process -Name '+exe.stem+' | Select-Object Id,Path | ConvertTo-Json -Compress'],capture_output=True,text=True,check=True)
            targets=json.loads(query.stdout);targets=targets if isinstance(targets,list) else [targets]
            targets=[x for x in targets if Path(x['Path']).resolve()==exe.resolve()]
            if len(targets)!=1:raise RuntimeError('Ambiguous standalone profiler target process')
            model_pid=int(targets[0]['Id'])
            owned_target=OwnedTarget(model_pid,exe)
            atomic_json(out/'target-process.json',{'model_pid':model_pid,'target_path_sha256':sha(exe),'selection':'Unique exact executable path after owned collector launch; port initially unoccupied'})
        if a.mode=='standalone':actual_runtime={'verification':'Pending authoritative exported target ProcessStreams'}
        elif name=='qwen':
            prefix='server' if a.mode=='combined' else 'profiler'
            actual_runtime=startup_metadata((out/(prefix+'.stderr.log')).read_text(errors='replace')+'\n'+(out/(prefix+'.stdout.log')).read_text(errors='replace'))
        else:
            log=(out/('server.stderr.log' if a.mode=='combined' else 'profiler.stderr.log')).read_text(errors='replace')
            actual_runtime=startup_metadata(log)
            if actual_runtime['flash_attention_effective']!='enabled':raise RuntimeError('Effective Dream Flash Attention is not enabled')
        atomic_json(out/'runtime.json',actual_runtime)
        clock=QpcClock();connection=http.client.HTTPConnection('127.0.0.1',8087,timeout=120)
        def take(case):
            start=clock.now();connection.request('POST','/completion',json.dumps(case['request']).encode(),{'Content-Type':'application/json'})
            response=connection.getresponse();body=response.read();end=clock.now()
            if response.status!=200:raise RuntimeError('HTTP diagnostic failure '+str(response.status)+' '+body.decode(errors='replace')[:400])
            value=json.loads(body);ids=value['tokens'] if name=='qwen' else value['diffusion']['canvas_ids']
            row={'case_id':case['case_id'],'start_qpc_ticks':str(start),'end_qpc_ticks':str(end),'response':value,
                 'ids_match':ids==references[case['case_id']],'cache_n_zero':value.get('timings',{}).get('cache_n')==0 if name=='qwen' else None}
            return row
        warmups=[]
        for case in cases:
            warmup=take(case);warmups.append(warmup);atomic_json(out/'warmups.json',warmups)
            if not warmup['ids_match'] or (name=='qwen' and not warmup['cache_n_zero']):raise ValueError('Warmup mismatch/cache reuse')
        if a.mode=='combined':origin=game_origin(trial/'render/measurement.json',clock,require_focus_gate=True)+15*clock.frequency
        else:origin=clock.now()+clock.frequency
        deadline=origin+30*clock.frequency
        while clock.now()<origin:time.sleep(max(0,min(.05,(origin-clock.now())/clock.frequency)))
        status.update(phase='active');atomic_json(out/'status.json',status);count=0
        with (out/'responses.jsonl').open('x') as saved:
            while clock.now()<deadline:
                row=take(cases[count%len(cases)]);saved.write(json.dumps(row)+'\n');saved.flush();count+=1
                if not row['ids_match'] or (name=='qwen' and not row['cache_n_zero']):raise ValueError('Output/cache changed under profile contention')
        end=max(deadline,clock.now())
        window={'start_qpc_ticks':str(origin),'end_qpc_ticks':str(end),'qpc_frequency':clock.frequency,'complete':True,
          'scope':'Profile-only back-to-back request interval including drain; not native game origin'}
        if a.mode=='combined':
            native=read(trial/'render/measurement.json');window['start_utc']=native['start_utc']
            from datetime import datetime,timedelta
            window['start_utc']=(datetime.fromisoformat(native['start_utc'].replace('Z','+00:00'))+timedelta(seconds=15)).isoformat()
        atomic_json(out/'active-window.json',window)
        status.update(phase='waiting-capture-export',requests=count);atomic_json(out/'status.json',status)
        if runner:
            runner.wait(timeout=240)
            if runner.returncode:raise RuntimeError('Combined profiler/game runner failed')
            native=read(trial/'render/measurement.json')
            if int(window['end_qpc_ticks'])>int(native['end_qpc_ticks']):raise ValueError('Game did not cover diagnostic drain')
            if native['focus_loss_qpc_ticks']:raise ValueError('Profile game lost focus; preserve and investigate')
        else:
            server.wait(timeout=100)
            atomic_json(out/'profiler-process-exit.json',{'return_code':server.returncode})
            if server.returncode:raise RuntimeError('Standalone profile collection failed')
            # Windows Nsight may retain target stderr only inside the report,
            # even with show-output enabled. Verify actual placement from the
            # PID-bound exported stream rather than weaken the placement gate.
            db=sqlite3.connect((out/'trace.sqlite').as_uri()+'?mode=ro',uri=True)
            tables={r[0] for r in db.execute("select name from sqlite_master where type='table'")}
            streams=[r[0] for r in db.execute('select c.value from ProcessStreams p join StringIds c on c.id=p.contentId where ((p.globalPid>>24)&16777215)=?',(model_pid,))] if 'ProcessStreams' in tables else []
            if not streams:streams=[(out/(k+'.log')).read_text(encoding='utf-8',errors='replace') for k in ['profiler.stdout','profiler.stderr']]
            db.close();text='\n'.join(streams);(out/'target-output-private.log').write_text(text,encoding='utf-8')
            if name=='qwen':actual_runtime=startup_metadata(text)
            else:
                actual_runtime=startup_metadata(text)
                if actual_runtime['flash_attention_effective']!='enabled':raise RuntimeError('Effective Dream Flash Attention is not enabled')
            actual_runtime['verification']='Actual target PID exported Nsight ProcessStreams'
            atomic_json(out/'runtime-verified.json',actual_runtime)
        status.update(success=True,phase='captured-analysis-pending',requests=count)
    except BaseException as exc:
        status.update(success=False,error=f'{type(exc).__name__}: {exc}');raise
    finally:
        if connection:connection.close()
        if runner and runner.poll() is None:
            (out/'trial/CANCEL').write_text('diagnostic owner cleanup')
            try:runner.wait(timeout=30)
            except subprocess.TimeoutExpired:pass
        if owned_target is not None:
            try:owned_target.close();atomic_json(out/'owned-target-cleanup.json',{'success':True})
            except Exception as exc:status.update(success=False,cleanup_error=f'{type(exc).__name__}: {exc}')
        if server and server.poll() is None:
            if a.mode=='standalone':
                # Let the owned profiler finish its bounded duration/export after
                # an early request failure instead of orphaning its CLI child.
                try:server.wait(timeout=90)
                except subprocess.TimeoutExpired:server.terminate()
            else:server.terminate()
            try:server.wait(timeout=15)
            except subprocess.TimeoutExpired:server.kill();server.wait()
        for log in logs:log.close()
        atomic_json(out/'status.json',status)
    if status.get('cleanup_error'):raise RuntimeError(status['cleanup_error'])

if __name__=='__main__':main()
