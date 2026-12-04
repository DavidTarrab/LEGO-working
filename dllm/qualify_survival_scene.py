"""Owned visible-game diagnostics and coarse GPU load; no ETW/FPS claims."""
import argparse
import socket
import csv
import ctypes
from ctypes import wintypes
from datetime import datetime,timedelta,timezone
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import time

from profile_dllm import atomic_json,source_manifest

source=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--game-exe',type=Path,required=True)
p.add_argument('--output-dir',type=Path,required=True)
p.add_argument('--positive-validation',type=Path,required=True)
p.add_argument('--seconds',type=int,default=30)
args=p.parse_args();game=args.game_exe.resolve();root=args.output_dir
if not 15<=args.seconds<=120:raise ValueError('Require 15..120 seconds per load diagnostic')
if source_manifest()['dirty']:raise ValueError('Commit source before scene qualification')
positive=json.loads((args.positive_validation/'status.json').read_text())
positive_config=json.loads((args.positive_validation/'config.json').read_text())
if positive['success'] is not True or positive_config['game_sha256']!=hashlib.sha256(game.read_bytes()).hexdigest():
    raise ValueError('Require successful foreground and injected-loss checks for this package')
with socket.socket() as check:
    if check.connect_ex(('127.0.0.1',8087))==0:raise RuntimeError('Stop model jobs before game characterization')
root.mkdir(parents=True,exist_ok=False)
user=ctypes.WinDLL('user32',use_last_error=True)
CALLBACK=ctypes.WINFUNCTYPE(wintypes.BOOL,wintypes.HWND,wintypes.LPARAM)
user.EnumWindows.argtypes=[CALLBACK,wintypes.LPARAM]
user.GetWindowThreadProcessId.argtypes=[wintypes.HWND,ctypes.POINTER(wintypes.DWORD)]
user.GetClassNameW.argtypes=[wintypes.HWND,wintypes.LPWSTR,ctypes.c_int]
user.GetForegroundWindow.restype=wintypes.HWND
user.GetClientRect.argtypes=[wintypes.HWND,ctypes.POINTER(wintypes.RECT)]
user.ClientToScreen.argtypes=[wintypes.HWND,ctypes.POINTER(wintypes.POINT)]
user.IsIconic.argtypes=[wintypes.HWND]
user.SetProcessDPIAware()

def read(path):
    try:
        return json.loads(path.read_text(encoding='utf-8-sig'))
    except (FileNotFoundError,PermissionError,json.JSONDecodeError):
        return None

def find_window(pid):
    found=[]
    @CALLBACK
    def visit(hwnd,unused):
        owner=wintypes.DWORD()
        user.GetWindowThreadProcessId(hwnd,ctypes.byref(owner))
        name=ctypes.create_unicode_buffer(256)
        user.GetClassNameW(hwnd,name,256)
        if owner.value==pid and name.value=='UnrealWindow':
            found.append(hwnd)
        return True
    user.EnumWindows(visit,0)
    return found[0] if len(found)==1 else None

def summarize_gpu(directory,window,meta):
    start=datetime.fromisoformat(window['start_utc'].replace('Z','+00:00'))
    elapsed=(int(window['end_qpc_ticks'])-int(window['start_qpc_ticks']))/window['qpc_frequency']
    end=start+timedelta(seconds=elapsed)
    offset=meta['gpu_utc_offset']
    delta=(-1 if offset[0]=='-' else 1)*(int(offset[1:3])*60+int(offset[-2:]))
    zone=timezone(timedelta(minutes=delta))
    with (directory/'gpu.csv').open(newline='',encoding='utf-8-sig') as file:
        rows=[r for r in csv.DictReader(file) if start<=datetime.strptime(r['timestamp'],'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=zone)<=end]
    if len(rows)<10:
        raise RuntimeError('Insufficient aligned GPU samples')
    result={'samples':len(rows),'elapsed_seconds':elapsed,'scope':'coarse whole-device observations; no kernel/GPU-frame duration'}
    for name,key in [('utilization_percent','utilization.gpu [%]'),('memory_used_mib','memory.used [MiB]'),('power_w','power.draw [W]')]:
        values=[float(r[key]) for r in rows if r['index']=='0']
        result[name]={'mean':statistics.mean(values),'min':min(values),'max':max(values)}
    return result

status={'success':None,'completed':[]}
atomic_json(root/'status.json',status)
atomic_json(root/'config.json',{'source':source_manifest(),'game_sha256':hashlib.sha256(game.read_bytes()).hexdigest(),
    'package_file_sha256':{str(f.relative_to(game.parents[3])).replace(chr(92),'/'):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(game.parents[3].rglob('*')) if f.is_file() and f.suffix.lower() in ('.pak','.exe','.dll','.ini')},
    'upstream_revision':'3532ed5dd0720d8c9f0f7751b0f5cd4d81e4ecd6','kind':'scene-validation-and-device-load-not-frame-benchmark'})
try:
    for name,scale,seconds,diagnostic in [('visual-diagnostic',100,5,True),('scale-100',100,args.seconds,False),
                                         ('scale-150',150,args.seconds,False),('scale-200',200,args.seconds,False)]:
        directory=root/name
        status['phase']=name
        atomic_json(root/'status.json',status)
        command=['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(source/'tools/Run-LegoTrial.ps1'),
            '-OutputDirectory',str(directory),'-Mode','RenderOnly','-GameExe',str(game),'-Seconds',str(seconds),
            '-Map','/Game/Maps/Landscape_Map','-CaptureController','world-subsystem','-SceneWarmup','20',
            '-ScreenPercentage',str(scale),'-CameraYawRate','3','-ResX','1920','-ResY','1080','-SkipPresentMon',
            '-Purpose','larger-game validation; coarse device load; no frame capture']
        with (root/(name+'.log')).open('x') as out:
            process=subprocess.Popen(command,cwd=source,stdout=out,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
            screenshot=False
            deadline=time.monotonic()+260
            try:
                while process.poll() is None:
                    if time.monotonic()>deadline:
                        (directory/'CANCEL').write_text('owned characterization timed out')
                        raise TimeoutError('Game runner exceeded bounded wait')
                    if diagnostic and not screenshot:
                        meta=read(directory/'experiment.json')
                        window=read(directory/'render/measurement.json')
                        if meta and window and not window.get('complete') and meta.get('game_process_id'):
                            hwnd=find_window(meta['game_process_id'])
                            if hwnd and user.GetForegroundWindow()==hwnd and not user.IsIconic(hwnd):
                                from PIL import ImageGrab
                                rect=wintypes.RECT();origin=wintypes.POINT(0,0)
                                user.GetClientRect(hwnd,ctypes.byref(rect));user.ClientToScreen(hwnd,ctypes.byref(origin))
                                ImageGrab.grab(bbox=(origin.x,origin.y,origin.x+rect.right,origin.y+rect.bottom),all_screens=True).save(directory/'game-view.png')
                                screenshot=True
                    time.sleep(.2)
                if process.returncode:
                    raise RuntimeError(name+' runner failed')
            finally:
                if process.poll() is None:
                    directory.mkdir(parents=True,exist_ok=True)
                    (directory/'CANCEL').write_text('owned diagnostic cancelled')
                    process.wait(20)
        window=read(directory/'render/measurement.json')
        meta=read(directory/'experiment.json')
        if not window or not window['complete'] or window.get('screen_percentage')!=scale:
            raise RuntimeError('Missing complete native window or requested render scale')
        if window.get('map')!='Landscape_Map' or 'Survival' not in window.get('game_mode',''):
            raise RuntimeError('Wrong map or original survival GameMode not active')
        if (window.get('viewport_width'),window.get('viewport_height'))!=(1920,1080):
            raise RuntimeError('Actual viewport differs from requested resolution')
        if window.get('pawn_count_at_write',0)<1 or window.get('actor_count_at_write',0)<2:
            raise RuntimeError('Expected populated game scene/player not observed')
        if window.get('player_input_processing_disabled') is not True or window.get('player_input_locked') is not True:
            raise RuntimeError('Gameplay input processing is not disabled; focus clicks could alter the workload')
        if diagnostic and not screenshot:
            raise RuntimeError('No foreground game-client image retained for visual review')
        js="import fs from 'node:fs';import {auditWindowFocus} from './tools/Audit-LegoExternalBatch.mjs';const d=process.argv[1];const w=JSON.parse(fs.readFileSync(d+'/render/measurement.json','utf8').trimStart());console.log(JSON.stringify(auditWindowFocus(d,w,w,{requireNativeGate:true})));"
        audited=subprocess.run(['node','--input-type=module','-e',js,str(directory)],cwd=source,capture_output=True,text=True,check=True)
        focus=json.loads(audited.stdout)
        atomic_json(directory/'focus-audit.json',focus)
        if not focus['eligible']:
            raise RuntimeError('Fixed-window focus eligibility failed; preserve run')
        result={'case':name,'screen_percentage':scale,'diagnostic_screenshot':screenshot,
                'native_window':window,'focus':focus,'fps_measured':False}
        if not diagnostic:
            result['gpu']=summarize_gpu(directory,window,meta)
        status['completed'].append(result)
        atomic_json(root/'status.json',status)
    status.update(success=True,phase='complete')
except BaseException as exc:
    status.update(success=False,error=f'{type(exc).__name__}: {exc}')
    raise
finally:
    atomic_json(root/'status.json',status)
