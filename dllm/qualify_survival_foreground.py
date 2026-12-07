"""Owned-window integration checks; no frame-performance measurement."""
import argparse
import socket
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time

from measure_http import QpcClock, game_origin
from profile_dllm import atomic_json, source_manifest

ROOT = None
NEW = None
OLD = None  # Legacy-package mode is retained as a reusable explicit diagnostic.
user = ctypes.WinDLL('user32',use_last_error=True)
CALLBACK = ctypes.WINFUNCTYPE(wintypes.BOOL,wintypes.HWND,wintypes.LPARAM)
user.EnumWindows.argtypes = [CALLBACK,wintypes.LPARAM]
user.GetWindowThreadProcessId.argtypes = [wintypes.HWND,ctypes.POINTER(wintypes.DWORD)]
user.GetForegroundWindow.restype = wintypes.HWND
user.GetClassNameW.argtypes = [wintypes.HWND,wintypes.LPWSTR,ctypes.c_int]
user.ShowWindow.argtypes = [wintypes.HWND,ctypes.c_int]
user.SetForegroundWindow.argtypes = [wintypes.HWND]
user.IsIconic.argtypes = [wintypes.HWND]
user.PostMessageW.argtypes = [wintypes.HWND,wintypes.UINT,wintypes.WPARAM,wintypes.LPARAM]


def window_for(pid):
    found=[]
    @CALLBACK
    def visit(hwnd, unused):
        owner=wintypes.DWORD()
        user.GetWindowThreadProcessId(hwnd,ctypes.byref(owner))
        name=ctypes.create_unicode_buffer(256)
        user.GetClassNameW(hwnd,name,256)
        if owner.value==pid and name.value=='UnrealWindow':
            found.append(hwnd)
        return True
    user.EnumWindows(visit,0)
    return found[0] if len(found)==1 else None


def read(path):
    try:
        return json.loads(path.read_text(encoding='utf-8-sig'))
    except (FileNotFoundError,PermissionError,json.JSONDecodeError):
        return None


def run_case(name, exe, mode):
    directory=ROOT/name
    directory.mkdir()
    render=directory/'render'
    args=[str(exe),'/Game/Maps/Landscape_Map',
          '-game','-dx12','-windowed','-ResX=960','-ResY=540','-unattended','-nosplash','-nosound',
          '-LegoRenderOnly','-LegoRequireStableFocus','-LegoWarmup=5','-LegoSeed=1','-nosteam',('-LegoFocusTimeout=10' if mode=='background-timeout' else '-LegoFocusTimeout=90'),'-LegoSeconds=5','-LegoFPS=60',
          '-LegoQuitAfterRun',f'-LegoRenderOutput={render}',f'-UserDir={directory/"userdata"}',
          f'-abslog={directory/"game.log"}','-stdout','-FullStdOutLogOutput']
    atomic_json(directory/'config.json',{'kind':'native-package-focus-integration-not-benchmark',
        'mode':mode,'game_sha256':hashlib.sha256(exe.read_bytes()).hexdigest(),
        'arguments':args,'source':source_manifest()})
    hwnd=None
    observations=[]
    active_at=None
    acquired=False
    minimized=False
    rejected=False
    status={'success':None,'mode':mode}
    atomic_json(directory/'status.json',status)
    with (directory/'stdout.log').open('x',encoding='utf-8') as out, (directory/'stderr.log').open('x',encoding='utf-8') as err:
        proc=subprocess.Popen(args,stdout=out,stderr=err)
        try:
            deadline=time.monotonic()+120
            while proc.poll() is None:
                if time.monotonic()>deadline:
                    raise TimeoutError('Owned game did not exit')
                hwnd=window_for(proc.pid) or hwnd
                measurement=read(render/'measurement.json')
                ready=read(render/'readiness.json')
                if hwnd:
                    if mode=='background-timeout':
                        user.ShowWindow(hwnd,6)
                    elif not acquired:
                        user.ShowWindow(hwnd,9)
                        user.SetForegroundWindow(hwnd)
                        acquired=user.GetForegroundWindow()==hwnd
                    if measurement and active_at is None:
                        active_at=time.monotonic()
                    if mode=='focus-loss-detection' and active_at and time.monotonic()-active_at>=2 and not minimized:
                        user.ShowWindow(hwnd,6)
                        minimized=True
                    observations.append({'time_utc':datetime.now(timezone.utc).isoformat(),
                        'foreground':user.GetForegroundWindow()==hwnd,'minimized':bool(user.IsIconic(hwnd)),
                        'ready_state':ready.get('state') if ready else None})
                if mode=='old-package-rejection' and measurement and not rejected:
                    try:
                        game_origin(render/'measurement.json',QpcClock(),require_focus_gate=True)
                    except ValueError as exc:
                        if 'foreground gate' not in str(exc):
                            raise
                        rejected=True
                    else:
                        raise AssertionError('Old game package passed strict gate')
                time.sleep(.1)
            if proc.returncode:
                raise RuntimeError(f'Game exited {proc.returncode}')
            value=read(render/'measurement.json')
            ready=read(render/'readiness.json')
            if mode=='background-timeout':
                if value is not None or not ready or ready.get('state')!='failed-focus-timeout':
                    raise AssertionError('Background case created a measurement or missed timeout')
                if not any(o['ready_state']=='waiting-for-stable-foreground' and (not o['foreground'] or o['minimized']) for o in observations):
                    raise AssertionError('No observed background waiting state')
            elif mode=='old-package-rejection':
                if not rejected:
                    raise AssertionError('No old-package rejection observed')
            else:
                if not value or value.get('complete') is not True or value.get('schema_version')!=3 or value.get('focus_visibility_checked') is not True or value.get('focus_gate_satisfied') is not True:
                    raise AssertionError('New package did not complete a focus-gated measurement')
                if not value.get('start_utc') or value.get('focus_lead_in_seconds',0)<2:
                    raise AssertionError('Missing UTC or lead-in')
                losses=value['focus_loss_qpc_ticks']
                if mode=='foreground-success' and losses:
                    raise AssertionError('Positive case lost focus; retain and exclude')
                if mode=='focus-loss-detection' and (not minimized or not losses or not all(int(value['start_qpc_ticks'])<=int(t)<=int(value['end_qpc_ticks']) for t in losses)):
                    raise AssertionError('Native game did not record injected focus loss')
            status.update(success=True,exit_code=proc.returncode,strict_old_package_rejected=rejected,
                          observation_count=len(observations),measurement=value,readiness=ready)
        except BaseException as exc:
            status.update(success=False,error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            if proc.poll() is None:
                if hwnd:
                    user.PostMessageW(hwnd,0x0010,0,0)
                try:
                    proc.wait(10)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait(10)
            atomic_json(directory/'observations.json',observations)
            atomic_json(directory/'status.json',status)


def main():
    global ROOT,NEW
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--game-exe',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--negative-validation',type=Path,required=True)
    args=p.parse_args();ROOT=args.output_dir;NEW=args.game_exe.resolve()
    if source_manifest()['dirty']:raise ValueError('Commit source before foreground qualification')
    negative=json.loads((args.negative_validation/'status.json').read_text())
    negative_config=json.loads((args.negative_validation/'background-timeout/config.json').read_text())
    if negative['success'] is not True or negative_config['game_sha256']!=hashlib.sha256(NEW.read_bytes()).hexdigest():
        raise ValueError('Require successful minimized-start rejection for this game package')
    with socket.socket() as check:
        if check.connect_ex(('127.0.0.1',8087))==0:raise RuntimeError('Stop model jobs before game qualification')
    ROOT.mkdir(parents=True,exist_ok=False)
    atomic_json(ROOT/'config.json',{'source':source_manifest(),'game_sha256':hashlib.sha256(NEW.read_bytes()).hexdigest(),
        'scope':'Foreground/visibility positive and injected-loss integration; no frame benchmark'})
    overall={'success':None,'completed':[]}
    try:
        for name in ('foreground-success','focus-loss-detection'):
            overall['phase']=name;atomic_json(ROOT/'status.json',overall)
            run_case(name,NEW,name);overall['completed'].append(name)
        overall.update(success=True,phase='complete')
    except BaseException as exc:
        overall.update(success=False,error=f'{type(exc).__name__}: {exc}');raise
    finally:atomic_json(ROOT/'status.json',overall)

if __name__=='__main__':main()
