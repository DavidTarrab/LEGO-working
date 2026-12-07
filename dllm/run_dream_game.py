"""Launch the survival game and one fixed-budget, game-admitted Dream dialogue edit."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import uuid

sys.path.insert(0,str(Path(__file__).resolve().parent))
from dream_editor_backend import check_edit_response,editor_server,make_dialogue_edit_request
from dream_work import same_output
from measure_http import http_json
from model_profiles import PROFILES
from native_backend import sha
from primary_pair import read
from profile_dllm import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('binary','manifest','dataset','game','output-dir'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--case-id',default='oot-saria-0876-angry')
    p.add_argument('--steps',type=int,default=24)
    p.add_argument('--policy',type=int,choices=(0,1,2),default=0)
    p.add_argument('--check-reference',action='store_true')
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
    manifest=read(a.manifest)
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(Path(manifest['sources_root'])/'dream'),trust_remote_code=True,local_files_only=True)
    case=next(case for case in read(a.dataset/'editing-workload.json')['cases'] if case['id']==a.case_id)
    emotion='irritated and scolding' if case['target_tone']=='angry' else 'sad and disappointed'
    prompt=(case['prompt']+'\nMake Saria sound clearly '+emotion+' toward Link. '
            'Keep the locations, important information and gameplay instructions. '
            'Write a complete passage of approximately the original length.')
    request=make_dialogue_edit_request(tokenizer,case['original_dialogue'],prompt,steps=a.steps)
    mapping='Local\\LEGO-Dream-'+uuid.uuid4().hex
    state=dict(success=None,phase='starting');atomic_json(a.output_dir/'status.json',state)
    game=None;reference=None
    try:
        if a.check_reference:
            with editor_server(a.binary,manifest,a.output_dir/'reference-server') as (uri,_):
                reference=http_json(uri+'/completion',request)
                check_edit_response(request,reference,set(PROFILES['dream']['eos_ids']))
                atomic_json(a.output_dir/'reference.json',reference)
        with editor_server(a.binary,manifest,a.output_dir/'server',game_admission_mapping=mapping) as (uri,_):
            output=(a.output_dir/'game-response.json').resolve()
            bundle=dict(endpoint=uri,game_admission_mapping=mapping,output_file=str(output),
                        policy=a.policy,fps=60,original_dialogue=case['original_dialogue'],request=request)
            atomic_json(a.output_dir/'dialogue-request.json',bundle)
            command=[str(a.game.resolve()),'/Game/Maps/Landscape_Map','-d3d12','-windowed','-ResX=1280','-ResY=720',
                '-nosplash','-nosound','-unattended','-LegoQuitAfterRun',
                '-LegoGameAdmission='+mapping,'-LegoDreamPolicy='+str(a.policy),
                '-LegoDreamRequest='+str((a.output_dir/'dialogue-request.json').resolve()),
                '-abslog='+str((a.output_dir/'game.log').resolve())]
            atomic_json(a.output_dir/'launch.json',dict(command=command,worker_sha256=sha(a.binary),
                game_sha256=sha(a.game),manifest_sha256=sha(a.manifest),case_id=a.case_id,
                scheduling='idle-state-whole-forward-v1',policy=a.policy,steps=a.steps,
                scope='Functional integration; no foreground/capture qualification or frame/deadline claim.'))
            game=subprocess.Popen(command,cwd=a.game.parent)
            state.update(phase='game-running',game_pid=game.pid);atomic_json(a.output_dir/'status.json',state)
            try:code=game.wait(timeout=180)
            except subprocess.TimeoutExpired:
                game.terminate();game.wait(15);raise RuntimeError('Game/controller did not finish')
            atomic_json(a.output_dir/'game-process.json',dict(pid=game.pid,exit_code=code))
            if code or not output.exists():raise RuntimeError('Game exited without a complete controller response')
            record=read(output)
            if not record['success']:raise RuntimeError('Game controller rejected or failed the edit')
            response=record['response'];check=check_edit_response(request,response,set(PROFILES['dream']['eos_ids']))
            admission=response['diffusion']['game_admission']
            if not admission['enabled'] or admission['mapping']!=mapping or admission['owner_pid']!=record['game_pid'] or admission['admitted_forwards']!=check['actual_forwards']:
                raise ValueError('Game-to-worker admission ledger differs')
            if a.policy!=2 and any(row['flags']&(4|8) or not row['frames'] or not row['gpu_submissions'] or (a.policy==1 and row['frame']) for row in admission['records']):
                raise ValueError('Admitted during tracked game work')
            if reference is not None and not same_output(reference,response):raise ValueError('Scheduling changed the seeded model result')
            state.update(success=True,phase='complete',structural_check=check,
                reference_canvas_match=same_output(reference,response) if reference is not None else None,
                game_admission_wait_ms=admission['wait_ms'],controller_wall_ms=record['controller_wall_ms'],
                game_controller_pid=record['game_pid'],admitted_forwards=admission['admitted_forwards'])
    except BaseException as exc:
        state.update(success=False,error=f'{type(exc).__name__}: {exc}');raise
    finally:
        if game is not None and game.poll() is None:game.terminate();game.wait(15)
        atomic_json(a.output_dir/'status.json',state)
    print(json.dumps(state),flush=True)


if __name__=='__main__':main()
