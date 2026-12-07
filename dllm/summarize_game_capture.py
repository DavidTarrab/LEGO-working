"""Selected portable evidence from the completed user-run ETW pilot."""
import csv
import argparse
import hashlib
import json
from pathlib import Path
import statistics

from profile_dllm import atomic_json

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--batch-directory',type=Path,required=True)
parser.add_argument('--output-file',type=Path,required=True)
args=parser.parse_args()
root=args.batch_directory.resolve()
output=args.output_file
source=Path(__file__).resolve().parent.parent
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
status=read(root/'status.json')
audit=read(root/'eligibility-audit.json')
if status.get('success') is not True or len(audit['trials'])!=4:
    raise ValueError('Complete four-trial capture batch required')
if output.exists():
    raise ValueError('Preserve existing export')
systems={}
for arch in ('diffusion','autoregressive'):
    launch=read(root/arch/'server-launch.json')
    health=read(root/arch/'server-health.json')
    baseline=root/arch/'model-only'
    config=read(baseline/'config.json')
    summary=read(baseline/'summary.json')
    with (baseline/'llm.csv').open(newline='',encoding='utf-8-sig') as file:
        latencies=[float(r['latency_ms']) for r in csv.DictReader(file)]
    if config['source']['dirty'] or not summary['success']:
        raise ValueError('Baseline source/status invalid')
    systems[arch]={'server_executable_sha256':launch['executable_sha256'],
        'model_weight_sha256':launch.get('model_weight_sha256'),
        'backend_variant':launch['backend_variant'],'source':config['source'],
        'model':health.get('model'),'timing_source':config['timing_source'],
        'standalone':{'summary':summary,'warmup_actions':config['warmup_actions'],
                      'latency_individual_ms':latencies,'latency_mean_ms':statistics.mean(latencies)}}
    if arch=='autoregressive':
        systems[arch]['gguf_metadata']=read(root/'ar-gguf-metadata.json')
        systems[arch]['server_version']=(root/'ar-server-version.txt').read_text().strip()
        systems[arch]['identity_verification']='Executable/weight hashes recorded before capture; GGUF metadata/version inspected afterward'
for trial in audit['trials']:
    directory=root/trial['architecture']/f'concurrent-{trial["repetition"]:02d}'/'trial'
    config=read(directory/'llm/external/config.json')
    meta=read(directory/'experiment.json')
    trial.update(game_sha256=meta['game_sha256'],
        source=config['source'],backend_variant=config['backend_variant'],
        effective_warmup_actions=config['warmup_actions'],
        client_warmup_actions=config['client_warmup_actions'],
        external_warmup_actions=config['external_warmup_actions'],
        external_warmup_record_sha256=config['external_warmup_record_sha256'])
    metrics=read(directory/'analysis/metrics.json')
    trial['presentation_metrics']=metrics['frames']
    trial['device_observations']=metrics['gpu']
    trial['analysis_warnings']=[('gpu.csv: '+w.split('gpu.csv: ',1)[1]) if 'gpu.csv: ' in w else w for w in metrics.get('warnings',[])]
    with (directory/'llm/external/llm.csv').open(newline='',encoding='utf-8-sig') as file:
        rows=list(csv.DictReader(file))
        trial['latency_individual_ms']=[float(r['latency_ms']) for r in rows]
        trial['prompt_token_counts']=sorted({int(r['prompt_tokens']) for r in rows})
        trial['visible_output_token_counts']=sorted({int(r['generated_tokens']) for r in rows})
    responses=[json.loads(line) for line in (directory/'llm/external/responses.jsonl').read_text().splitlines()]
    trial['output_examples']=sorted({r['response']['content'] for r in responses})
render_meta=read(root/'render-only/experiment.json')
render_frames=root/'render-only/frames.csv'
from subprocess import run, PIPE
# Reuse the maintained frame parser/stream selector rather than estimate FPS
# from CSV row counts or merge multiple swapchains.
script="import {loadFrames} from './tools/Analyze-ConcurrentRun.mjs'; console.log(JSON.stringify(loadFrames(process.argv[1],{fps:60},[]).metrics));"
frame_result=run(['node','--input-type=module','-e',script,str(render_frames)],capture_output=True,text=True,check=True,cwd=source)
render= json.loads(frame_result.stdout)
window=read(root/'render-only/frames.window.json')
selected=next((s for s in window.get('stream_coverage',[]) if s['stream']==f'{render["stream"][1]}:{render["stream"][2]}'),None)
if not selected or selected['start_gap_seconds']>.25 or selected['end_gap_seconds']>.25 or window['malformed_csv_records']:
    raise ValueError('Render-only selected stream coverage invalid')
for trial in audit['trials']:
    meta=read(root/trial['architecture']/f'concurrent-{trial["repetition"]:02d}/trial/experiment.json')
    if any(meta[k]!=render_meta[k] for k in ('scene','camera','target_fps','resolution')):
        raise ValueError('Rendering control scene/graphics metadata differs')
value={'schema_version':1,'kind':'short-fixed-order-unrestricted-game-capture-pilot',
    'export_generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'capture_batch_id':root.name,'eligibility_audit':audit,'systems':systems,
    'configuration':{'seconds_per_arrival_window':30,'requested_apm':20,'canvas_or_requested_output_tokens':16,
                     'diffusion_steps':4,'repetitions_per_system':2,'resolution':render_meta['resolution'],
                     'target_fps':render_meta['target_fps'],'scene':render_meta['scene'],'camera':render_meta['camera']},
    'render_only':{'frames':render,'selected_stream_coverage':selected,'malformed_csv_records':window['malformed_csv_records']},'paper_ready':False,
    'limits':['Two 30-second repeats per system in fixed model order; one rendering control',
              'Light static template scene; camera/input history not independently reconstructed',
              'Ten requests per trial do not establish request latency tails',
              'Presentation intervals are not GPU render durations or proof of display',
              'No semantic response-quality or useful-throughput score',
              'External unrestricted model servers; no renderer-controlled diffusion admission',
              'Different models/tokenizers/backends/quantization: complete-system comparison only']}
atomic_json(output,value)
print(json.dumps({'eligible_matched_comparisons':audit['eligible_matched_comparisons'],'trials':[
    {'architecture':t['architecture'],'repetition':t['repetition'],**t['descriptive_only']} for t in audit['trials']]}))
