import argparse,json,time,re,statistics
from pathlib import Path
from native_backend import native_server
from measure_http import http_json
from profile_dllm import atomic_json,source_manifest
from response_contract import load_workload,evaluate_response
parser=argparse.ArgumentParser(description='Calibration-only native attention selection; preserves all outcomes')
for name in ('binary','model','cache-dir','workload-file','output-dir'):parser.add_argument('--'+name,type=Path,required=True)
args=parser.parse_args();root=args.output_dir;root.mkdir(parents=True,exist_ok=False)
status={'success':None,'completed':[]};atomic_json(root/'status.json',status)
try:
 source=source_manifest()
 if source['dirty']:raise ValueError('Commit before attention calibration')
 workload,digest=load_workload(args.workload_file)
 atomic_json(root/'config.json',{'source':source,'workload_sha256':digest,'tokens':35,'steps':35,'logits_mode':'masked','rule':'Highest accepted count; tie chooses lower mean application latency; no held-out access'})
 for attention in ('on','off'):
  d=root/attention;d.mkdir();status.update(phase=attention,actions=0);atomic_json(root/'status.json',status)
  with native_server(args.binary,args.model,d/'server',cache_dir=str(args.cache_dir),tokens=35,steps=35,logits_mode='masked',flash_attention=attention) as (uri,health):
   log=(d/'server/stderr.log').read_text();effective=re.findall(r'flash_attn\s*=\s*([^\r\n]+)',log)[-1].strip();rows=[]
   body=lambda c:{'prompt':c['prompt'],'n_predict':35,'steps':35}
   atomic_json(d/'warmup.json',http_json(uri+'/completion',body(workload['cases'][0])))
   for c in workload['cases']:
    start=time.perf_counter_ns();r=http_json(uri+'/completion',body(c))
    rows.append({'case_id':c['id'],'response':r,'evaluation':evaluate_response(r,c['expected_action'],workload['contract']),'application_latency_ms':(time.perf_counter_ns()-start)/1e6})
    atomic_json(d/'responses.json',rows);status['actions']=len(rows);atomic_json(root/'status.json',status)
   result={'flash_attention':attention,'effective':effective,'actions':18,'valid':sum(r['evaluation']['valid'] for r in rows),'complete':sum(r['evaluation']['complete'] for r in rows),'mean_application_latency_ms':statistics.mean(r['application_latency_ms'] for r in rows)}
   status['completed'].append(result);atomic_json(root/'status.json',status)
 status.update(success=True,phase='complete',selected=min(status['completed'],key=lambda r:(-r['valid'],r['mean_application_latency_ms'])))
except BaseException as e:status.update(success=False,error=str(e));raise
finally:atomic_json(root/'status.json',status)
