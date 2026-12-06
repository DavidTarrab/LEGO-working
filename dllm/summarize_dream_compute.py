"""Portable actual-work and balanced timing summary; run after the independent audit."""
import argparse
import json
import math
from pathlib import Path
import statistics as st


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('study','audit','output-dir'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    import hashlib
    def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    def stats(values):
        x=sorted(values);return dict(n=len(x),mean=st.mean(x),sd=st.stdev(x) if len(x)>1 else 0,min=x[0],median=st.median(x),p95_descriptive=x[math.ceil(.95*len(x))-1],max=x[-1])
    study=read(a.study);audit=read(a.audit)
    if audit.get('success') is not True or audit['study_sha256']!=sha(a.study):raise ValueError('Matching independent audit required')
    gate=Path(study['qualification']);timing=Path(study['timing']);runner=read(study['config']);conditions={};rounds=[];hashes={}
    for label in runner['conditions']:
        samples=[];runs=[]
        for round in range(1,7):
            block=timing/(f'r{round:02d}-'+label);rows=read(block/'responses.json');result=read(block/'result.json')
            hashes[block.name]=sha(block/'responses.json');rounds.append(result);runs.append(result)
            samples.extend(dict(generation_ms=r['response']['diffusion']['generation_wall_ms'],http_ms=r['http_ms'],process_cpu_ms=r['process_cpu_ms'],
                actual_forwards=r['response']['diffusion']['executed_forwards']) for r in rows)
        conditions[label]=dict(action_distribution={key:stats([r[key] for r in samples]) for key in samples[0]},
            round_means={key:stats([r[key] for r in runs]) for key in ('generation_ms','http_ms','process_cpu_ms')},
            actual_forward_counts=sorted({r['actual_forwards'] for r in samples}))
    contrasts={}
    for name,before,after in [('instrumentation','baseline-v2','new-preserve'),('elision','new-preserve','new-elide'),('overall','baseline-v2','new-elide')]:
        b={r['round']:r for r in rounds if r['condition']==before};c={r['round']:r for r in rounds if r['condition']==after}
        delta=[b[r]['generation_ms']-c[r]['generation_ms'] for r in range(1,7)];mean=st.mean(delta);half=2.570581835636305*st.stdev(delta)/math.sqrt(6)
        contrasts[name]=dict(before=before,after=after,paired_reduction_ms=stats(delta),paired_round_t95_descriptive=[mean-half,mean+half],
            percent_generation_reduction=100*(1-conditions[after]['round_means']['generation_ms']['mean']/conditions[before]['round_means']['generation_ms']['mean']))
    quality={};evidence=[]
    for label in ('gpu-elide','diagnostic24-cpu','diagnostic24-elide'):
        rows=read(gate/label/'responses.json');quality[label]=dict(cases=len(rows),complete=sum(r['evaluation']['complete'] for r in rows),
            valid=sum(r['evaluation']['valid'] for r in rows),actual_forward_counts=sorted({r['response']['diffusion']['executed_forwards'] for r in rows}))
        for r in rows:evidence.append(dict(condition=label,case_id=r['case_id'],content=r['response']['content'],evaluation=r['evaluation'],
            visible_ids=r['response']['diffusion']['output_ids'],canvas_sha256=hashlib.sha256(json.dumps(r['response']['diffusion']['canvas_ids'],separators=(',',':')).encode()).hexdigest(),
            actual_forwards=r['response']['diffusion']['executed_forwards'],work_policy=r['response']['diffusion']['work_policy']))
    result=dict(schema_version=1,study='Dream exact unused-forward reduction and independent position/pass bounds',
        hardware=runner['gpu'],environment=runner['environment'],source=runner['source'],
        design=dict(static_positions=32,scheduled_passes=32,conditions=runner['conditions'],rounds=6,states_per_cell=6,
            diagnostic_positions=24,diagnostic_scheduled_passes=32,new_canvas_selected=False,pass_count_optimized=False),
        ordinary=conditions,paired_contrasts=contrasts,rounds=rounds,quality=quality,
        qualification=read(gate/'status.json'),
        hashes=dict(study=sha(a.study),audit=sha(a.audit),qualification_status=sha(gate/'status.json'),qualification_config=sha(gate/'config.json'),
            plan=sha(study['plan']),new_worker=runner['new_worker_sha256'],baseline_worker=runner['baseline_worker_sha256'],exporter=sha(Path(__file__)),timed_rows=hashes),
        old_evaluation_reused_for_numerical_regression_only=True,paper_ready=False,game_or_achieved_apm_measured=False,
        scope='Six balanced ordinary rounds on known states; t intervals describe round variation. Exact output regression is not fresh quality evidence. Diagnostic24 is not a selected replacement canvas.')
    a.output_dir.mkdir(parents=True,exist_ok=False)
    for name,value in [('dream-compute.json',result),('regression-cases.json',evidence)]:
        (a.output_dir/name).write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
    import csv
    with (a.output_dir/'rounds.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rounds[0]));writer.writeheader();writer.writerows(rounds)
    print(json.dumps(dict(success=True,conditions={k:v['round_means']['generation_ms']['mean'] for k,v in conditions.items()})))


if __name__=='__main__':main()
