"""Export portable controlled-baseline evidence and standalone scientific figures."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import statistics

from controlled_baseline import read,sha
from profile_dllm import atomic_json


def distribution(values):
    values=sorted(values)
    if not values:return {'n':0}
    def quantile(p):
        index=(len(values)-1)*p;lower=math.floor(index);upper=math.ceil(index)
        return values[lower]+(values[upper]-values[lower])*(index-lower)
    return {'n':len(values),'mean':statistics.mean(values),'sample_sd':statistics.stdev(values) if len(values)>1 else None,
            'min':values[0],'p50':quantile(.5),'p95':quantile(.95),'p99':quantile(.99),'max':values[-1]}


def wilson(successes,total,z=1.959963984540054):
    if not 0<=successes<=total or total<=0:raise ValueError('Invalid binomial counts')
    p=successes/total;denominator=1+z*z/total
    center=(p+z*z/(2*total))/denominator
    half=z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/denominator
    return [max(0,center-half),min(1,center+half)]


def gpu_summary(path,window,offset):
    minutes=(-1 if offset[0]=='-' else 1)*(int(offset[1:3])*60+int(offset[-2:]))
    zone=timezone(timedelta(minutes=minutes))
    start=datetime.fromisoformat(window['start_utc'].replace('Z','+00:00'))
    duration=(int(window['end_qpc_ticks'])-int(window['start_qpc_ticks']))/window['qpc_frequency']
    end=start+timedelta(seconds=duration)
    rows=[]
    with path.open(newline='',encoding='utf-8-sig') as file:
        for row in csv.DictReader(file):
            stamp=datetime.strptime(row['timestamp'],'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=zone)
            if row['index']=='0' and start<=stamp<=end:rows.append((stamp,row))
    if not rows:raise ValueError('No device telemetry aligned to measurement')
    timestamps=[r[0] for r in rows]
    result={'samples':len(rows),'first_sample_seconds':(timestamps[0]-start).total_seconds(),
            'last_sample_seconds':(timestamps[-1]-start).total_seconds(),
            'maximum_gap_seconds':max((b-a).total_seconds() for a,b in zip(timestamps,timestamps[1:])) if len(rows)>1 else None,
            'scope':'Whole-device 200-ms NVML; includes display/background load, not model-only energy or GPU kernel durations'}
    for name,key in [('utilization_percent','utilization.gpu [%]'),('memory_used_mib','memory.used [MiB]'),
        ('power_w','power.draw [W]'),('temperature_c','temperature.gpu [C]'),('sm_clock_mhz','clocks.sm [MHz]')]:
        result[name]=distribution([float(r[key]) for _,r in rows])
    result['sample_coverage_eligible']=result['first_sample_seconds']<=.5 and duration-result['last_sample_seconds']<=.5 and (result['maximum_gap_seconds'] or float('inf'))<=1
    return result


def load_trial(block,cell,offset):
    run=block/'measurement'
    config=read(run/'config.json');summary=read(run/'summary.json')
    if config['source']['dirty'] or config['deadline_mode']!='fixed-application' or summary['actions']+summary['skipped_arrivals']!=summary['offered_arrivals']:
        raise ValueError('Invalid clean-source/deadline/offered ledger')
    with (run/'llm.csv').open(newline='') as file:rows=list(csv.DictReader(file))
    if len(rows)!=summary['actions']:raise ValueError('Completed CSV row count differs from summary')
    return cell|summary|{'latency_ms':distribution([float(r['latency_ms']) for r in rows]),
        'service_ms':distribution([float(r['service_ms']) for r in rows]),
        'output_tokens':distribution([int(r['generated_tokens']) for r in rows]),
        'gpu':gpu_summary(block/'gpu.csv',read(run/'measurement.json'),offset)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('frozen-dir','qualification','matrix','native-calibration','ar-calibration','output-dir'):
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    frozen=read(args.frozen_dir/'frozen.json');qualified=read(args.qualification/'status.json')
    status=read(args.matrix/'status.json');matrix_config=read(args.matrix/'config.json')
    if status['success'] is not True or qualified['success'] is not True:raise ValueError('Do not export failed/incomplete batches as successful evidence')
    if matrix_config['frozen_sha256']!=sha(args.frozen_dir/'frozen.json'):raise ValueError('Matrix does not belong to frozen configuration')
    args.output_dir.mkdir(parents=True,exist_ok=False)
    quality=[]
    for architecture in ('ar','native'):
        rows=read(args.qualification/architecture/'responses.json')
        record=next(r for r in qualified['completed'] if r['architecture']==architecture).copy()
        record['accepted_fraction_wilson_95']=wilson(record['valid'],record['actions'])
        record['output_tokens']=distribution([r['response']['timings']['predicted_n'] for r in rows])
        record['per_action']={action:{'n':sum(r['evaluation']['expected_action']==action for r in rows),
            'accepted':sum(r['evaluation']['expected_action']==action and r['evaluation']['valid'] for r in rows)} for action in ('attack','dodge','retreat')}
        record['cases']=[{'case_id':r['case_id'],'evaluation':r['evaluation'],'content':r['response']['content'],
                         'visible_or_predicted_token_count':r['response']['timings']['predicted_n'],
                         'output_ids':r['response'].get('tokens',r['response'].get('diffusion',{}).get('canvas_ids'))} for r in rows]
        quality.append(record)
    trials=[]
    for cell in frozen['cell_plan']:
        trials.append(load_trial(args.matrix/cell['label'],cell,matrix_config['gpu_utc_offset']))
    groups=[]
    for rate in frozen['rates']:
        for architecture in ('ar','native'):
            rows=[r for r in trials if r['apm']==rate and r['architecture']==architecture]
            if len(rows)!=frozen['repetitions']:raise ValueError('Missing planned repetition')
            groups.append({'apm':rate,'architecture':architecture,'repetitions':len(rows),
                **{key:distribution([r[key] for r in rows]) for key in ('achieved_apm','complete_on_time_apm','valid_on_time_apm','valid_on_time_offered_fraction')},
                'pooled_completed':sum(r['actions'] for r in rows),'pooled_valid':sum(r['valid_responses'] for r in rows),
                'pooled_offered':sum(r['offered_arrivals'] for r in rows),'pooled_skipped':sum(r['skipped_arrivals'] for r in rows)})
    portable={'kind':'controlled-standalone-quality-and-offered-load','source':frozen['source'],
        'frozen_sha256':sha(args.frozen_dir/'frozen.json'),'gpu':frozen['gpu'],
        'contract':frozen['contract'],'quality_target':frozen['quality_target'],'heldout_sha256':frozen['heldout_sha256'],
        'performance_workload_sha256':frozen['performance_workload_sha256'],'performance_case_ids':frozen['performance_case_ids'],
        'configuration':{'deadline_ms':frozen['deadline_ms'],'context':frozen['context'],'threads':frozen['threads'],
            'cross_request_prompt_cache':False,'seconds_per_cell':frozen['seconds'],'preconditioning_seconds':frozen['preconditioning_seconds'],
            'ar':{key:frozen['ar'][key] for key in ('tokens','flash_attention','binding')},
            'native':{key:frozen['native'][key] for key in ('tokens','steps','logits_mode','flash_attention','binding')}},
        'canvas_calibration':read(args.native_calibration/'status.json')['completed'],
        'ar_attention_calibration':read(args.ar_calibration/'status.json')['completed'],
        'heldout':quality,'trials':trials,'groups':groups,
        'matched_quality_target_met':qualified['matched_quality_target_met'],'paper_ready':False,
        'continuation_of_pretest_freeze':frozen.get('continuation_of_pretest_freeze'),
        'quality_evaluation_config':read(args.qualification/'config.json'),
        'limits':['The acceptance task uses three common worked examples and fixed factual sentences; it does not measure open-ended prose or gameplay optimality.',
            'Quality target is a point-estimate gate on 96 held-out states; Wilson intervals are shown and can cross the target.',
            'The fixed 12-case balanced performance subset was frozen before any held-out outputs; no favorable-case selection.',
            'Single outstanding, no queue: arrivals during service are dropped. This offered-load policy can produce staircase throughput.',
            'Three repetitions give run variation; per-request quantiles are descriptive and not independent trials or pooled tail estimates.',
            'No new game frames or renderer-controlled admission follow from standalone results.']}
    atomic_json(args.output_dir/'controlled-baseline.json',portable)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    for architecture,label,color in [('ar','AR','#2266aa'),('native','Diffusion','#bc542a')]:
        rows=[r for r in groups if r['architecture']==architecture]
        for ax,metric in zip(axes,('valid_on_time_apm','valid_on_time_offered_fraction')):
            means=[r[metric]['mean'] for r in rows]
            ax.errorbar([r['apm'] for r in rows],means,yerr=[[m-r[metric]['min'] for m,r in zip(means,rows)],
                [r[metric]['max']-m for m,r in zip(means,rows)]],label=label,color=color,marker='o',capsize=3)
            ax.set_xlabel('Offered actions/minute');ax.grid(alpha=.25);ax.legend()
    axes[0].set_ylabel('Correct, complete, on-time actions/minute')
    axes[1].set_ylabel('Correct, complete, on-time / all offered');axes[1].set_ylim(0,1.05)
    fig.suptitle('Standalone controlled-language service; 5 s deadline\nMean and observed range of three 120 s trials')
    fig.savefig(args.output_dir/'controlled-baseline.svg');fig.savefig(args.output_dir/'controlled-baseline.png',dpi=180)
    plt.close(fig)
    print(json.dumps({'trials':len(trials),'matched_quality_target_met':portable['matched_quality_target_met'],'paper_ready':False}))


if __name__=='__main__':main()
