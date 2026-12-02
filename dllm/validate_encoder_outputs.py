"""Compare stock full logits with opt-in canvas/masked output selection before promotion."""
import argparse
import json
from pathlib import Path
import statistics
import time

from measure_http import http_json
from native_backend import native_server
from profile_dllm import atomic_json,source_manifest
from response_contract import load_workload,evaluate_response
from validate_native import PROBES,validate_sampler,controlled

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary',type=Path,required=True);p.add_argument('--stock-binary',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True);p.add_argument('--cache-dir',required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--tokens',type=int,default=35);p.add_argument('--steps',type=int,default=35)
    p.add_argument('--workload-file',type=Path,default=Path(__file__).parent/'workloads/fighter_controlled_calibration_v3.json')
    args=p.parse_args();args.output_dir.mkdir(parents=True,exist_ok=False)
    status={'success':None,'phase':'stock-reference'};atomic_json(args.output_dir/'status.json',status)
    try:
        source=source_manifest()
        if source['dirty']:raise ValueError('Commit validation source first')
        workload,digest=load_workload(args.workload_file)
        options={'cache_dir':args.cache_dir,'tokens':args.tokens,'steps':args.steps,'flash_attention':'off'}
        atomic_json(args.output_dir/'config.json',{'source':source,'workload_sha256':digest,'tokens':args.tokens,'steps':args.steps,
            'promotion_rule':'Every calibration canvas ID must match stock; actual-logit sampler, rendered/raw path and controls must pass. No held-out access.',
            'scope':'Numerical/control validation with diagnostic host timings; not final paired performance'})
        references=[]
        with native_server(args.stock_binary,args.model,args.output_dir/'stock',**options) as (uri,health):
            for case in workload['cases']:
                response=http_json(uri+'/completion',{'prompt':case['prompt'],'n_predict':args.tokens,'steps':args.steps})
                references.append(response)
                atomic_json(args.output_dir/'stock-responses.json',references)
        summaries=[]
        with native_server(args.binary,args.model,args.output_dir/'adapted',**options) as (uri,health):
            for mode in ('full-sequence','canvas','masked'):
                status.update(phase=mode,actions=0);atomic_json(args.output_dir/'status.json',status)
                probes=[]
                for prompt in PROBES:
                    response=http_json(uri+'/completion',{'prompt':prompt,'n_predict':8,'steps':4,'probe':True,'logits_mode':mode})
                    check=validate_sampler(response,args.output_dir/'adapted/probes')
                    probes.append({'response':response,'sampler_check':check})
                atomic_json(args.output_dir/(mode+'-probes.json'),probes)
                rows=[]
                for case,reference in zip(workload['cases'],references):
                    body={'prompt':case['prompt'],'n_predict':args.tokens,'steps':args.steps,'logits_mode':mode}
                    start=time.perf_counter_ns();response=http_json(uri+'/completion',body);elapsed=(time.perf_counter_ns()-start)/1e6
                    matches=response['diffusion']['canvas_ids']==reference['diffusion']['canvas_ids']
                    row={'case_id':case['id'],'response':response,'stock_canvas_match':matches,
                        'evaluation':evaluate_response(response,case['expected_action'],workload['contract']),
                        'diagnostic_application_ms':elapsed}
                    rows.append(row);atomic_json(args.output_dir/(mode+'-responses.json'),rows)
                    status['actions']=len(rows);atomic_json(args.output_dir/'status.json',status)
                raw=rows[0]['response']['diffusion']['canvas_ids']
                rendered=http_json(uri+'/tokenize',{'prompt':workload['cases'][0]['prompt']})
                repeated=http_json(uri+'/completion',{'prompt':rendered['formatted_prompt'],'prompt_format':'rendered-instruct-template',
                    'n_predict':args.tokens,'steps':args.steps,'logits_mode':mode})
                rendered_match=repeated['diffusion']['canvas_ids']==raw
                if not rendered_match:raise AssertionError('Rendered/raw native paths differ')
                controls=controlled(uri,{'prompt':workload['cases'][0]['prompt'],'n_predict':args.tokens,'steps':args.steps,'logits_mode':mode},raw)
                atomic_json(args.output_dir/(mode+'-control-checks.json'),controls)
                expected_rows=(sum(rows[0]['response']['diffusion']['logits_rows_per_forward']))
                actual_bytes=rows[0]['response']['diffusion']['logical_logit_readback_bytes']
                if expected_rows*157184*4!=actual_bytes:raise AssertionError('Incorrect logical readback accounting')
                summary={'mode':mode,'actions':len(rows),'all_stock_canvas_ids_match':all(r['stock_canvas_match'] for r in rows),
                    'valid':sum(r['evaluation']['valid'] for r in rows),'rendered_path_matches':rendered_match,
                    'sampler_checks_passed':True,'controls_passed':True,'logical_readback_bytes_first_case':actual_bytes,
                    'mean_diagnostic_application_ms':statistics.mean(r['diagnostic_application_ms'] for r in rows)}
                summary['qualified_as_output_equivalent_optimization']=summary['all_stock_canvas_ids_match']
                summaries.append(summary);atomic_json(args.output_dir/'mode-summaries.json',summaries)
                print(json.dumps(summary),flush=True)
        if not summaries[0]['all_stock_canvas_ids_match']:raise AssertionError('Adapted full-output reference differs from stock')
        status.update(success=True,phase='complete',modes=summaries,heldout_evaluated=False,paper_ready=False)
    except BaseException as exc:
        status.update(success=False,error=f'{type(exc).__name__}: {exc}');raise
    finally:atomic_json(args.output_dir/'status.json',status)

if __name__=='__main__':main()
