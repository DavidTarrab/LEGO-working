"""Native tokenizer, CPU/CUDA numerical checks, deterministic generation and cooperative controls."""
import argparse
import json
from pathlib import Path
import subprocess
import threading
import time
from urllib.error import HTTPError

from measure_http import http_json
from native_backend import native_server,sha
from profile_dllm import atomic_json,source_manifest
from response_contract import SYSTEM,load_workload,evaluate_response
from runtime import MODEL_ID,MODEL_REVISION,VALIDATION_PROMPT

PROBES=['Reply with exactly the word dodge.','What is two plus two? Answer briefly.','Choose attack if the enemy is near.']

def validate_sampler(response,probe_directory):
    import numpy as np
    import torch
    predictions=[]
    for row in response['diffusion']['first_pass_predictions']:
        values=np.fromfile(probe_directory/row['logits_file'],dtype='<f4')
        if values.size!=157184 or not np.isfinite(values).all():raise AssertionError('Invalid retained CUDA logits')
        logits=torch.from_numpy(values).double()
        token=int(logits.argmax());probability=float(logits.softmax(dim=0)[token])
        if token!=row['token'] or abs(probability-row['confidence'])>1e-8:
            raise AssertionError('Native sampler differs from independent retained-logit calculation')
        predictions.append((probability,row['position'],token))
    count=response['diffusion']['transfer_counts'][0]
    expected=[156895]*len(predictions)
    for _,position,token in sorted(predictions,key=lambda r:(-r[0],r[1]))[:count]:expected[position]=token
    if expected!=response['diffusion']['first_step_canvas_ids']:raise AssertionError('Native confidence transfer differs from independent reference')
    return {'positions':len(predictions),'argmax_and_probability_match':True,'first_step_transfer_match':True,'confidence_atol':1e-8}

def controlled(uri,body,reference):
    results,errors=[],[]
    def run():
        try:results.append(http_json(uri+'/completion',body))
        except BaseException as exc:errors.append(exc)
    worker=threading.Thread(target=run);worker.start()
    try:
        deadline=time.monotonic()+60
        while True:
            state=http_json(uri+'/status')['control']
            if state['running'] and state['completed_chunks']>=1:break
            if not worker.is_alive() or time.monotonic()>deadline:raise AssertionError('Could not observe an in-flight native step')
            time.sleep(.005)
        paused=http_json(uri+'/control',{'action':'pause','wait_ms':5000})
        if not paused['paused']:raise AssertionError('Native pause was not acknowledged')
        before=paused['completed_chunks'];time.sleep(.1)
        after=http_json(uri+'/status')['control']
        if not after['paused'] or after['completed_chunks']!=before:raise AssertionError('Progress changed during acknowledged pause')
        http_json(uri+'/control',{'action':'resume'})
        worker.join(300)
        if worker.is_alive() or errors or results[0]['diffusion']['canvas_ids']!=reference:
            raise AssertionError('Pause/resume output differs or request failed')
        resumed=results.pop()
        http_json(uri+'/control',{'action':'pause'})
        worker=threading.Thread(target=run);worker.start()
        deadline=time.monotonic()+30
        while not http_json(uri+'/status')['control']['paused']:
            if time.monotonic()>deadline:raise AssertionError('Stop test did not reach a pause')
            time.sleep(.01)
        http_json(uri+'/control',{'action':'stop'});worker.join(30)
        if worker.is_alive() or results or len(errors)!=1 or not isinstance(errors[0],HTTPError) or errors[0].code!=409:
            raise AssertionError('Stop while paused failed')
        recovered=http_json(uri+'/completion',body)
        if recovered['diffusion']['canvas_ids']!=reference:raise AssertionError('Recovery output differs')
        return {'pause_resume_output_match':True,'frozen_completed_steps':before,'stop_while_paused':True,
            'recovery_after_stop':True,'resumed_canvas_ids':resumed['diffusion']['canvas_ids']}
    finally:
        http_json(uri+'/control',{'action':'stop'});worker.join(30)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary',type=Path,required=True)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--cache-dir',required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--tokens',type=int,default=64)
    parser.add_argument('--steps',type=int,default=64)
    parser.add_argument('--flash-attention',choices=['auto','on','off'],default='off')
    parser.add_argument('--logits-mode',choices=['full-sequence','canvas','masked'],default='full-sequence')
    parser.add_argument('--encoder-validation',type=Path)
    parser.add_argument('--workload-file',type=Path,default=Path(__file__).parent/'workloads/fighter_action_reason_v2.json')
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=False)
    status={'success':None,'phase':'portable-native-tests'}
    atomic_json(args.output_dir/'status.json',status)
    try:
        source=source_manifest()
        if source['dirty']:raise ValueError('Commit the source before collecting native validation')
        encoder_gate=None
        if args.logits_mode!='full-sequence':
            if not args.encoder_validation:raise ValueError('Selective outputs require completed stock-output qualification')
            ready=json.loads((args.encoder_validation/'status.json').read_text())
            qualified_config=json.loads((args.encoder_validation/'config.json').read_text())
            launch=json.loads((args.encoder_validation/'adapted/server-launch.json').read_text())
            if ready['success'] is not True or launch['executable_sha256']!=sha(args.binary) or launch['model_weight_sha256']!=sha(args.model):
                raise ValueError('Encoder qualification does not bind the selected binary/model')
            if (qualified_config['tokens'],qualified_config['steps'])!=(args.tokens,args.steps) or qualified_config['workload_sha256']!=load_workload(args.workload_file)[1]:
                raise ValueError('Encoder qualification does not bind the selected canvas/workload')
            encoder_gate=next((r for r in ready['modes'] if r['mode']==args.logits_mode),None)
            if not encoder_gate or encoder_gate['qualified_as_output_equivalent_optimization'] is not True:
                raise ValueError('Selected encoder mode failed stock-output equivalence')
        subprocess.run([str(args.binary.with_name('lego-diffusion-sampler-test.exe'))],check=True)
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained(MODEL_ID,revision=MODEL_REVISION,cache_dir=args.cache_dir,local_files_only=True,trust_remote_code=True)
        options={'cache_dir':args.cache_dir,'tokens':args.tokens,'steps':args.steps,'flash_attention':args.flash_attention,'logits_mode':args.logits_mode}
        cpu=[]
        status['phase']='cpu-reference-probes';atomic_json(args.output_dir/'status.json',status)
        with native_server(args.binary,args.model,args.output_dir/'cpu-reference',cpu_only=True,**options) as (uri,health):
            for prompt in PROBES:
                cpu.append(http_json(uri+'/completion',{'prompt':prompt,'n_predict':8,'steps':4,'probe':True}))
        atomic_json(args.output_dir/'cpu-probes.json',cpu)
        status['phase']='cuda-validation';atomic_json(args.output_dir/'status.json',status)
        with native_server(args.binary,args.model,args.output_dir/'cuda',**options) as (uri,health):
            fixture=args.workload_file
            workload,workload_hash=load_workload(fixture)
            tokenizer_checks=[]
            for prompt in [VALIDATION_PROMPT,*PROBES,'A café: 你好!\nWhitespace  check.',*[r['prompt'] for r in workload['cases']]]:
                actual=http_json(uri+'/tokenize',{'prompt':prompt})
                formatted=tokenizer.apply_chat_template([{'role':'system','content':SYSTEM},{'role':'user','content':prompt}],add_generation_prompt=True,tokenize=False)
                expected=tokenizer(formatted,add_special_tokens=False).input_ids
                match=formatted==actual['formatted_prompt'] and expected==actual['input_ids']
                tokenizer_checks.append({'prompt':prompt,'match':match,'input_ids':expected,'native_input_ids':actual['input_ids']})
                if not match:raise AssertionError('Native chat template/token IDs differ from pinned HF reference')
            atomic_json(args.output_dir/'tokenizer-checks.json',tokenizer_checks)
            gpu=[];same=0;total=0;largest_error=0;sampler_checks=[]
            for prompt,reference in zip(PROBES,cpu):
                actual=http_json(uri+'/completion',{'prompt':prompt,'n_predict':8,'steps':4,'probe':True})
                gpu.append(actual)
                sampler_checks.append(validate_sampler(actual,args.output_dir/'cuda/probes'))
                if len(actual['diffusion']['first_pass_predictions'])!=8 or len(reference['diffusion']['first_pass_predictions'])!=8:
                    raise AssertionError('Missing CPU/CUDA probe positions')
                for a,b in zip(actual['diffusion']['first_pass_predictions'],reference['diffusion']['first_pass_predictions']):
                    same+=a['token']==b['token'];total+=1
                    largest_error=max(largest_error,abs(a['confidence']-b['confidence']))
            atomic_json(args.output_dir/'cuda-probes.json',gpu)
            numeric={'top1_matches':same,'positions':total,'top1_fraction':same/total,
                'max_confidence_abs_difference':largest_error,'required_top1_fraction':.90,
                'legacy_confidence_atol':.02,'legacy_confidence_check_passed':largest_error<=.02,
                'scope':'CPU/CUDA mixed-precision diagnostic; exact probability parity is not established or required by protocol v2'}
            atomic_json(args.output_dir/'numerical-checks.json',numeric)
            atomic_json(args.output_dir/'sampler-logit-checks.json',sampler_checks)
            if same/total<.90:raise AssertionError('CPU/CUDA top-1 diagnostic differs at over 10 percent of positions')
            references=[]
            for prompt in [VALIDATION_PROMPT,*PROBES[:2]]:
                body={'prompt':prompt,'n_predict':args.tokens,'steps':args.steps}
                a=http_json(uri+'/completion',body);b=http_json(uri+'/completion',body)
                if a['diffusion']['canvas_ids']!=b['diffusion']['canvas_ids']:raise AssertionError('Native repeated outputs are not deterministic')
                references.append({'prompt':prompt,'match':True,'response':a})
            atomic_json(args.output_dir/'repeat-checks.json',references)
            controls=controlled(uri,{'prompt':VALIDATION_PROMPT,'n_predict':args.tokens,'steps':args.steps},references[0]['response']['diffusion']['canvas_ids'])
            atomic_json(args.output_dir/'control-checks.json',controls)
            for body in ({'prompt':'x','n_predict':True},{'prompt':'x','steps':0},{'prompt':'x','n_predict':4294967360},
                         {'prompt':'x','cache_prompt':True},{'prompt':'x','temperature':.5},{'prompt':'x','skip_layers':1},
                         {'prompt':'<|mask|>'},{'prompt':'x','unknown':1}):
                try:http_json(uri+'/completion',body)
                except HTTPError as exc:
                    if exc.code!=400:raise
                else:raise AssertionError('Invalid native request was accepted')
            atomic_json(args.output_dir/'validation.json',{'success':True,'protocol':'native-v2-retained-cuda-logit-reference','source':source,'model':health['model'],
                'tokens':args.tokens,'steps':args.steps,'model_weight_sha256':sha(args.model),'executable_sha256':sha(args.binary),
                'build':json.loads((args.binary.parent/'build-info.json').read_text(encoding='utf-8-sig')),
                'tokenizer_cases':len(tokenizer_checks),'numerical_checks':numeric,'sampler_logit_checks':sampler_checks,'controls':controls,
                'encoder_output_qualification':encoder_gate,
                'workload_sha256':workload_hash,'cuda_graphs_requested':True,'quality_qualified':False,
                'scope':'Native conversion/tokenizer/numerical/control validation; response quality and game admission remain separate'})
        status.update(success=True,phase='complete')
    except BaseException as exc:
        status.update(success=False,error=f'{type(exc).__name__}: {exc}');raise
    finally:atomic_json(args.output_dir/'status.json',status)

if __name__=='__main__':main()
