"""Paced HTTP requests with QPC arrival deadlines and retained response evidence.

Supports both llama-server and the diffusion server. Optional game window uses
the game's real QPC start; request drain stays in the measured interval. The
orchestrator must keep rendering alive through that drain and verify coverage.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import random
import time
from urllib.request import Request, urlopen

from profile_dllm import atomic_json, source_manifest
from runtime import VALIDATION_PROMPT
from response_contract import SYSTEM, CONTRACT, CONTROLLED_CONTRACT, EVALUATOR_VERSION, load_workload, evaluate_response


class QpcClock:
    def __init__(self):
        if os.name == "nt":
            self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            self.kernel.QueryPerformanceCounter.argtypes = [ctypes.POINTER(ctypes.c_longlong)]
            self.kernel.QueryPerformanceFrequency.argtypes = [ctypes.POINTER(ctypes.c_longlong)]
            frequency = ctypes.c_longlong()
            if not self.kernel.QueryPerformanceFrequency(ctypes.byref(frequency)):
                raise ctypes.WinError(ctypes.get_last_error())
            self.frequency = frequency.value
        else:
            self.frequency = 1_000_000_000

    def now(self):
        if os.name != "nt":
            return time.perf_counter_ns()
        value = ctypes.c_longlong()
        if not self.kernel.QueryPerformanceCounter(ctypes.byref(value)):
            raise ctypes.WinError(ctypes.get_last_error())
        return value.value


def arrival_ticks(index: int, apm: int, frequency: int) -> int:
    return index * 60 * frequency // apm


def arrival_case_order(count,case_count,seed=None):
    """Predetermined balanced cycles; never depend on which requests complete."""
    if count<0 or case_count<1:raise ValueError('Invalid offered-case dimensions')
    rng=random.Random(seed);order=[]
    while len(order)<count:
        block=list(range(case_count))
        if seed is not None:rng.shuffle(block)
        order.extend(block)
    return order[:count]


def http_json(uri, value=None, timeout=300):
    data = None if value is None else json.dumps(value).encode("utf-8")
    with urlopen(Request(uri, data=data, headers={"Content-Type": "application/json"}), timeout=timeout) as response:
        return json.load(response)


def game_origin(path: Path, clock: QpcClock, timeout=150, require_focus_gate=False):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            value = json.loads(path.read_text(encoding="utf-8-sig"))
            if require_focus_gate and (value.get("schema_version", 0) < 3 or
                                       value.get("focus_visibility_checked") is not True or
                                       value.get("focus_gate_satisfied") is not True or
                                       value.get("focus_lead_in_seconds", 0) < 2):
                raise ValueError("Game has not satisfied the required native foreground gate")
            if value.get("complete"):
                raise ValueError("Game window already complete; refusing a late capture")
            if value["qpc_frequency"] != clock.frequency:
                raise ValueError("Game and client QPC frequencies differ")
            origin = int(value["start_qpc_ticks"])
            if not 0 <= (clock.now() - origin) / clock.frequency <= .25:
                raise ValueError("External client missed the game start by more than 250 ms")
            return origin
        except (FileNotFoundError, PermissionError, json.JSONDecodeError):
            # UE's bounded file write may temporarily deny shared reads on Windows.
            time.sleep(.05)
    raise TimeoutError("Game did not publish a measurement start")


def validate_warmup_record(path, body, server):
    if path is None:
        return 0, None
    raw = path.read_bytes()
    value = json.loads(raw.decode("utf-8-sig"))
    if value.get("schema_version") != 1 or value.get("request") != body or value.get("server") != server.rstrip("/"):
        raise ValueError("External warmup does not match this request/server")
    response = value.get("response", {})
    if not isinstance(response.get("content"), str) or not isinstance(response.get("timings"), dict):
        raise ValueError("External warmup lacks a completed response")
    completed = datetime.fromisoformat(value["completed_utc"].replace("Z", "+00:00"))
    if completed.tzinfo is None or completed > datetime.now(timezone.utc):
        raise ValueError("External warmup completion timestamp is invalid")
    return 1, hashlib.sha256(raw).hexdigest()


def request_plan(args, health):
    workload_path=getattr(args,'workload_file',None)
    if workload_path:
        workload,digest=load_workload(workload_path)
        cases=workload['cases']
    else:
        workload,digest=None,None
        cases=[{'id':'compatibility','prompt':args.prompt,'expected_action':None}]
    mode=getattr(args,'prompt_format',None) or ('model-chat' if workload else 'legacy-compat')
    diffusion=health.get('timing_source','').startswith('diffusion-')
    requests=[]
    for case in cases:
        prompt=case['prompt']
        rendered_native=False
        if mode=='model-chat' and not diffusion:
            template_body={
                'messages':[{'role':'system','content':SYSTEM},{'role':'user','content':prompt}],
                'add_generation_prompt':True}
            if getattr(args,'template_date',None):template_body['chat_template_kwargs']={'date_string':args.template_date}
            rendered=http_json(args.server.rstrip('/')+'/apply-template',template_body)
            prompt=rendered.get('prompt')
            if not isinstance(prompt,str) or not prompt.strip() or prompt==case['prompt']:
                raise ValueError('AR server did not apply its model chat template')
        elif mode=='model-chat' and diffusion and health.get('model',{}).get('supports_rendered_prompt'):
            rendered=http_json(args.server.rstrip('/')+'/tokenize',{'prompt':prompt})
            prompt=rendered['formatted_prompt'];rendered_native=True
        body={'prompt':prompt,'n_predict':args.tokens,'temperature':0,'seed':1,
              'cache_prompt':False,'stream':False}
        if rendered_native:body['prompt_format']='rendered-instruct-template'
        if not diffusion:
            body.update(return_tokens=True,top_k=0,top_p=1.0,min_p=0.0,repeat_penalty=1.0,
                        presence_penalty=0.0,frequency_penalty=0.0)
        if args.steps is not None:
            body['steps']=args.steps
        requests.append({'case_id':case['id'],'expected_action':case['expected_action'],'request':body})
    return {'cases':requests,'workload_sha256':digest,'workload_contract':workload['contract'] if workload else None,
            'prompt_format':mode,'template_date':getattr(args,'template_date',None),'first_user_prompt':cases[0]['prompt']}


def shifted_arrival_origin(origin,frequency,offset_seconds,*,has_game_window):
    if not math.isfinite(offset_seconds) or not 0<=offset_seconds<=30:
        raise ValueError('Arrival offset must be finite and in 0..30 seconds')
    if offset_seconds and not has_game_window:
        raise ValueError('An arrival offset requires a genuine game window')
    return origin+round(offset_seconds*frequency)


def measure(args):
    args.output_dir.mkdir(parents=True, exist_ok=False)
    status = {"success": None, "actions": 0, "skipped_arrivals": 0}
    atomic_json(args.output_dir / "status.json", status)
    clock = QpcClock()
    try:
        health = http_json(args.server.rstrip("/") + "/health", timeout=15)
        if health.get("status") != "ok":
            raise ValueError("Server not ready")
        plan=request_plan(args,health)
        fixed_deadline=getattr(args,'deadline_ms',None)
        if fixed_deadline is not None and (not math.isfinite(fixed_deadline) or fixed_deadline<=0):
            raise ValueError('Deadline must be positive and finite')
        deadline_ms=fixed_deadline if fixed_deadline is not None else 60000/args.apm
        body=plan['cases'][0]['request']
        warmup_output=getattr(args,'warmup_output',None)
        if warmup_output:
            if args.warmup!=1 or getattr(args,'warmup_record',None):
                raise ValueError('External warmup preparation requires exactly one owned warmup')
            if warmup_output.exists():
                raise ValueError('Preserve the previous warmup record')
            response=http_json(args.server.rstrip('/')+'/completion',body)
            atomic_json(warmup_output,{'schema_version':1,'server':args.server.rstrip('/'),
                'request':body,'response':response,'completed_utc':datetime.now(timezone.utc).isoformat()})
            atomic_json(args.output_dir/'config.json',{'kind':'warmup-preparation-not-measurement',
                'source':source_manifest(),'request_plan':plan})
            status.update(success=True,phase='warmup-prepared')
            return
        external_warmups, warmup_sha = validate_warmup_record(getattr(args, "warmup_record", None), body, args.server)
        warmup_responses=[]
        for _ in range(args.warmup):
            warmup_responses.append(http_json(args.server.rstrip("/") + "/completion", body))
        atomic_json(args.output_dir/'warmup-responses.json',{'request':body,'responses':warmup_responses})
        # Snapshot source and prepare the offered workload before starting the
        # arrival clock. Git/file hashing is setup work, not inference latency.
        # Game captures retain their authoritative native QPC origin.
        measurement_source=source_manifest()
        timing_source = health.get("timing_source", "server-reported")
        offered = math.ceil(args.seconds * args.apm / 60)
        case_seed=getattr(args,'case_order_seed',None)
        case_indices=arrival_case_order(offered,len(plan['cases']),case_seed)
        arrival_cases=[plan['cases'][index] for index in case_indices]
        native_origin = game_origin(args.window_file, clock, require_focus_gate=getattr(args, "require_focus_gate", False)) if args.window_file else clock.now()
        offset=getattr(args,'arrival_offset_seconds',0)
        origin=shifted_arrival_origin(native_origin,clock.frequency,offset,has_game_window=bool(args.window_file))
        anchor_qpc = clock.now()
        anchor_utc = datetime.now(timezone.utc)
        utc = anchor_utc - timedelta(seconds=(anchor_qpc - origin) / clock.frequency)
        end = origin + args.seconds * clock.frequency
        model = health.get("model")
        model_info = model if isinstance(model, dict) else {}
        config = {"baseline": "external-process", "timing_source": timing_source,
                  "model": model_info.get("model_id", model),
                  "model_revision": model_info.get("model_revision"),
                  "quantization": model_info.get("quantization"),
                  "backend_variant": model_info.get("backend_variant"),
                  "diffusion_steps": body.get("steps", health.get("default_steps")),
                  "skip_layers": health.get("default_skip_layers"),
                  "latency_origin": "scheduled-arrival", "requested_apm": args.apm,
                  "deadline_ms":deadline_ms,"deadline_mode":"fixed-application" if fixed_deadline is not None else "legacy-arrival-period",
                  "seconds": args.seconds, "tokens": args.tokens, "prompt": plan['first_user_prompt'],
                  "prompt_format":plan['prompt_format'],"workload_sha256":plan['workload_sha256'],
                  "template_date":plan['template_date'],
                  "workload_contract":plan['workload_contract'],"request_plan":plan['cases'],
                  "response_evaluator_version":('4.0-controlled' if plan['workload_contract']==CONTROLLED_CONTRACT else EVALUATOR_VERSION if plan['workload_contract']==CONTRACT else
                                                '1' if plan['workload_contract'] else None),
                  "parallel_requests": 1, "cache_prompt": False, "server_health": health,
                  "case_order_seed":case_seed,"offered_case_ids":[case['case_id'] for case in arrival_cases],
                  "source": measurement_source, "start_utc": utc.isoformat(),
                  "warmup_actions": args.warmup + external_warmups,
                  "client_warmup_actions": args.warmup, "external_warmup_actions": external_warmups,
                  "external_warmup_record_sha256": warmup_sha, "request": body,
                  "require_native_focus_gate": getattr(args, "require_focus_gate", False),
                  "measurement_source": str(args.window_file) if args.window_file else None,
                  "arrival_offset_seconds":offset,
                  "native_window_start_qpc_ticks":str(native_origin) if args.window_file else None,
                  "window_rule": "fixed arrival window; finish in-flight request while game remains alive"}
        atomic_json(args.output_dir / "config.json", config)
        window = {"start_qpc_ticks": str(origin), "qpc_frequency": clock.frequency,
                  "start_utc": utc.isoformat(), "complete": False}
        atomic_json(args.output_dir / "measurement.json", window)
        index, missed, completed, deadline_misses = 0, 0, 0, 0
        valid_count,valid_on_time,complete_count,complete_on_time,eos_count=0,0,0,0,0
        case_counts={case['case_id']:0 for case in plan['cases']}
        last_complete = origin
        with (args.output_dir / "llm.csv").open("x", encoding="utf-8", newline="") as csv_file, \
             (args.output_dir / "responses.jsonl").open("x", encoding="utf-8") as responses, \
             (args.output_dir / "arrivals.jsonl").open("x", encoding="utf-8") as arrivals:
            fields = ["action", "start_utc", "start_elapsed_ms", "latency_ms", "deadline_ms", "deadline_missed",
                      "service_ms", "arrival_lateness_ms", "prompt_tokens", "prompt_ms", "generated_tokens",
                      "decode_ms", "decode_tokens_per_second", "diffusion_steps", "executed_forwards", "admission_wait_ms",
                      "scheduled_qpc_ticks", "dispatch_qpc_ticks", "completion_qpc_ticks",
                      "case_id","response_terminated_eos","response_format_valid","response_policy_correct","response_valid","response_complete","validation_ms"]
            writer = csv.DictWriter(csv_file, fieldnames=fields)
            writer.writeheader()
            while index < offered:
                case=arrival_cases[index]
                scheduled = origin + arrival_ticks(index, args.apm, clock.frequency)
                remaining = (scheduled - clock.now()) / clock.frequency
                if remaining > 0:
                    time.sleep(remaining)
                dispatch = clock.now()
                if dispatch >= end:
                    while index < offered:
                        arrivals.write(json.dumps({"arrival": index, "case_id":arrival_cases[index]['case_id'],"outcome": "skipped-end-window"}) + "\n")
                        index += 1
                        missed += 1
                    break
                response = http_json(args.server.rstrip("/") + "/completion", case['request'])
                received=clock.now()
                check=evaluate_response(response,case['expected_action'],plan['workload_contract'])
                last_complete = clock.now()
                latency = 1000 * (last_complete - scheduled) / clock.frequency
                deadline = deadline_ms
                deadline_misses += latency > deadline
                completed += 1
                case_counts[case['case_id']]+=1
                valid_count+=check['valid'] is True
                valid_on_time+=check['valid'] is True and latency<=deadline
                eos_count+=check['terminated_by_eos']
                complete_count+=check.get('complete',False)
                complete_on_time+=check.get('complete',False) and latency<=deadline
                diffusion = response.get("diffusion", {})
                timings = response["timings"]
                if response.get("timing_source", timing_source) != timing_source:
                    raise ValueError("Server timing semantics changed within a trial")
                row = {"action": completed, "start_utc": (utc + timedelta(seconds=(scheduled-origin)/clock.frequency)).isoformat(),
                       "start_elapsed_ms": 1000 * (scheduled-origin) / clock.frequency,
                       "latency_ms": latency, "deadline_ms": deadline, "deadline_missed": latency > deadline,
                       "service_ms": 1000 * (last_complete-dispatch) / clock.frequency,
                       "arrival_lateness_ms": 1000 * (dispatch-scheduled) / clock.frequency,
                       "prompt_tokens": timings["prompt_n"], "prompt_ms": timings["prompt_ms"],
                       "generated_tokens": timings["predicted_n"], "decode_ms": timings["predicted_ms"],
                       "decode_tokens_per_second": timings["predicted_per_second"],
                       "diffusion_steps": diffusion.get("steps_requested"),
                       "executed_forwards": diffusion.get("executed_forwards"),
                       "admission_wait_ms": diffusion.get("admission_wait_ms"),
                       "scheduled_qpc_ticks": str(scheduled), "dispatch_qpc_ticks": str(dispatch),
                       "completion_qpc_ticks": str(last_complete),"case_id":case['case_id'],
                       "response_terminated_eos":check['terminated_by_eos'],
                       "response_format_valid":check.get('format_valid'),
                       "response_policy_correct":check.get('policy_correct'),"response_valid":check['valid'],
                       "response_complete":check.get('complete'),
                       "validation_ms":1000*(last_complete-received)/clock.frequency}
                writer.writerow(row)
                csv_file.flush()
                responses.write(json.dumps({"arrival": index,"case_id":case['case_id'],"evaluation":check, "response": response}) + "\n")
                responses.flush()
                arrivals.write(json.dumps({"arrival": index,"case_id":case['case_id'],"response_valid":check['valid'], "outcome": "completed", "deadline_missed": latency > deadline}) + "\n")
                index += 1
                while index < offered and origin + arrival_ticks(index, args.apm, clock.frequency) < clock.now():
                    arrivals.write(json.dumps({"arrival": index,"case_id":arrival_cases[index]['case_id'], "outcome": "skipped-busy"}) + "\n")
                    index += 1
                    missed += 1
                arrivals.flush()
                status.update(actions=completed, skipped_arrivals=missed)
                atomic_json(args.output_dir / "status.json", status)
            if completed + missed != offered:
                raise AssertionError("Offered-arrival accounting failed")
        remaining = (end - clock.now()) / clock.frequency
        if remaining > 0:
            time.sleep(remaining)
        measured_end = max(end, last_complete)
        window.update(complete=True, end_qpc_ticks=str(measured_end))
        atomic_json(args.output_dir / "measurement.json", window)
        elapsed = (measured_end - origin) / clock.frequency
        summary = {"success": True, "actions": completed, "elapsed_seconds": elapsed,
                   "achieved_apm": 60 * completed / elapsed, "offered_arrivals": offered,
                   "skipped_arrivals": missed, "deadline_misses": deadline_misses,
                   "on_time_offered_fraction": (completed - deadline_misses) / offered,
                   "quality_evaluation":plan['workload_contract'] or "not established by HTTP completion or action parsing",
                   "eos_terminated_responses":eos_count,
                   "complete_responses":complete_count if plan['workload_contract'] else None,
                   "incomplete_responses":completed-complete_count if plan['workload_contract'] else None,
                   "complete_response_apm":60*complete_count/elapsed if plan['workload_contract'] else None,
                   "complete_on_time_apm":60*complete_on_time/elapsed if plan['workload_contract'] else None,
                   "valid_responses":valid_count if plan['workload_contract'] else None,
                   "invalid_responses":completed-valid_count if plan['workload_contract'] else None,
                   "valid_response_apm":60*valid_count/elapsed if plan['workload_contract'] else None,
                   "valid_on_time_apm":60*valid_on_time/elapsed if plan['workload_contract'] else None,
                   "valid_on_time_offered_fraction":valid_on_time/offered if plan['workload_contract'] else None,
                   "completed_case_counts":case_counts,
                   "all_workload_cases_observed":all(case_counts.values()),
                   "complete_response_comparison_eligible":bool(plan['workload_contract'] and completed and complete_count==completed and all(case_counts.values())),
                   "all_responses_policy_correct":bool(plan['workload_contract'] and completed and valid_count==completed),
                   "explanation_semantics_scored":plan['workload_contract']==CONTROLLED_CONTRACT,
                   "arrival_window_seconds": args.seconds, "drain_seconds": max(0, elapsed-args.seconds)}
        atomic_json(args.output_dir / "summary.json", summary)
        status.update(summary)
        print(json.dumps(summary), flush=True)
    except BaseException as exc:
        status.update(success=False, error=f"{type(exc).__name__}: {exc}")
        atomic_json(args.output_dir / "summary.json", status)
        raise
    finally:
        atomic_json(args.output_dir / "status.json", status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://127.0.0.1:8080")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("--apm", type=int, default=100)
    parser.add_argument("--deadline-ms",type=float,help="Fixed application deadline independent of offered APM; omission preserves historical arrival-period deadlines")
    parser.add_argument("--template-date",help="Freeze optional model-template date_string for reproducible rendered prompts")
    parser.add_argument("--case-order-seed",type=int,help="Shuffle each balanced case cycle using a fixed arrival-independent seed")
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--prompt", default=VALIDATION_PROMPT)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--window-file", type=Path)
    parser.add_argument('--arrival-offset-seconds',type=float,default=0,help='Delay arrivals after the genuine game origin to retain a model-resident idle lead-in')
    parser.add_argument("--require-focus-gate", action="store_true")
    parser.add_argument("--warmup-record", type=Path)
    parser.add_argument("--workload-file",type=Path)
    parser.add_argument("--prompt-format",choices=['legacy-compat','model-chat'])
    parser.add_argument("--warmup-output",type=Path,help='Prepare one external warmup record, without a measurement')
    args = parser.parse_args()
    if not 1 <= args.seconds <= 86400 or not 1 <= args.apm <= 6000 or not 1 <= args.tokens <= 2048 or args.warmup < 0:
        parser.error("Invalid duration, demand, token budget, or warmup")
    measure(args)


if __name__ == "__main__":
    main()
