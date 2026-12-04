"""Mechanism diagnostic with CPU operators, optional CUDA trace and module spans.

Instrumentation changes execution time. CUDA-event spans include gaps while the
host submits work and are not summed kernel execution time or a throughput result.
"""
import argparse
import contextlib
from pathlib import Path
import time

from profile_dllm import atomic_json, source_manifest
from runtime import VALIDATION_PROMPT, load_runtime
from moe_routing import BACKENDS


@contextlib.contextmanager
def module_spans(runtime, records):
    import torch
    from torch.profiler import record_function
    handles, pending = [], {}
    def before(name):
        def hook(module, inputs):
            scope = record_function(name)
            scope.__enter__()
            start = torch.cuda.Event(enable_timing=True)
            start.record()
            pending[name] = (time.perf_counter_ns(), start, scope)
        return hook
    def after(name):
        def hook(module, inputs, output):
            host, start, scope = pending.pop(name)
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            records.append((name, (time.perf_counter_ns()-host)/1e6, start, end))
            scope.__exit__(None, None, None)
        return hook
    try:
        for index, layer in enumerate(runtime.model.model.layers):
            for suffix, module in (("layer", layer), ("attention", layer.self_attn), ("moe", layer.mlp)):
                name = f"LEGO/layer-{index:02d}/{suffix}"
                handles += [module.register_forward_pre_hook(before(name)),
                            module.register_forward_hook(after(name), always_call=True)]
        yield
    finally:
        for handle in handles:
            handle.remove()
        for _, _, scope in pending.values():
            scope.__exit__(None, None, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--backend-variant", choices=BACKENDS, default="publisher-eager")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    status = {"success": None, "phase": "loading"}
    atomic_json(args.output_dir/"status.json", status)
    try:
        runtime = load_runtime(cache_dir=args.cache_dir, local_files_only=True, backend_variant=args.backend_variant)
        import torch
        from torch.profiler import profile, ProfilerActivity, supported_activities
        config = dict(prompt=VALIDATION_PROMPT, tokens=args.tokens, steps=args.steps)
        runtime.generate(**config)
        reference = runtime.generate(**config)
        atomic_json(args.output_dir/"config.json", {"kind": "instrumented-mechanism-diagnostic-not-benchmark",
            "source": source_manifest(), "model": runtime.metadata, "request": config,
            "unprofiled_reference": reference.to_dict(),
            "kineto_cuda_supported": ProfilerActivity.CUDA in supported_activities()})
        spans = []
        activities = [ProfilerActivity.CPU]
        if ProfilerActivity.CUDA in supported_activities():
            activities.append(ProfilerActivity.CUDA)
        status.update(phase="profiling")
        atomic_json(args.output_dir/"status.json",status)
        with profile(activities=activities,record_shapes=False,profile_memory=False,with_stack=False) as trace:
            with module_spans(runtime,spans):
                actual = runtime.generate(**config)
        runtime.synchronize()
        if actual.canvas_ids != reference.canvas_ids:
            raise AssertionError("Instrumentation changed output IDs")
        operators = [{"name":e.key,"calls":e.count,"self_cpu_ms":e.self_cpu_time_total/1000,
                      "total_cpu_ms":e.cpu_time_total/1000,
                      "device_ms":getattr(e,"device_time_total",0)/1000}
                     for e in trace.key_averages()]
        operators.sort(key=lambda e:e["self_cpu_ms"],reverse=True)
        trace.export_chrome_trace(str(args.output_dir/"torch-trace.json"))
        atomic_json(args.output_dir/"operators.json",operators)
        atomic_json(args.output_dir/"module-spans.json",[
            {"module":name,"host_span_ms":host,"cuda_stream_span_ms":start.elapsed_time(end)}
            for name,host,start,end in spans])
        atomic_json(args.output_dir/"summary.json",{"success":True,"output_ids_match":True,
            "unprofiled_request":reference.to_dict(),"profiled_request":actual.to_dict(),
            "top_operators":operators[:30],"module_span_count":len(spans),
            "limits":["Profiler changes runtime","Nested CPU/operator/module times are not additive",
                      "CUDA-event spans include host submission stalls; not kernel-only durations"]})
        status.update(success=True,phase="complete")
    except BaseException as exc:
        status.update(success=False,error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        atomic_json(args.output_dir/"status.json",status)


if __name__=="__main__":
    main()
