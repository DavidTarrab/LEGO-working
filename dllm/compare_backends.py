"""Counterbalanced same-residency backend pilot, gated on identical canvas IDs.

This measures standalone requests, not game performance or quality. The two
runtime wrappers share weights and must only be called sequentially here.
"""
import argparse
import json
from pathlib import Path
import time

from moe_routing import BACKENDS
from profile_dllm import atomic_json, source_manifest
from runtime import LladaRuntime, VALIDATION_PROMPT, load_runtime, transfer_schedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--steps', type=int, nargs='+', default=[4, 8, 16])
    parser.add_argument('--tokens', type=int, default=16)
    parser.add_argument('--repetitions', type=int, default=4)
    args = parser.parse_args()
    for steps in args.steps:
        transfer_schedule(args.tokens, steps)
    if args.repetitions < 2 or args.repetitions % 2:
        parser.error('Use an even repetition count >= 2 for balanced order')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    status = {'success': None, 'phase': 'load', 'completed_samples': 0}
    atomic_json(args.output_dir/'status.json', status)
    try:
        original = load_runtime(cache_dir=args.cache_dir, local_files_only=True)
        runtimes = {v: LladaRuntime(original.model, original.tokenizer, original.device,
                                   {**original.metadata, 'backend_variant': v}) for v in BACKENDS}
        atomic_json(args.output_dir/'config.json', {
            'kind': 'standalone-counterbalanced-backend-pilot', 'source': source_manifest(),
            'model': original.metadata, 'variants': list(BACKENDS), 'steps': args.steps,
            'tokens': args.tokens, 'repetitions': args.repetitions, 'prompt': VALIDATION_PROMPT,
            'warmup_per_condition': 1, 'same_weight_residency': True,
            'limits': ['Single fixed prompt', 'No semantic quality score or game capture',
                       'Exact canvas checks do not establish equivalence on all prompts']})
        expected = {}
        for steps in args.steps:
            for variant, runtime in runtimes.items():
                result = runtime.generate(VALIDATION_PROMPT, tokens=args.tokens, steps=steps)
                if steps in expected and result.canvas_ids != expected[steps]:
                    raise AssertionError('Warmup backend outputs differ')
                expected[steps] = result.canvas_ids
        import torch
        with (args.output_dir/'samples.jsonl').open('x', encoding='utf-8') as output:
            for repeat in range(args.repetitions):
                steps_order = args.steps if repeat % 2 == 0 else list(reversed(args.steps))
                for steps in steps_order:
                    variants = BACKENDS if repeat % 2 == 0 else tuple(reversed(BACKENDS))
                    for variant in variants:
                        if (args.output_dir/'STOP').exists():
                            raise RuntimeError('STOP marker between requests')
                        torch.cuda.reset_peak_memory_stats(original.device)
                        start = time.perf_counter_ns()
                        result = runtimes[variant].generate(VALIDATION_PROMPT, tokens=args.tokens, steps=steps)
                        wall_ms = (time.perf_counter_ns()-start)/1e6
                        if result.canvas_ids != expected[steps]:
                            raise AssertionError('Measured backend output differs from eager warmup')
                        row = {'repetition': repeat+1, 'steps': steps, 'variant': variant,
                               'request_wall_ms': wall_ms, 'canvas_ids_match': True,
                               'peak_allocated_bytes': torch.cuda.max_memory_allocated(original.device),
                               'peak_reserved_bytes': torch.cuda.max_memory_reserved(original.device),
                               **result.to_dict()}
                        output.write(json.dumps(row, allow_nan=False)+'\n')
                        output.flush()
                        status.update(phase='measuring', completed_samples=status['completed_samples']+1)
                        atomic_json(args.output_dir/'status.json', status)
        status.update(success=True, phase='complete')
    except BaseException as exc:
        status.update(success=False, error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        atomic_json(args.output_dir/'status.json', status)


if __name__ == '__main__':
    main()
