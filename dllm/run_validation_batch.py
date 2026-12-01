"""Unattended correctness gate followed by repeated profiling; preserves failures."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from profile_dllm import atomic_json
from moe_routing import BACKENDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--reference-readme", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--backend-variant", choices=BACKENDS, default="publisher-eager")
    parser.add_argument('--tokens',type=int,default=16)
    parser.add_argument('--steps',type=int,nargs='+',default=[4,8,16])
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parent
    status = {"success": None, "completed": []}
    try:
        if not args.steps or len(set(args.steps))!=len(args.steps) or any(not 1<=s<=args.tokens<=2048 for s in args.steps):
            raise ValueError('Require unique valid step budgets within canvas length')
        tasks=[(f'correctness-{steps}',['validate_cuda.py','--cache-dir',args.cache_dir,
                '--reference-readme',args.reference_readme,'--tokens',str(args.tokens),'--steps',str(steps),
                *(['--skip-pause-tests'] if index else [])]) for index,steps in enumerate(args.steps)]
        tasks.append(('profile',['profile_dllm.py','--cache-dir',args.cache_dir,'--local-files-only',
                '--tokens',str(args.tokens),'--steps',*[str(s) for s in args.steps],'--repetitions','3']))
        for name, options in tasks:
            status["phase"] = name
            atomic_json(args.output_dir / "status.json", status)
            command = [sys.executable, "-u", str(source / options[0]), *options[1:],
                       "--backend-variant", args.backend_variant,
                       "--output-dir", str(args.output_dir / name)]
            with (args.output_dir / f"{name}.log").open("x", encoding="utf-8") as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"{name} exited with {result.returncode}; subsequent tasks refused")
            outcome = json.loads((args.output_dir / name / "status.json").read_text())
            if outcome.get("success") is not True:
                raise RuntimeError(f"{name} did not declare successful completion")
            status["completed"].append(name)
        status.update(success=True, phase="complete")
    except BaseException as exc:
        status.update(success=False, error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        atomic_json(args.output_dir / "status.json", status)


if __name__ == "__main__":
    main()
