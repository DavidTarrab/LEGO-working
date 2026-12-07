"""Offline conversion of the pinned, digest-verified checkpoint using upstream GGUF tools."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from profile_dllm import atomic_json,source_manifest
from runtime import MODEL_ID,MODEL_REVISION

UPSTREAM='0a1ef309cdbb9f2024f58a38fb4c42352c5db569'
DIGESTS={
 'model-00001-of-00003.safetensors':'84a7f34af2f3f14d767b0106b8fa7f0d7f9b95a0eeac74f2ab3f21bd69a03908',
 'model-00002-of-00003.safetensors':'2ddb9174a03003263250c789942372382e2ce97f115377e28cb749c082f0b2d7',
 'model-00003-of-00003.safetensors':'b1998424a021938681487ece097838f7131324eb4f776b8b0ce0c515526b31f4'}

def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--upstream',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=False)
    status={'success':None,'phase':'verify-inputs'}
    atomic_json(args.output_dir/'status.json',status)
    try:
        trust='safe.directory='+args.upstream.resolve().as_posix()
        actual=subprocess.check_output(['git','-c',trust,'-C',str(args.upstream),'rev-parse','HEAD'],text=True).strip()
        dirty=subprocess.check_output(['git','-c',trust,'-C',str(args.upstream),'status','--porcelain'],text=True).strip()
        if actual!=UPSTREAM or dirty:
            raise ValueError('Expected pristine pinned llama.cpp source')
        checked={name:sha(args.source/name) for name in DIGESTS}
        if checked!=DIGESTS:
            raise ValueError('Weight bytes differ from the pinned publisher checkpoint')
        config=json.loads((args.source/'config.json').read_text())
        if config['architectures']!=['LLaDAMoEModel'] or config['num_experts']!=64:
            raise ValueError('Unexpected model configuration')
        atomic_json(args.output_dir/'config.json',{'source':source_manifest(),'model_id':MODEL_ID,
            'model_revision':MODEL_REVISION,'upstream_commit':UPSTREAM,'weight_sha256':checked,
            'input_config_sha256':sha(args.source/'config.json'),'tokenizer_sha256':sha(args.source/'tokenizer.json'),
            'conversion_script_sha256':sha(args.upstream/'convert_hf_to_gguf.py'),
            'conversion_model_sha256':sha(args.upstream/'conversion/llada.py')})
        status['phase']='convert-bf16'
        atomic_json(args.output_dir/'status.json',status)
        output=args.output_dir/'llada-moe-bf16.gguf'
        bootstrap="import sys,runpy;root=sys.argv.pop(1);sys.path[:0]=[root,root+'/gguf-py'];runpy.run_path(root+'/convert_hf_to_gguf.py',run_name='__main__')"
        with (args.output_dir/'conversion.log').open('x') as log:
            subprocess.run([sys.executable,'-c',bootstrap,str(args.upstream),str(args.source),
                '--outfile',str(output),'--outtype','bf16'],stdout=log,stderr=subprocess.STDOUT,check=True)
        status.update(success=True,phase='complete',output_sha256=sha(output),output_bytes=output.stat().st_size)
    except BaseException as exc:
        status.update(success=False,error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        atomic_json(args.output_dir/'status.json',status)

if __name__=='__main__':
    main()
