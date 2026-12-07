"""Use the pinned stock llama.cpp quantizer on the verified BF16 conversion."""
import argparse
import json
from pathlib import Path
import subprocess
from convert_llada_gguf import sha,UPSTREAM
from profile_dllm import atomic_json,source_manifest

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--conversion-dir',type=Path,required=True)
    parser.add_argument('--quantizer',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--formats',nargs='+',choices=['Q4_K_M','Q8_0'],default=['Q4_K_M','Q8_0'])
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=False)
    status={'success':None,'completed':[]}
    try:
        conversion=json.loads((args.conversion_dir/'status.json').read_text())
        verification=json.loads((args.conversion_dir/'verification-01/status.json').read_text())
        if conversion.get('success') is not True or verification.get('success') is not True:
            raise ValueError('Unquantized conversion must pass exact weight verification')
        model=args.conversion_dir/'llada-moe-bf16.gguf'
        if sha(model)!=conversion['output_sha256']:raise ValueError('Verified conversion bytes changed')
        build=json.loads((args.quantizer.parent/'build-info.json').read_text(encoding='utf-8-sig'))
        if build['upstream_commit']!=UPSTREAM:raise ValueError('Wrong quantizer build')
        atomic_json(args.output_dir/'config.json',{'source':source_manifest(),'input_sha256':conversion['output_sha256'],
            'quantizer_sha256':sha(args.quantizer),'upstream_commit':UPSTREAM,'formats':args.formats})
        for kind in args.formats:
            status['phase']=kind;atomic_json(args.output_dir/'status.json',status)
            output=args.output_dir/f'llada-moe-{kind}.gguf'
            command=[str(args.quantizer),str(model),str(output),kind,'8']
            with (args.output_dir/(kind+'.log')).open('x') as log:
                subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
            status['completed'].append({'format':kind,'file':output.name,'bytes':output.stat().st_size,'sha256':sha(output),'command':command})
            atomic_json(args.output_dir/'status.json',status)
        status.update(success=True,phase='complete')
    except BaseException as exc:
        status.update(success=False,error=f'{type(exc).__name__}: {exc}');raise
    finally:atomic_json(args.output_dir/'status.json',status)

if __name__=='__main__':main()
