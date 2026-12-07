"""Verified original dense Dream/Qwen weights -> exact BF16 -> matched stock Q4_K_M.

Use a new output directory per model. BF16 intermediates may be released only
after exact conversion verification and successful quantization/hash recording.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from native_backend import UPSTREAM, sha
from profile_dllm import atomic_json, source_manifest
from model_profiles import PROFILES, QWEN_ID, QWEN_REVISION


def verify_dense(source, upstream, gguf_path):
    import numpy as np
    import torch
    from safetensors import safe_open
    sys.path.insert(0, str(upstream/'gguf-py'))
    from gguf import GGUFReader, GGMLQuantizationType
    mapping=json.loads((source/'model.safetensors.index.json').read_text())['weight_map']
    plain={'token_embd.weight':'model.embed_tokens.weight','output.weight':'lm_head.weight','output_norm.weight':'model.norm.weight'}
    layer_names={'attn_norm':'input_layernorm','ffn_norm':'post_attention_layernorm',
                 'attn_q':'self_attn.q_proj','attn_k':'self_attn.k_proj','attn_v':'self_attn.v_proj',
                 'attn_output':'self_attn.o_proj','ffn_gate':'mlp.gate_proj','ffn_up':'mlp.up_proj','ffn_down':'mlp.down_proj'}
    reader=GGUFReader(str(gguf_path));consumed=set();parameters=0
    for tensor in reader.tensors:
        if tensor.name in plain:name=plain[tensor.name]
        else:
            prefix,layer,kind,suffix=tensor.name.split('.')
            if prefix!='blk' or suffix not in ('weight','bias'):raise ValueError('Unexpected tensor '+tensor.name)
            name=f'model.layers.{layer}.{layer_names[kind]}.{suffix}'
        with safe_open(str(source/mapping[name]),framework='pt',device='cpu') as shard:
            expected=shard.get_tensor(name)
        shape=tuple(tensor.shape[::-1])
        if tuple(expected.shape)!=shape:raise AssertionError('Converted shape differs: '+name)
        if tensor.tensor_type==GGMLQuantizationType.BF16:
            if expected.dtype!=torch.bfloat16:raise ValueError('Original matrix not BF16: '+name)
            equal=np.array_equal(tensor.data.view(np.uint16).reshape(shape),expected.contiguous().view(torch.uint16).numpy())
        elif tensor.tensor_type==GGMLQuantizationType.F32:
            equal=np.array_equal(tensor.data.reshape(shape),expected.float().numpy())
        else:raise ValueError('Verification requires unquantized BF16/F32 GGUF')
        if not equal:raise AssertionError('Converted values differ: '+name)
        consumed.add(name);parameters+=expected.numel()
    if consumed!=set(mapping):raise AssertionError('Some original tensors were not verified')
    if reader.fields['tokenizer.chat_template'].contents()!=json.loads((source/'tokenizer_config.json').read_text())['chat_template']:
        raise AssertionError('Chat template differs from original')
    return {'success':True,'learned_parameters':parameters,'source_tensors':len(consumed),
            'gguf_tensors':len(reader.tensors),'all_original_tensor_values_exact':True,
            'qk_layout':'Direct original layout; pinned Dream/Qwen converters do not apply Llama permutation',
            'chat_template_exact':True}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile',choices=('dream','qwen'),required=True)
    for key in ('source-root','upstream','quantizer','output-dir'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--release-bf16',action='store_true')
    args=p.parse_args();args.output_dir.mkdir(parents=True,exist_ok=False)
    state={'success':None,'phase':'verify-source'};atomic_json(args.output_dir/'status.json',state)
    try:
        manifest=json.loads((args.source_root/(args.profile+'-verified.json')).read_text())
        identity=(PROFILES['dream']['model_id'],PROFILES['dream']['revision']) if args.profile=='dream' else (QWEN_ID,QWEN_REVISION)
        if not manifest['success'] or (manifest['model_id'],manifest['revision'])!=identity:raise ValueError('Wrong pinned source manifest')
        source=args.source_root/args.profile
        for name,row in manifest['files'].items():
            if sha(source/name)!=row['sha256']:raise ValueError('Verified input changed: '+name)
        trust='safe.directory='+args.upstream.resolve().as_posix()
        if subprocess.check_output(['git','-c',trust,'-C',str(args.upstream),'rev-parse','HEAD'],text=True).strip()!=UPSTREAM or subprocess.check_output(['git','-c',trust,'-C',str(args.upstream),'status','--porcelain'],text=True).strip():
            raise ValueError('Require pristine pinned converter')
        atomic_json(args.output_dir/'config.json',{'source':source_manifest(),'profile':args.profile,'model_id':identity[0],
            'revision':identity[1],'download_manifest_sha256':sha(args.source_root/(args.profile+'-verified.json')),
            'original_files':manifest['files'],'upstream_commit':UPSTREAM,'quantizer_sha256':sha(args.quantizer),
            'format':'Q4_K_M','imatrix':False,'converter_sha256':{name:sha(args.upstream/name) for name in ('convert_hf_to_gguf.py','conversion/base.py','conversion/dream.py','conversion/qwen.py')}})
        bf16=args.output_dir/(args.profile+'-BF16.gguf')
        output=args.output_dir/(args.profile+'-Q4_K_M.gguf')
        state['phase']='convert-bf16';atomic_json(args.output_dir/'status.json',state)
        bootstrap="import sys,runpy;root=sys.argv.pop(1);sys.path[:0]=[root,root+'/gguf-py'];runpy.run_path(root+'/convert_hf_to_gguf.py',run_name='__main__')"
        with (args.output_dir/'conversion.log').open('x') as log:
            subprocess.run([sys.executable,'-c',bootstrap,str(args.upstream),str(source),'--outfile',str(bf16),'--outtype','bf16'],stdout=log,stderr=subprocess.STDOUT,check=True)
        state['phase']='exact-value-verification';atomic_json(args.output_dir/'status.json',state)
        verified=verify_dense(source,args.upstream,bf16);atomic_json(args.output_dir/'verification.json',verified)
        state.update(bf16_sha256=sha(bf16),bf16_bytes=bf16.stat().st_size,phase='quantize-q4');atomic_json(args.output_dir/'status.json',state)
        with (args.output_dir/'quantization.log').open('x') as log:
            subprocess.run([str(args.quantizer),str(bf16),str(output),'Q4_K_M','8'],stdout=log,stderr=subprocess.STDOUT,check=True)
        state.update(q4_sha256=sha(output),q4_bytes=output.stat().st_size,verification=verified,
                     success=True,phase='complete',imatrix=False,bf16_released=False)
        atomic_json(args.output_dir/'status.json',state)
        if args.release_bf16:
            if not bf16.resolve().is_relative_to(args.output_dir.resolve()):raise ValueError('Intermediate outside output')
            bf16.unlink();state['bf16_released']=True
    except BaseException as exc:state.update(success=False,error=f'{type(exc).__name__}: {exc}');raise
    finally:atomic_json(args.output_dir/'status.json',state)


if __name__=='__main__':main()
