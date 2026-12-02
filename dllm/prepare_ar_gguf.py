"""Verified original Llama weights -> exact BF16 GGUF -> stock uncalibrated Q4_K_M."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from native_backend import UPSTREAM,sha
from profile_dllm import atomic_json,source_manifest

def verify(source,upstream,gguf_path):
    import numpy as np
    import torch
    from safetensors import safe_open
    sys.path.insert(0,str(upstream/'gguf-py'))
    from gguf import GGUFReader,GGMLQuantizationType
    from transformers import AutoConfig
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    config=json.loads((source/'config.json').read_text())
    index=json.loads((source/'model.safetensors.index.json').read_text())
    mapping=index['weight_map'];consumed=set();derived=[]
    reader=GGUFReader(str(gguf_path))
    plain={'token_embd.weight':'model.embed_tokens.weight','output.weight':'lm_head.weight','output_norm.weight':'model.norm.weight'}
    names={'attn_norm':'input_layernorm','ffn_norm':'post_attention_layernorm','attn_q':'self_attn.q_proj',
        'attn_k':'self_attn.k_proj','attn_v':'self_attn.v_proj','attn_output':'self_attn.o_proj',
        'ffn_gate':'mlp.gate_proj','ffn_down':'mlp.down_proj','ffn_up':'mlp.up_proj'}
    for tensor in reader.tensors:
        if tensor.name=='rope_freqs.weight':
            hf=AutoConfig.from_pretrained(str(source),local_files_only=True)
            adjusted,_=ROPE_INIT_FUNCTIONS['llama3'](hf,device=torch.device('cpu'))
            dim=config['hidden_size']//config['num_attention_heads']
            original=1/(config['rope_theta']**(torch.arange(0,dim,2,dtype=torch.float32)/dim))
            np.testing.assert_allclose(tensor.data.reshape(-1), (original/adjusted).numpy(),rtol=1e-6,atol=1e-6)
            derived.append({'tensor':tensor.name,'elements':int(tensor.data.size),'matches_independent_hf_rope_factors':True})
            continue
        if tensor.name in plain:name=plain[tensor.name]
        else:
            prefix,layer,kind,suffix=tensor.name.split('.')
            if prefix!='blk' or suffix!='weight':raise ValueError('Unexpected AR tensor')
            name=f'model.layers.{layer}.{names[kind]}.weight'
        with safe_open(str(source/mapping[name]),framework='pt',device='cpu') as file:expected=file.get_tensor(name)
        if name.endswith(('q_proj.weight','k_proj.weight')):
            heads=config['num_attention_heads'] if name.endswith('q_proj.weight') else config['num_key_value_heads']
            # HF split-half RoPE rows -> GGML interleaved rows per head.
            expected=expected.reshape(heads,2,expected.shape[0]//heads//2,*expected.shape[1:]).transpose(1,2).reshape(expected.shape)
        shape=tuple(tensor.shape[::-1])
        if tuple(expected.shape)!=shape:raise AssertionError('AR converted shape mismatch: '+name)
        if tensor.tensor_type==GGMLQuantizationType.BF16:
            equal=np.array_equal(tensor.data.view(np.uint16).reshape(shape),expected.contiguous().view(torch.uint16).numpy())
        elif tensor.tensor_type==GGMLQuantizationType.F32:
            equal=np.array_equal(tensor.data.reshape(shape),expected.float().numpy())
        else:raise ValueError('Expected unquantized AR conversion')
        if not equal:raise AssertionError('AR converted values mismatch: '+name)
        consumed.add(name)
    if consumed!=set(mapping):raise AssertionError('Unverified original AR tensors')
    template=reader.fields['tokenizer.chat_template'].contents()
    if template!=json.loads((source/'tokenizer_config.json').read_text())['chat_template']:
        raise AssertionError('AR converted template mismatch')
    return {'success':True,'source_tensors':len(consumed),'gguf_tensors':len(reader.tensors),
        'learned_parameters':index['metadata']['total_size']//2,'derived_tensors':derived,
        'all_original_values_exact_after_declared_rope_layout_permutation':True,'chat_template_exact':True}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--download-dir',type=Path,required=True);p.add_argument('--upstream',type=Path,required=True)
    p.add_argument('--quantizer',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args();args.output_dir.mkdir(parents=True,exist_ok=False)
    status={'success':None,'phase':'verify-originals'};atomic_json(args.output_dir/'status.json',status)
    try:
        if source_manifest()['dirty']:raise ValueError('Commit conversion source before execution')
        download=json.loads((args.download_dir/'status.json').read_text())
        if download['success'] is not True:raise ValueError('Original download did not complete')
        plan=json.loads((args.download_dir/'download-plan.json').read_text())
        source=args.download_dir/'source'
        for row in plan['files']:
            path=source/row['file']
            if row['official_lfs_sha256']:
                if sha(path)!=row['official_lfs_sha256']:raise ValueError('Original AR weight changed')
            else:
                content=path.read_bytes();actual=hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()
                if actual!=row['expected_blob_id']:raise ValueError('Declared AR source metadata changed')
        trust='safe.directory='+args.upstream.resolve().as_posix()
        if subprocess.check_output(['git','-c',trust,'-C',str(args.upstream),'rev-parse','HEAD'],text=True).strip()!=UPSTREAM:
            raise ValueError('Unexpected converter revision')
        if subprocess.check_output(['git','-c',trust,'-C',str(args.upstream),'status','--porcelain'],text=True).strip():raise ValueError('Converter checkout must remain pristine')
        build=json.loads((args.quantizer.parent/'build-info.json').read_text(encoding='utf-8-sig'))
        if build['upstream_commit']!=UPSTREAM:raise ValueError('Unexpected quantizer revision')
        atomic_json(args.output_dir/'config.json',{'source':source_manifest(),'download_provenance':plan,
            'upstream_commit':UPSTREAM,'quantizer_sha256':sha(args.quantizer),'imatrix':False,
            'tokenizer_configuration_note':'Pinned public mirror variant; original vocabulary/configuration/weights match official hashes except this explicitly declared tokenizer_config.json variant'})
        status['phase']='convert-bf16';atomic_json(args.output_dir/'status.json',status)
        bf16=args.output_dir/'ar-bf16.gguf'
        bootstrap="import sys,runpy;root=sys.argv.pop(1);sys.path[:0]=[root,root+'/gguf-py'];runpy.run_path(root+'/convert_hf_to_gguf.py',run_name='__main__')"
        with (args.output_dir/'conversion.log').open('x') as log:
            subprocess.run([sys.executable,'-c',bootstrap,str(args.upstream),str(source),'--outfile',str(bf16),'--outtype','bf16'],stdout=log,stderr=subprocess.STDOUT,check=True)
        status['phase']='exact-value-verification';atomic_json(args.output_dir/'status.json',status)
        verified=verify(source,args.upstream,bf16);atomic_json(args.output_dir/'verification.json',verified)
        status['phase']='quantize-q4';atomic_json(args.output_dir/'status.json',status)
        output=args.output_dir/'ar-Q4_K_M.gguf'
        with (args.output_dir/'quantization.log').open('x') as log:
            subprocess.run([str(args.quantizer),str(bf16),str(output),'Q4_K_M','8'],stdout=log,stderr=subprocess.STDOUT,check=True)
        status.update(success=True,phase='complete',bf16_sha256=sha(bf16),q4_sha256=sha(output),q4_bytes=output.stat().st_size,verification=verified,imatrix=False)
    except BaseException as exc:
        status.update(success=False,error=f'{type(exc).__name__}: {exc}');raise
    finally:atomic_json(args.output_dir/'status.json',status)

if __name__=='__main__':main()
