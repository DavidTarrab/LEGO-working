"""Verify every unquantized GGUF weight against the pinned HF tensors, including expert ordering."""
import argparse
import json
from pathlib import Path
import sys
from profile_dllm import atomic_json

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--upstream',type=Path,required=True)
    parser.add_argument('--gguf',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=False)
    status={'success':None,'checked_gguf_tensors':0,'checked_hf_tensors':0}
    try:
        import numpy as np
        import torch
        from safetensors import safe_open
        sys.path.insert(0,str(args.upstream/'gguf-py'))
        from gguf import GGUFReader,GGMLQuantizationType
        index=json.loads((args.source/'model.safetensors.index.json').read_text())['weight_map']
        reader=GGUFReader(str(args.gguf));consumed=set();checks=[]
        plain={'token_embd.weight':'model.embed_tokens.weight','output.weight':'lm_head.weight','output_norm.weight':'model.norm.weight'}
        layers={'attn_norm':'input_layernorm','ffn_norm':'post_attention_layernorm',
            'ffn_gate_inp':'mlp.gate','attn_q_norm':'self_attn.q_norm','attn_k_norm':'self_attn.k_norm',
            'attn_q':'self_attn.q_proj','attn_k':'self_attn.k_proj','attn_v':'self_attn.v_proj','attn_output':'self_attn.o_proj'}
        for tensor in reader.tensors:
            name=tensor.name
            if name in plain:
                pairs=[(plain[name],tensor.data,tuple(tensor.shape[::-1]))]
            else:
                prefix,layer,kind,suffix=name.split('.')
                if prefix!='blk' or suffix!='weight':raise ValueError('Unknown GGUF tensor '+name)
                if kind.endswith('_exps'):
                    which={'ffn_down_exps':'down_proj','ffn_gate_exps':'gate_proj','ffn_up_exps':'up_proj'}[kind]
                    pairs=[(f'model.layers.{layer}.mlp.experts.{expert}.{which}.weight',tensor.data[expert],tuple(tensor.shape[:-1][::-1])) for expert in range(64)]
                else:
                    pairs=[(f'model.layers.{layer}.{layers[kind]}.weight',tensor.data,tuple(tensor.shape[::-1]))]
            for original,data,shape in pairs:
                with safe_open(str(args.source/index[original]),framework='pt',device='cpu') as file:
                    expected=file.get_tensor(original)
                if tuple(expected.shape)!=shape:raise ValueError('Shape mismatch '+original)
                if tensor.tensor_type==GGMLQuantizationType.BF16:
                    actual=data.view(np.uint16).reshape(shape)
                    equal=np.array_equal(actual,expected.view(torch.uint16).numpy())
                elif tensor.tensor_type==GGMLQuantizationType.F32:
                    equal=np.array_equal(data.reshape(shape),expected.float().numpy())
                else:
                    raise ValueError('Expected unquantized BF16/F32 verification input')
                if not equal:raise AssertionError('Converted weight differs: '+original)
                consumed.add(original)
            checks.append({'tensor':name,'source_tensors':len(pairs),'exact_values_match':True})
            status.update(checked_gguf_tensors=len(checks),checked_hf_tensors=len(consumed))
            atomic_json(args.output_dir/'status.json',status)
        if consumed!=set(index):raise ValueError('Unverified or extra source tensors')
        template=reader.fields['tokenizer.chat_template'].contents()
        if template!=json.loads((args.source/'tokenizer_config.json').read_text())['chat_template']:
            raise AssertionError('GGUF chat template differs from pinned tokenizer')
        atomic_json(args.output_dir/'tensor-checks.json',checks)
        status.update(success=True,chat_template_exact_match=True,
            scope='Exact unquantized conversion values/layout and template; not cross-backend numerical or task-quality equivalence')
    except BaseException as exc:
        status.update(success=False,error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        atomic_json(args.output_dir/'status.json',status)

if __name__=='__main__':main()
