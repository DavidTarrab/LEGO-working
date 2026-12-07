"""Publisher one-pass references; CPU float32 streams layers to bound host memory."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

from profile_dllm import atomic_json,source_manifest
from response_contract import SYSTEM
from runtime import MODEL_ID,MODEL_REVISION,MASK_ID
from validate_native import PROBES

def manual_forward(model,hidden,position_ids):
    positions=model.model.rotary_emb(hidden,position_ids)
    for layer in model.model.layers:
        hidden=layer(hidden,position_ids=position_ids,position_embeddings=positions,use_cache=False)[0]
    return model.lm_head(model.model.norm(hidden))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache-dir',required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--mode',choices=['cpu-f32-stream','cuda-bf16-stream','cuda-bf16'],required=True)
    args=p.parse_args();args.output_dir.mkdir(parents=True,exist_ok=False)
    status={'success':None,'phase':'initializing','completed_layers':0}
    atomic_json(args.output_dir/'status.json',status)
    try:
        import numpy as np
        import torch
        from transformers import AutoConfig,AutoModel,AutoTokenizer
        from huggingface_hub import snapshot_download
        torch.set_num_threads(8);torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        kwargs={'revision':MODEL_REVISION,'cache_dir':args.cache_dir,'local_files_only':True,'trust_remote_code':True}
        tokenizer=AutoTokenizer.from_pretrained(MODEL_ID,**kwargs)
        source=source_manifest()
        if source['dirty']:raise ValueError('Commit reference source before diagnostic execution')
        atomic_json(args.output_dir/'config.json',{'source':source,'model_id':MODEL_ID,'revision':MODEL_REVISION,
            'mode':args.mode,'attention':'publisher-eager-full-noncausal','tf32':False,'prompts':PROBES,
            'scope':'Numerical reference diagnostic; no latency/throughput claim'})
        inputs=[]
        for prompt in PROBES:
            rendered=tokenizer.apply_chat_template([{'role':'system','content':SYSTEM},{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True)
            ids=tokenizer(rendered,add_special_tokens=False).input_ids
            inputs.append({'prompt':prompt,'input_ids':ids,'canvas':ids+[MASK_ID]*8})
        atomic_json(args.output_dir/'inputs.json',inputs)
        if args.mode=='cuda-bf16':
            if not torch.cuda.is_available():raise RuntimeError('CUDA reference requires CUDA')
            model=AutoModel.from_pretrained(MODEL_ID,**kwargs,torch_dtype=torch.bfloat16,
                device_map={'':'cuda:0'},low_cpu_mem_usage=True,attn_implementation='eager').eval()
            with torch.inference_mode():
                for index,row in enumerate(inputs):
                    tensor=torch.tensor([row['canvas']],device='cuda:0')
                    result=model(tensor,use_cache=False,output_hidden_states=True)
                    np.save(args.output_dir/f'probe-{index}-logits.npy',result.logits[0,-8:].float().cpu().numpy())
                    for layer,hidden in enumerate(result.hidden_states):
                        np.save(args.output_dir/f'probe-{index}-hidden-{layer}.npy',hidden[0].float().cpu().numpy())
                    status['probe']=index;atomic_json(args.output_dir/'status.json',status)
            status['peak_cuda_allocated_bytes']=torch.cuda.max_memory_allocated()
        else:
            from accelerate import init_empty_weights
            from accelerate.utils import set_module_tensor_to_device
            from safetensors import safe_open
            from transformers.dynamic_module_utils import get_class_from_dynamic_module
            publisher_class=get_class_from_dynamic_module('modeling_lladamoe.LLaDAMoEModelLM',MODEL_ID,
                revision=MODEL_REVISION,cache_dir=args.cache_dir,local_files_only=True)
            torch.set_default_dtype(torch.float32)
            device='cuda:0' if args.mode=='cuda-bf16-stream' else 'cpu'
            dtype=torch.bfloat16 if args.mode=='cuda-bf16-stream' else torch.float32
            if device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA reference requires CUDA')
            # First validate the manual layer sequence against the full publisher
            # forward on a tiny random CPU model. This is not model-quality evidence.
            config=AutoConfig.from_pretrained(MODEL_ID,**kwargs)
            tiny=config.__class__.from_dict(config.to_dict())
            for key,value in {'hidden_size':32,'num_hidden_layers':2,'num_attention_heads':4,'num_key_value_heads':4,
                'num_experts':4,'num_experts_per_tok':2,'expert_intermediate_size':16,'dense_intermediate_size':64,
                'vocab_size':64,'moe_layer_freq':[1,1],'pad_token_id':0,'eos_token_id':1}.items():setattr(tiny,key,value)
            tiny._attn_implementation='eager';torch.manual_seed(1399)
            miniature=publisher_class(tiny).eval()
            with torch.inference_mode():
                ids=torch.tensor([[3,4,5,6]]);x=miniature.model.embed_tokens(ids);pos=torch.arange(4)[None,:]
                expected=miniature(ids,use_cache=False).logits
                actual=manual_forward(miniature,x,pos)
                torch.testing.assert_close(actual,expected,rtol=0,atol=0)
            del miniature
            status['manual_layer_sequence_matches_full_publisher_forward']=True
            config._attn_implementation='eager'
            with init_empty_weights():model=publisher_class(config).eval()
            model.model.rotary_emb.to(device)
            snapshot=Path(snapshot_download(MODEL_ID,revision=MODEL_REVISION,cache_dir=args.cache_dir,local_files_only=True))
            mapping=json.loads((snapshot/'model.safetensors.index.json').read_text())['weight_map']
            with ExitStack() as stack,torch.inference_mode():
                files={name:stack.enter_context(safe_open(str(snapshot/name),framework='pt',device='cpu')) for name in set(mapping.values())}
                def load(prefix):
                    for name,file in mapping.items():
                        if name.startswith(prefix):
                            set_module_tensor_to_device(model,name,device,value=files[file].get_tensor(name),dtype=dtype)
                load('model.embed_tokens.')
                hidden=[model.model.embed_tokens(torch.tensor([row['canvas']],device=device)) for row in inputs]
                model.model.embed_tokens.to_empty(device='meta')
                positions=[torch.arange(len(row['canvas']),device=device)[None,:] for row in inputs]
                rotations=[model.model.rotary_emb(x,pos) for x,pos in zip(hidden,positions)]
                for index,x in enumerate(hidden):np.save(args.output_dir/f'probe-{index}-hidden-0.npy',x[0].float().cpu().numpy())
                for layer,module in enumerate(model.model.layers):
                    load(f'model.layers.{layer}.')
                    for index in range(len(inputs)):
                        hidden[index]=module(hidden[index],position_ids=positions[index],position_embeddings=rotations[index],use_cache=False)[0]
                        np.save(args.output_dir/f'probe-{index}-hidden-{layer+1}.npy',hidden[index][0].float().cpu().numpy())
                    module.to_empty(device='meta')
                    status.update(phase='streamed-reference',completed_layers=layer+1)
                    atomic_json(args.output_dir/'status.json',status)
                    print(json.dumps({'completed_layers':layer+1}),flush=True)
                load('model.norm.');load('lm_head.')
                for index,x in enumerate(hidden):
                    normalized=model.model.norm(x)
                    np.save(args.output_dir/f'probe-{index}-normalized.npy',normalized[0].float().cpu().numpy())
                    np.save(args.output_dir/f'probe-{index}-logits.npy',model.lm_head(normalized[:,-8:])[0].float().cpu().numpy())
            if device.startswith('cuda'):status['peak_cuda_allocated_bytes']=torch.cuda.max_memory_allocated()
            status['residency']='one publisher layer at a time; diagnostic only'
        status.update(success=True,phase='complete')
    except BaseException as exc:
        status.update(success=False,error=f'{type(exc).__name__}: {exc}');raise
    finally:atomic_json(args.output_dir/'status.json',status)

if __name__=='__main__':main()
