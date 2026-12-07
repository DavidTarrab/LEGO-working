"""Small GPU comparison against unmodified publisher Dream generation code."""
import argparse
import copy
from contextlib import nullcontext
import gc
import hashlib
import json
from pathlib import Path
import struct
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dream_editor_backend import check_edit_response, editor_server
from measure_http import http_json
from model_profiles import PROFILES
from native_backend import sha
from primary_pair import read
from profile_dllm import atomic_json

PROFILES_TO_TRY = (('origin', .6), ('entropy', .2))


def load_official(model_dir, gguf_path=None):
    """Avoid a Windows safetensors mmap crash; keep model/inference code unchanged.

    Stream one weight at a time to GPU. Buffers remain real during empty-weight
    initialization, so nonpersistent rotary frequencies are not uninitialized.
    """
    import torch
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from transformers import AutoConfig, AutoModel
    config = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    with init_empty_weights():
        model = AutoModel.from_config(config, trust_remote_code=True,
                    torch_dtype=torch.bfloat16, attn_implementation='sdpa')
    loaded = set()
    if gguf_path:
        # Dense Dream GGUF conversion uses original Q/K layout (prepare_dense_pair).
        sys.path.insert(0,str(model_dir.parents[2]/'llama-upstream/gguf-py'))
        from gguf import GGUFReader, dequantize
        plain = {'token_embd.weight':'model.embed_tokens.weight',
                 'output.weight':'lm_head.weight','output_norm.weight':'model.norm.weight'}
        names = {'attn_norm':'input_layernorm','ffn_norm':'post_attention_layernorm',
                 'attn_q':'self_attn.q_proj','attn_k':'self_attn.k_proj',
                 'attn_v':'self_attn.v_proj','attn_output':'self_attn.o_proj',
                 'ffn_gate':'mlp.gate_proj','ffn_up':'mlp.up_proj','ffn_down':'mlp.down_proj'}
        for item in GGUFReader(str(gguf_path)).tensors:
            if item.name in plain:
                name=plain[item.name]
            else:
                _,layer,kind,suffix=item.name.split('.')
                name=f'model.layers.{layer}.{names[kind]}.{suffix}'
            value=torch.from_numpy(dequantize(item.data,item.tensor_type).copy()).reshape(tuple(item.shape[::-1]))
            set_module_tensor_to_device(model,name,'cuda:0',value=value)
            loaded.add(name)
            del value
        print(json.dumps(dict(loaded='dequantized Q4_K_M GGUF into official BF16 model')),flush=True)
    for shard in (() if gguf_path else sorted(model_dir.glob('model-*.safetensors'))):
        with shard.open('rb') as stream:
            header_size = struct.unpack('<Q', stream.read(8))[0]
            header = json.loads(stream.read(header_size))
            for name, info in header.items():
                if name == '__metadata__':
                    continue
                begin, end = info['data_offsets']
                stream.seek(8 + header_size + begin)
                data = bytearray(stream.read(end - begin))
                tensor = torch.frombuffer(data, dtype={'BF16': torch.bfloat16, 'F32': torch.float32}[info['dtype']]).reshape(info['shape'])
                set_module_tensor_to_device(model, name, 'cuda:0', value=tensor)
                loaded.add(name)
                del tensor, data
        print(json.dumps(dict(loaded=shard.name)), flush=True)
    if loaded != set(model.state_dict()):
        raise ValueError('Missing or unexpected weights')
    model = model.to('cuda:0').eval()
    if any(parameter.device.type != 'cuda' for parameter in model.parameters()):
        raise ValueError('Official reference must run entirely on GPU')
    gc.collect()
    torch.cuda.empty_cache()
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', choices=('official', 'native'), required=True)
    for key in ('manifest', 'sweep-dir', 'output-dir'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--binary', type=Path)
    p.add_argument('--steps', type=int, default=24)
    p.add_argument('--case-ids',nargs='+',help='Restrict a follow-up to selected sweep entries')
    p.add_argument('--preserve-from',type=int,help='Keep the source suffix from this token position fixed (publisher token hook)')
    p.add_argument('--official-gguf',type=Path,
                   help='Use GGUF-dequantized weights in official model to isolate quantization effects')
    a = p.parse_args()
    if a.backend != 'official' and a.official_gguf:
        p.error('--official-gguf requires the official backend')
    import torch
    import transformers
    torch.set_num_threads(8)
    manifest = read(a.manifest)
    model_dir = Path(manifest['sources_root']) / 'dream'
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    sweep = read(a.sweep_dir / 'config.json')
    cases=[case for case in sweep['cases'] if not a.case_ids or case['id'] in a.case_ids]
    if not cases or (a.case_ids and {case['id'] for case in cases}!=set(a.case_ids)):
        raise ValueError('Unknown or empty case selection')
    if a.steps not in sweep['passes'] or (a.backend == 'native' and not a.binary):
        raise ValueError('Supported sweep budget and native binary required')
    a.output_dir.mkdir(parents=True, exist_ok=False)
    atomic_json(a.output_dir / 'config.json', dict(backend=a.backend, steps=a.steps, seed=11,
        profiles=PROFILES_TO_TRY, case_ids=[case['id'] for case in cases],preserve_from=a.preserve_from,
        sweep_config_sha256=sha(a.sweep_dir/'config.json'),
        script_sha256=sha(Path(__file__)), model_revision=PROFILES['dream']['revision'],
        model_source_sha256={f.name:sha(f) for f in model_dir.glob('*.py')},
        torch=torch.__version__, transformers=transformers.__version__,
        precision=('GGUF Q4_K_M dequantized and rounded to BF16' if a.official_gguf else 'BF16, original weights') if a.backend=='official' else 'Q4_K_M, existing native editor',
        official_gguf_sha256=sha(a.official_gguf) if a.official_gguf else None,
        rng='Torch CUDA' if a.backend=='official' else 'counter SplitMix64',
        scope='Development comparison; different precision/RNG. No output-ID equivalence or matched speedup claim.'))
    rows, state = [], dict(success=None, phase='loading', completed=0, planned=2*len(cases))
    atomic_json(a.output_dir/'status.json', state)
    try:
        model = load_official(model_dir,a.official_gguf) if a.backend == 'official' else None
        if model is not None:
            atomic_json(a.output_dir/'gpu.json',dict(device=torch.cuda.get_device_name(),
                parameters=sum(parameter.numel() for parameter in model.parameters()),
                allocated_bytes=torch.cuda.memory_allocated(),dtype=str(next(model.parameters()).dtype),
                attention=model.config._attn_implementation,cpu_offload=False))
        server = editor_server(a.binary, manifest, a.output_dir/'server', terminal_eos=False) if model is None else nullcontext((None, None))
        with server as (uri, _):
            for case in cases:
                for algorithm, temperature in PROFILES_TO_TRY:
                    request = copy.deepcopy(next(req for req in case['requests'] if req['steps'] == a.steps))
                    request.update(sampling_alg=algorithm,temperature=temperature)
                    if a.preserve_from is not None:
                        mask=request['edit']['editable_mask']
                        if not 0<a.preserve_from<len(mask):
                            raise ValueError('Fixed suffix starts outside original dialogue')
                        mask[a.preserve_from:]=[False]*(len(mask)-a.preserve_from)
                    if model is not None:
                        ids = torch.tensor([tokenizer.encode(request['prompt'],add_special_tokens=False)],device='cuda')
                        fixed=[i for i,editable in enumerate(request['edit']['editable_mask']) if not editable]
                        indices=torch.tensor([ids.shape[1]+i for i in fixed],device='cuda',dtype=torch.long)
                        values=torch.tensor([request['edit']['source_ids'][i] for i in fixed],device='cuda',dtype=torch.long)
                        # Token-control hook adapted from DreamLM/Dream/demo_token_control.py.
                        def keep_fixed(step,x,logits):
                            if fixed:
                                x[0,indices]=values
                            return x
                        torch.manual_seed(11)
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                        with torch.inference_mode():
                            # Publisher README / demo_token_control.py recipes.
                            output = model.diffusion_generate(ids, max_new_tokens=request['n_predict'],
                                steps=a.steps, temperature=temperature, top_p=.95, alg=algorithm,
                                alg_temp=0., return_dict_in_generate=True,generation_tokens_hook_func=keep_fixed)
                        torch.cuda.synchronize()
                        elapsed = (time.perf_counter()-start)*1000
                        canvas = output.sequences[0,ids.shape[1]:].tolist()
                        end = next((i for i,t in enumerate(canvas) if t==tokenizer.eos_token_id),len(canvas))
                        visible = [t for t in canvas[:end] if t not in tokenizer.all_special_ids]
                        reply = dict(content=tokenizer.decode(visible,clean_up_tokenization_spaces=False).strip(),
                            canvas_ids=canvas,output_ids=visible,generation_wall_ms=elapsed,actual_forwards=a.steps,
                            fixed_tokens_preserved=all(canvas[i]==request['edit']['source_ids'][i] for i in fixed),
                            fixed_tokens_visible=all(i<end for i in fixed))
                        if tokenizer.mask_token_id in canvas:
                            raise ValueError('Unresolved masks in official completion')
                    else:
                        reply = http_json(uri+'/completion',request)
                        try:
                            check_edit_response(request,reply,set(PROFILES['dream']['eos_ids']),terminal_eos=False)
                        except ValueError as exc:
                            if 'empty visible' not in str(exc):
                                raise
                    rows.append(dict(case_id=case['id'],request=request,response=reply,
                        nonempty=bool(reply['content'].strip()),source_unchanged=reply['content']==case['original'],
                        content_sha256=hashlib.sha256(reply['content'].encode()).hexdigest()))
                    atomic_json(a.output_dir/'responses.json',rows)
                    state.update(phase=case['id'],completed=len(rows))
                    atomic_json(a.output_dir/'status.json',state)
                print(json.dumps(dict(case=case['id'],completed=len(rows))),flush=True)
        state.update(success=True,phase='complete',nonempty=sum(row['nonempty'] for row in rows))
    except BaseException as exc:
        state.update(success=False,error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        atomic_json(a.output_dir/'status.json',state)


if __name__ == '__main__':
    main()
