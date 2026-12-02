"""Generate two pinned opt-in encoder output-selection adaptations using stock GGML ops."""
import hashlib
import json
from pathlib import Path
import sys

upstream,output=map(Path,sys.argv[1:])
output.mkdir(parents=True,exist_ok=True)
def replace(text,before,after,count=1):
    if text.count(before)!=count:raise ValueError('Pinned encoder patch anchor changed: '+before[:80])
    return text.replace(before,after)
original=(upstream/'src/llama-context.cpp').read_text(encoding='utf-8')
text=replace(original,'//\n// llama_context\n//',r'''#include <mutex>
#include <unordered_set>
namespace {
std::mutex lego_encoder_mutex;
std::unordered_set<const llama_context*> lego_encoder_contexts;
bool lego_encoder_is_selective(const llama_context* context) {
    std::lock_guard<std::mutex> lock(lego_encoder_mutex);
    return lego_encoder_contexts.find(context)!=lego_encoder_contexts.end();
}
}
extern "C" LLAMA_API bool lego_llama_encoder_output_mask(llama_context* context,bool enabled) {
    if(!context)return false;
    std::lock_guard<std::mutex> lock(lego_encoder_mutex);
    if(enabled)lego_encoder_contexts.insert(context);else lego_encoder_contexts.erase(context);
    return true;
}
//
// llama_context
//''')
text=replace(text,'llama_context::~llama_context() {','llama_context::~llama_context() {\n    {std::lock_guard<std::mutex> lock(lego_encoder_mutex);lego_encoder_contexts.erase(this);}')
text=replace(text,'// note: during encode, we always output all tokens and skip position continuity checks (output_all=true)\n    if (!balloc->init(batch_inp, model.vocab, true)) {',
    '// Explicit local opt-in; preserve normal encoder semantics for every other caller.\n    const bool selective = model.arch == LLM_ARCH_LLADA_MOE && lego_encoder_is_selective(this);\n    if (!balloc->init(batch_inp, model.vocab, !selective)) {')
text=replace(text,'const uint32_t n_tokens = balloc->get_n_tokens();\n\n    // [TAG_NO_CACHE_PAD]',
    'const uint32_t n_tokens = balloc->get_n_tokens();\n    const uint32_t requested_outputs = selective ? balloc->get_n_outputs() : n_tokens;\n    if (!requested_outputs) return -1;\n\n    // [TAG_NO_CACHE_PAD]')
text=replace(text,'if (output_reserve(n_tokens) < n_tokens) {','if (output_reserve(requested_outputs) < requested_outputs) {')
text=replace(text,'for (uint32_t i = 0; i < n_tokens; ++i) {\n        output_ids[i] = i;\n    }\n\n    n_outputs = n_tokens;',
    'for (uint32_t i = 0, j = 0; i < n_tokens; ++i) {\n        output_ids[i] = !selective || ubatch.output[i] ? j++ : -1;\n    }\n\n    n_outputs = requested_outputs;')
text=replace(text,'ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_tokens*n_vocab*sizeof(float));',
    'ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, requested_outputs*n_vocab*sizeof(float));')
(output/'llama-context.cpp').write_text(text,encoding='utf-8')
model_original=(upstream/'src/models/llada-moe.cpp').read_text(encoding='utf-8')
model=replace(model_original,'    cur = build_lora_mm(model.output, cur, model.output_s);\n\n    cb(cur, "result_output", -1);',
    '    cur = build_lora_mm(model.output, cur, model.output_s);\n    // Preserve stock full-projection arithmetic/kernel shape. Select only readback rows.\n    if (n_outputs != n_tokens) cur = ggml_get_rows(ctx0, cur, inp_out_ids);\n\n    cb(cur, "result_output", -1);')
(output/'llada-moe.cpp').write_text(model,encoding='utf-8')
manifest={'upstream_source_sha256':{'llama-context.cpp':hashlib.sha256((upstream/'src/llama-context.cpp').read_bytes()).hexdigest(),
    'llada-moe.cpp':hashlib.sha256((upstream/'src/models/llada-moe.cpp').read_bytes()).hexdigest()},
    'generated_source_sha256':{name:hashlib.sha256((output/name).read_bytes()).hexdigest() for name in ('llama-context.cpp','llada-moe.cpp')},
    'scope':'Opt-in encoder readback row selection after unchanged full projection; stock GGML/CUDA kernels preserved'}
(output/'patch-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
