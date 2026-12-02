"""Generate a pinned opt-in encoder readback adaptation; model graph stays unchanged."""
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
text=replace(text,'// note: during encode, we always output all tokens and skip position continuity checks (output_all=true)',
    '// Keep the stock all-output graph and arithmetic; opt-in only narrows host readback.\n    const bool selective = (model.arch == LLM_ARCH_LLADA_MOE || model.arch == LLM_ARCH_DREAM) && lego_encoder_is_selective(this);\n    // note: during encode, we always output all tokens and skip position continuity checks (output_all=true)')
text=replace(text,'ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_tokens*n_vocab*sizeof(float));',
    '''if (!selective) {
            ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_tokens*n_vocab*sizeof(float));
        } else {
            // Batch order is unchanged in single-shot encode. Keep original row offsets
            // in the CPU buffer and reject access to rows that were not requested.
            for (uint32_t i = 0; i < n_tokens;) {
                if (!batch_inp.tokens[i].output) { output_ids[i] = -1; ++i; continue; }
                const uint32_t first = i;
                while (i < n_tokens && batch_inp.tokens[i].output) ++i;
                const size_t offset = size_t(first)*n_vocab*sizeof(float);
                const size_t length = size_t(i-first)*n_vocab*sizeof(float);
                ggml_backend_tensor_get_async(backend_res, t_logits, logits.data + size_t(first)*n_vocab, offset, length);
            }
        }''')
(output/'llama-context.cpp').write_text(text,encoding='utf-8')
manifest={'upstream_source_sha256':{'llama-context.cpp':hashlib.sha256((upstream/'src/llama-context.cpp').read_bytes()).hexdigest(),
    'llada-moe.cpp':hashlib.sha256((upstream/'src/models/llada-moe.cpp').read_bytes()).hexdigest(),
    'dream.cpp':hashlib.sha256((upstream/'src/models/dream.cpp').read_bytes()).hexdigest()},
    'generated_source_sha256':{'llama-context.cpp':hashlib.sha256((output/'llama-context.cpp').read_bytes()).hexdigest()},
    'scope':'Opt-in selected host copy ranges from unchanged full encoder logits; no model graph or CUDA kernel changes'}
(output/'patch-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
