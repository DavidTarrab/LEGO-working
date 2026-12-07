#pragma once
#include "llama.h"
// Local opt-in extension; unmodified encoder behavior remains the default.
// Implemented in generated source copies, never by editing pristine upstream.
extern "C" LLAMA_API bool lego_llama_encoder_output_mask(llama_context* context,bool enabled);
