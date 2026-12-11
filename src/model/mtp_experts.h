#pragma once
// The MTP layer's 256 routed experts are BF16 in the checkpoint (6 MiB each, `mtp*` is excluded from quantization).
// To stream them through ExpertCache like every other layer, they are quantized once to NVFP4 (modelopt's scheme:
// E2M1 codes, FP8 E4M3 scale per 16 values, FP32 scale per matrix) into a cache file next to the model.
#include <string>

#include "core/safetensors.h"

namespace qbe {

// Builds `path` if it is missing or stale (a few seconds, ~450 MB), then adds index entries that describe its contents
// as layer `as_layer`'s NVFP4 experts under the checkpoint's own names
// ("model.language_model.layers.<as_layer>.mlp.experts.<e>.<gate|up|down>_proj.weight[_scale[_2]]").
void add_mtp_experts(TensorIndex& idx, const std::string& path, int as_layer);

// E2M1 code (sign in bit 3) nearest to v; ties go to the smaller magnitude. Exposed for the self-check.
int e2m1_encode(float v);

}  // namespace qbe
