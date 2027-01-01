#include "ggml.h"

#include <cstddef>
#include <cstdint>

#if defined(_WIN32)
#define ZONOS_QUANT_EXPORT extern "C" __declspec(dllexport)
#else
#define ZONOS_QUANT_EXPORT extern "C" __attribute__((visibility("default")))
#endif

// Shared-library bridge for gguf Python wheels that can dequantize K-quants but
// do not implement their quantizer. `src` is row-major F32 [nrows, ncols].
ZONOS_QUANT_EXPORT std::size_t zonos_quantize_q4_k(const float * src, void * dst, std::int64_t nrows,
                                                    std::int64_t ncols) {
    return ggml_quantize_chunk(GGML_TYPE_Q4_K, src, dst, 0, nrows, ncols, nullptr);
}
