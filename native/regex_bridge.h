#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Split UTF-8 text into byte-offset ranges [starts[i], ends[i]) using DeepSeek-V4.1's exact
// 3-stage ICU/Unicode pre-tokenizer regexes (Split Isolated: \p{N}{1,3}, CJK/JP, GPT-4/DeepSeek regex).
// Returns number of pieces, writing heap-allocated arrays (caller frees with ds41_free_splits).
size_t ds41_pretokenize_utf8(const char* utf8, size_t len, uint32_t** out_starts, uint32_t** out_ends);
void   ds41_free_splits(uint32_t* starts, uint32_t* ends);

#ifdef __cplusplus
}
#endif
