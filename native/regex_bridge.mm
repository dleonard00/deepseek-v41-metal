#import <Foundation/Foundation.h>
#include "regex_bridge.h"
#include <stdlib.h>
#include <vector>
#include <utility>

static NSRegularExpression* g_re0 = nil;
static NSRegularExpression* g_re1 = nil;
static NSRegularExpression* g_re2 = nil;

static void init_regexes_once(void) {
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        NSError* err = nil;
        // Exact 3 Split(Isolated) patterns from DeepSeek-V4.1 tokenizer.json!
        g_re0 = [NSRegularExpression regularExpressionWithPattern:@"\\p{N}{1,3}" options:0 error:&err];
        g_re1 = [NSRegularExpression regularExpressionWithPattern:@"[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+" options:0 error:&err];
        g_re2 = [NSRegularExpression regularExpressionWithPattern:
            @"[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"
            options:0 error:&err];
    });
}

static void split_isolated(NSString* str, NSRegularExpression* re,
                           const std::vector<std::pair<NSUInteger, NSUInteger>>& in_ranges,
                           std::vector<std::pair<NSUInteger, NSUInteger>>& out_ranges) {
    out_ranges.clear();
    out_ranges.reserve(in_ranges.size() * 2);
    for (const auto& rng : in_ranges) {
        NSUInteger cur = rng.first;
        NSUInteger end = rng.second;
        if (cur >= end) continue;
        NSArray<NSTextCheckingResult*>* matches = [re matchesInString:str options:0 range:NSMakeRange(cur, end - cur)];
        for (NSTextCheckingResult* m in matches) {
            NSRange mr = m.range;
            if (mr.length == 0) continue;
            if (mr.location > cur) {
                out_ranges.emplace_back(cur, mr.location);
            }
            out_ranges.emplace_back(mr.location, mr.location + mr.length);
            cur = mr.location + mr.length;
        }
        if (cur < end) {
            out_ranges.emplace_back(cur, end);
        }
    }
}

extern "C" size_t ds41_pretokenize_utf8(const char* utf8, size_t len, uint32_t** out_starts, uint32_t** out_ends) {
    init_regexes_once();
    if (!utf8 || len == 0) {
        *out_starts = nullptr;
        *out_ends = nullptr;
        return 0;
    }
    @autoreleasepool {
        NSString* str = [[NSString alloc] initWithBytes:utf8 length:len encoding:NSUTF8StringEncoding];
        if (!str) {
            // Fallback: single piece
            *out_starts = (uint32_t*)malloc(sizeof(uint32_t));
            *out_ends   = (uint32_t*)malloc(sizeof(uint32_t));
            (*out_starts)[0] = 0;
            (*out_ends)[0]   = (uint32_t)len;
            return 1;
        }
        NSUInteger u16_len = [str length];
        // Build UTF-16 code-unit index -> UTF-8 byte offset table in O(len)!
        std::vector<uint32_t> u16_to_u8(u16_len + 1, 0);
        {
            size_t bi = 0;
            NSUInteger ui = 0;
            while (bi < len && ui < u16_len) {
                unsigned char c = (unsigned char)utf8[bi];
                if (c < 0x80) {
                    u16_to_u8[ui++] = (uint32_t)bi;
                    bi += 1;
                } else if ((c & 0xE0) == 0xC0) {
                    u16_to_u8[ui++] = (uint32_t)bi;
                    bi += 2;
                } else if ((c & 0xF0) == 0xE0) {
                    u16_to_u8[ui++] = (uint32_t)bi;
                    bi += 3;
                } else {
                    // 4-byte UTF-8 = UTF-16 surrogate pair (2 code units)
                    u16_to_u8[ui++] = (uint32_t)bi;
                    if (ui < u16_len) u16_to_u8[ui++] = (uint32_t)bi;
                    bi += 4;
                }
            }
            u16_to_u8[u16_len] = (uint32_t)len;
        }

        std::vector<std::pair<NSUInteger, NSUInteger>> r0 = {{0, u16_len}};
        std::vector<std::pair<NSUInteger, NSUInteger>> r1, r2;
        split_isolated(str, g_re0, r0, r1);
        split_isolated(str, g_re1, r1, r2);
        split_isolated(str, g_re2, r2, r1);

        size_t n = r1.size();
        uint32_t* st = (uint32_t*)malloc(n * sizeof(uint32_t));
        uint32_t* en = (uint32_t*)malloc(n * sizeof(uint32_t));
        for (size_t i = 0; i < n; ++i) {
            st[i] = u16_to_u8[r1[i].first];
            en[i] = u16_to_u8[r1[i].second];
        }
        *out_starts = st;
        *out_ends   = en;
        return n;
    }
}

extern "C" void ds41_free_splits(uint32_t* starts, uint32_t* ends) {
    if (starts) free(starts);
    if (ends)   free(ends);
}
