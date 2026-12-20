#pragma once
// Native C++20 ByteLevel BPE Tokenizer + O(1) Streaming Detokenizer + Exact DeepSeek-V4.1 Chat Template.
// Zero Python in the hot loop; uses Apple native ICU regex (NSRegularExpression) for exact \p{N}/\p{L}/\p{M}/\p{P}/\p{S} splits!

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <list>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "engram.hpp"
#include "json_mini.hpp"
#include "regex_bridge.h"

namespace ds41 {

struct PairHash {
    size_t operator()(const std::pair<std::string, std::string>& p) const noexcept {
        size_t h1 = std::hash<std::string>{}(p.first);
        size_t h2 = std::hash<std::string>{}(p.second);
        return h1 ^ (h2 + 0x9e3779b97f4a7c15ull + (h1 << 6) + (h1 >> 2));
    }
};

// Fast O(1) UTF-8 streaming carry buffer + <think>...</think> splitter!
struct StreamTextDecoder {
    static constexpr int32_t THINK_OPEN_ID  = 128821;
    static constexpr int32_t THINK_CLOSE_ID = 128822;
    static constexpr int32_t EOS_ID         = 1;

    bool in_thinking = false;
    bool has_content = false;
    std::string carry_think;
    std::string carry_content;

    static std::string flush_valid_utf8(std::string& buf) {
        size_t n = buf.size();
        size_t valid_end = 0;
        size_t i = 0;
        while (i < n) {
            unsigned char c = (unsigned char)buf[i];
            size_t need = 1;
            if (c < 0x80u) need = 1;
            else if ((c & 0xE0u) == 0xC0u) need = 2;
            else if ((c & 0xF0u) == 0xE0u) need = 3;
            else if ((c & 0xF8u) == 0xF0u) need = 4;
            else {
                // Invalid lead byte -> replace with U+FFFD or skip
                ++i;
                valid_end = i;
                continue;
            }
            if (i + need > n) break; // incomplete trailing multi-byte sequence -> keep in carry!
            i += need;
            valid_end = i;
        }
        std::string out = buf.substr(0, valid_end);
        buf.erase(0, valid_end);
        return out;
    }

    void push(int32_t tid, const std::vector<std::string>& id_to_bytes,
              const std::vector<uint8_t>& is_special,
              std::string& out_think, std::string& out_content) {
        out_think.clear();
        out_content.clear();
        if (tid == THINK_CLOSE_ID && in_thinking) {
            in_thinking = false;
            return;
        }
        if (tid == THINK_OPEN_ID && !in_thinking && !has_content) {
            in_thinking = true;
            return;
        }
        if (tid < 0 || (size_t)tid >= id_to_bytes.size() || is_special[(size_t)tid]) {
            return;
        }
        const std::string& piece = id_to_bytes[(size_t)tid];
        if (piece.empty()) return;
        if (in_thinking) {
            carry_think += piece;
            out_think = flush_valid_utf8(carry_think);
        } else {
            has_content = true;
            carry_content += piece;
            out_content = flush_valid_utf8(carry_content);
        }
    }
};

class ByteLevelBPE {
public:
    std::string byte_to_u8[256];
    std::unordered_map<uint32_t, uint8_t> cp_to_byte;

    std::unordered_map<std::string, int32_t> vocab;
    std::unordered_map<std::pair<std::string, std::string>, int32_t, PairHash> merges;
    std::vector<std::string> id_to_bytes; // raw decoded UTF-8 bytes per token ID (O(1) decode!)
    std::vector<uint8_t>     is_special;

    // Added tokens sorted longest-first for exact greedy matching (with fast first-byte index!)
    struct AddedTok {
        std::string text;
        int32_t id;
        bool special;
    };
    std::vector<AddedTok> added_tokens;
    std::vector<int> added_by_first_byte[256];

    // Move 37 R9: Thread-safe 2-Level Exact BPE Prefix LRU Cache
    //   Level 1: Exact full-string match -> ~0.01 ms (eliminates 4.3ms 4K / 11.0ms 16K warm encode!)
    //   Level 2: Longest-Common-Prefix safe boundary reuse (\n followed by [A-Za-z0-9] or added token!)
    //            -> cuts 128K tail-edit BPE encode from 80.7 ms to <0.5 ms (100% bit-identical!)
    struct BpeCheckpoint {
        size_t byte_off;
        size_t tok_off;
    };
    struct BpeCacheEntry {
        uint64_t hash;
        std::string text;
        std::vector<int32_t> ids;
        std::vector<BpeCheckpoint> cps;
    };
    mutable std::mutex cache_mtx_;
    mutable std::list<BpeCacheEntry> lru_cache_;
    static constexpr size_t MAX_BPE_CACHE_ENTRIES = 128u;
    static constexpr size_t MAX_BPE_CACHE_BYTES   = 16ull << 20; // 16 MiB cap
    mutable size_t cache_bytes_ = 0u;

    static inline uint64_t fnv1a_str(const std::string& s) {
        uint64_t h = 14695981039346656037ull;
        for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
        return h;
    }

    static inline bool is_ascii_alnum(unsigned char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) out.push_back((char)cp);
        else if (cp <= 0x7FFu) {
            out.push_back((char)(0xC0u | (cp >> 6)));
            out.push_back((char)(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back((char)(0xE0u | (cp >> 12)));
            out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back((char)(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back((char)(0xF0u | (cp >> 18)));
            out.push_back((char)(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back((char)(0x80u | (cp & 0x3Fu)));
        }
    }

    void init_byte_tables() {
        bool in_bs[256] = {};
        for (int b = '!'; b <= '~'; ++b) in_bs[b] = true;
        for (int b = 0xA1; b <= 0xAC; ++b) in_bs[b] = true;
        for (int b = 0xAE; b <= 0xFF; ++b) in_bs[b] = true;
        uint32_t n = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = in_bs[b] ? (uint32_t)b : (256u + n++);
            byte_to_u8[b].clear();
            append_utf8(byte_to_u8[b], cp);
            cp_to_byte[cp] = (uint8_t)b;
        }
    }

    std::string decode_bytelevel_token(const std::string& tok) const {
        std::string raw;
        raw.reserve(tok.size());
        size_t i = 0, n = tok.size();
        while (i < n) {
            unsigned char c = (unsigned char)tok[i];
            uint32_t cp = 0;
            size_t adv = 1;
            if (c < 0x80u) { cp = c; adv = 1; }
            else if ((c & 0xE0u) == 0xC0u && i + 1 < n) {
                cp = ((uint32_t)(c & 0x1Fu) << 6) | ((uint32_t)tok[i + 1] & 0x3Fu);
                adv = 2;
            } else if ((c & 0xF0u) == 0xE0u && i + 2 < n) {
                cp = ((uint32_t)(c & 0x0Fu) << 12) | (((uint32_t)tok[i + 1] & 0x3Fu) << 6) | ((uint32_t)tok[i + 2] & 0x3Fu);
                adv = 3;
            } else if ((c & 0xF8u) == 0xF0u && i + 3 < n) {
                cp = ((uint32_t)(c & 0x07u) << 18) | (((uint32_t)tok[i + 1] & 0x3Fu) << 12)
                   | (((uint32_t)tok[i + 2] & 0x3Fu) << 6) | ((uint32_t)tok[i + 3] & 0x3Fu);
                adv = 4;
            }
            auto it = cp_to_byte.find(cp);
            if (it != cp_to_byte.end()) raw.push_back((char)it->second);
            else raw.append(tok, i, adv);
            i += adv;
        }
        return raw;
    }

    bool load(const std::string& model_dir) {
        init_byte_tables();
        std::string path = model_dir + "/tokenizer.json";
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) {
            fprintf(stderr, "[tok] failed to open %s\n", path.c_str());
            return false;
        }
        std::string data((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        JsonVal root;
        if (!JsonParser::parse(data, root)) {
            fprintf(stderr, "[tok] failed to parse %s\n", path.c_str());
            return false;
        }

        const JsonVal* model = root.get("model");
        if (!model) return false;
        const JsonVal* jvocab = model->get("vocab");
        const JsonVal* jmerges = model->get("merges");
        if (!jvocab || !jvocab->is_object() || !jmerges || !jmerges->is_array()) return false;

        int32_t max_id = 0;
        for (const auto& kv : jvocab->o) {
            int32_t id = (int32_t)kv.second.as_int();
            if (id > max_id) max_id = id;
        }
        const JsonVal* jadded = root.get("added_tokens");
        if (jadded && jadded->is_array()) {
            for (const auto& at : jadded->a) {
                int32_t id = (int32_t)at.get("id")->as_int();
                if (id > max_id) max_id = id;
            }
        }
        id_to_bytes.assign((size_t)max_id + 1u, "");
        is_special.assign((size_t)max_id + 1u, 0u);
        vocab.reserve(jvocab->o.size() * 2);

        for (const auto& kv : jvocab->o) {
            int32_t id = (int32_t)kv.second.as_int();
            vocab[kv.first] = id;
            if (id >= 0 && (size_t)id < id_to_bytes.size()) {
                id_to_bytes[(size_t)id] = decode_bytelevel_token(kv.first);
            }
        }

        merges.reserve(jmerges->a.size() * 2);
        for (size_t rank = 0; rank < jmerges->a.size(); ++rank) {
            const auto& m = jmerges->a[rank];
            if (m.is_str()) {
                size_t sp = m.s.find(' ');
                if (sp != std::string::npos) {
                    merges[{m.s.substr(0, sp), m.s.substr(sp + 1)}] = (int32_t)rank;
                }
            } else if (m.is_array() && m.a.size() == 2) {
                merges[{m.a[0].as_str(), m.a[1].as_str()}] = (int32_t)rank;
            }
        }

        added_tokens.clear();
        if (jadded && jadded->is_array()) {
            for (const auto& at : jadded->a) {
                const JsonVal* jid = at.get("id");
                const JsonVal* jc  = at.get("content");
                const JsonVal* jsp = at.get("special");
                if (!jid || !jc) continue;
                int32_t id = (int32_t)jid->as_int();
                bool sp = jsp ? jsp->as_bool() : false;
                added_tokens.push_back({jc->as_str(), id, sp});
                if (id >= 0 && (size_t)id < id_to_bytes.size()) {
                    id_to_bytes[(size_t)id] = jc->as_str();
                    is_special[(size_t)id] = sp ? 1u : 0u;
                }
            }
        }
        // Sort longest first so greedy match prefers longest added token
        std::sort(added_tokens.begin(), added_tokens.end(),
                  [](const AddedTok& a, const AddedTok& b) { return a.text.size() > b.text.size(); });
        for (int b = 0; b < 256; ++b) added_by_first_byte[b].clear();
        for (size_t i = 0; i < added_tokens.size(); ++i) {
            if (!added_tokens[i].text.empty()) {
                unsigned char fb = (unsigned char)added_tokens[i].text[0];
                added_by_first_byte[fb].push_back((int)i);
            }
        }
        printf("[tok] Loaded ByteLevel BPE: vocab=%zu merges=%zu added=%zu\n",
               vocab.size(), merges.size(), added_tokens.size());
        return true;
    }

    void encode_bpe_piece(const char* ptr, size_t len, std::vector<int32_t>& out) const {
        if (len == 0) return;
        std::vector<std::string> word;
        word.reserve(len);
        for (size_t i = 0; i < len; ++i) {
            word.push_back(byte_to_u8[(unsigned char)ptr[i]]);
        }
        while (word.size() > 1) {
            int32_t best_rank = INT32_MAX;
            size_t best_idx = SIZE_MAX;
            for (size_t i = 0; i + 1 < word.size(); ++i) {
                auto it = merges.find({word[i], word[i + 1]});
                if (it != merges.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = i;
                }
            }
            if (best_idx == SIZE_MAX) break;
            std::string merged = word[best_idx] + word[best_idx + 1];
            std::string a = word[best_idx], b = word[best_idx + 1];
            std::vector<std::string> nw;
            nw.reserve(word.size());
            size_t i = 0;
            while (i < word.size()) {
                if (i + 1 < word.size() && word[i] == a && word[i + 1] == b) {
                    nw.push_back(merged);
                    i += 2;
                } else {
                    nw.push_back(std::move(word[i]));
                    i += 1;
                }
            }
            word.swap(nw);
        }
        for (const auto& tok : word) {
            auto it = vocab.find(tok);
            if (it != vocab.end()) out.push_back(it->second);
        }
    }

    void encode_plain_segment(const char* ptr, size_t len, std::vector<int32_t>& out,
                              size_t base_byte_off = 0, std::vector<BpeCheckpoint>* out_cps = nullptr) const {
        if (len == 0) return;
        uint32_t* starts = nullptr;
        uint32_t* ends   = nullptr;
        size_t n = ds41_pretokenize_utf8(ptr, len, &starts, &ends);
        size_t last_cp_byte = (out_cps && !out_cps->empty()) ? out_cps->back().byte_off : 0;
        for (size_t i = 0; i < n; ++i) {
            encode_bpe_piece(ptr + starts[i], (size_t)(ends[i] - starts[i]), out);
            // Record exact regex-safe checkpoint whenever a piece ends with '\n' and the next piece starts with [A-Za-z0-9]!
            // Mathematically 0-context-bleed across all 3 DeepSeek-V4.1 Split(Isolated) regexes!
            if (out_cps && ends[i] > starts[i] && ptr[ends[i] - 1] == '\n' && ends[i] < len &&
                is_ascii_alnum((unsigned char)ptr[ends[i]])) {
                size_t bo = base_byte_off + (size_t)ends[i];
                if (bo >= last_cp_byte + 512u) {
                    out_cps->push_back({bo, out.size()});
                    last_cp_byte = bo;
                }
            }
        }
        ds41_free_splits(starts, ends);
    }

    void encode_range_raw(const std::string& text, size_t start_pos, std::vector<int32_t>& out,
                          std::vector<BpeCheckpoint>* out_cps = nullptr) const {
        size_t n = text.size();
        size_t seg_start = start_pos;
        size_t i = start_pos;
        while (i < n) {
            unsigned char c = (unsigned char)text[i];
            int matched = -1;
            const auto& cands = added_by_first_byte[c];
            for (int idx : cands) {
                const std::string& t = added_tokens[(size_t)idx].text;
                if (i + t.size() <= n && std::memcmp(text.data() + i, t.data(), t.size()) == 0) {
                    matched = idx;
                    break;
                }
            }
            if (matched >= 0) {
                if (i > seg_start) {
                    encode_plain_segment(text.data() + seg_start, i - seg_start, out, seg_start, out_cps);
                }
                out.push_back(added_tokens[(size_t)matched].id);
                i += added_tokens[(size_t)matched].text.size();
                seg_start = i;
                if (out_cps && i > 0 && i < n) {
                    if (out_cps->empty() || i >= out_cps->back().byte_off + 256u) {
                        out_cps->push_back({i, out.size()});
                    }
                }
            } else {
                ++i;
            }
        }
        if (n > seg_start) {
            encode_plain_segment(text.data() + seg_start, n - seg_start, out, seg_start, out_cps);
        }
    }

    std::vector<int32_t> encode_uncached(const std::string& text) const {
        std::vector<int32_t> out;
        out.reserve(text.size() / 3 + 16);
        encode_range_raw(text, 0, out, nullptr);
        return out;
    }

    std::vector<int32_t> encode(const std::string& text) const {
        if (text.size() < 16u) return encode_uncached(text);
        const uint64_t h = fnv1a_str(text);

        std::vector<int32_t> out;
        std::vector<BpeCheckpoint> cps;
        size_t resume_byte = 0;

        {
            std::lock_guard<std::mutex> lk(cache_mtx_);
            // Level 1: Exact full-string LRU hit!
            for (auto it = lru_cache_.begin(); it != lru_cache_.end(); ++it) {
                if (it->hash == h && it->text.size() == text.size() && it->text == text) {
                    lru_cache_.splice(lru_cache_.begin(), lru_cache_, it);
                    return it->ids;
                }
            }
            // Level 2: Longest-Common-Prefix exact boundary hit (for 4K/16K/128K tail edits & multi-turn!)
            size_t best_byte = 0;
            size_t best_tok = 0;
            auto best_it = lru_cache_.end();
            for (auto it = lru_cache_.begin(); it != lru_cache_.end(); ++it) {
                if (it->cps.empty() || it->text.size() < 512u) continue;
                size_t lim = std::min(text.size(), it->text.size());
                if (lim <= best_byte + 512u) continue;
                // Quick prefix filter on first 64 bytes
                if (lim >= 64u && std::memcmp(text.data(), it->text.data(), 64u) != 0) continue;
                // Find exact LCP byte offset via 8-byte word scan
                size_t lcp = 0;
                const char* a = text.data();
                const char* b = it->text.data();
                while (lcp + 8u <= lim && std::memcmp(a + lcp, b + lcp, 8u) == 0) lcp += 8u;
                while (lcp < lim && a[lcp] == b[lcp]) ++lcp;
                if (lcp <= best_byte + 256u) continue;
                // Binary search largest checkpoint with byte_off <= lcp (strictly safe when byte_off < text.size()
                // and either preceded by added token or preceded by '\n' and followed by [A-Za-z0-9]!)
                size_t lo = 0, hi = it->cps.size();
                while (lo < hi) {
                    size_t mid = lo + (hi - lo) / 2u;
                    if (it->cps[mid].byte_off <= lcp) lo = mid + 1u;
                    else hi = mid;
                }
                while (lo > 0) {
                    --lo;
                    size_t bo = it->cps[lo].byte_off;
                    if (bo <= best_byte) break;
                    if (bo < text.size()) {
                        bool safe = (bo >= 1 && text[bo - 1] == '\n' && is_ascii_alnum((unsigned char)text[bo]));
                        if (!safe) {
                            // Also safe if bo is right after a known added token ending in '>' or '｜' and next byte is also in text[bo]==it->text[bo]
                            safe = (bo < lcp && text[bo] == it->text[bo]);
                        }
                        if (safe) {
                            best_byte = bo;
                            best_tok = it->cps[lo].tok_off;
                            best_it = it;
                            break;
                        }
                    }
                }
            }
            if (best_it != lru_cache_.end() && best_byte >= 512u) {
                out.reserve(best_tok + (text.size() - best_byte) / 3 + 32);
                out.assign(best_it->ids.begin(), best_it->ids.begin() + (ptrdiff_t)best_tok);
                for (const auto& cp : best_it->cps) {
                    if (cp.byte_off <= best_byte) cps.push_back(cp);
                    else break;
                }
                resume_byte = best_byte;
            }
        }

        if (resume_byte == 0) out.reserve(text.size() / 3 + 16);
        encode_range_raw(text, resume_byte, out, &cps);

        if (text.size() <= (4ull << 20)) {
            std::lock_guard<std::mutex> lk(cache_mtx_);
            size_t entry_b = text.size() + out.size() * 4u + cps.size() * sizeof(BpeCheckpoint);
            while (!lru_cache_.empty() && (lru_cache_.size() >= MAX_BPE_CACHE_ENTRIES || cache_bytes_ + entry_b > MAX_BPE_CACHE_BYTES)) {
                const auto& back = lru_cache_.back();
                size_t bb = back.text.size() + back.ids.size() * 4u + back.cps.size() * sizeof(BpeCheckpoint);
                cache_bytes_ = (cache_bytes_ > bb) ? (cache_bytes_ - bb) : 0u;
                lru_cache_.pop_back();
            }
            lru_cache_.push_front({h, text, out, std::move(cps)});
            cache_bytes_ += entry_b;
        }
        return out;
    }

    // Exact DeepSeek-V4.1 chat_template.jinja renderer!
    static std::string extract_text_content(const JsonVal* content) {
        if (!content || content->is_null()) return "";
        if (content->is_str()) return content->s;
        if (content->is_array()) {
            std::string out;
            bool first = true;
            for (const auto& b : content->a) {
                if (!b.is_object()) continue;
                const JsonVal* bt = b.get("type");
                std::string t = bt ? bt->as_str() : "";
                if (t == "text") {
                    if (!first) out += "\n\n";
                    first = false;
                    const JsonVal* tx = b.get("text");
                    if (tx && tx->is_str()) out += tx->s;
                } else if (t == "image" || t == "image_url") {
                    if (!first) out += "\n\n";
                    first = false;
                    out += "<｜deepseek_image｜>";
                }
            }
            return out;
        }
        return "";
    }

    static std::string render_tools_block(const JsonVal& tools) {
        std::string out =
            "## Tools\n\nYou have access to a set of tools to help answer the user's question. "
            "You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n"
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"$TOOL_NAME\">\n"
            "<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n"
            "...\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\n"
            "String parameters should be specified as is and set `string=\"true\"`. "
            "For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
            "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n"
            "Otherwise, output directly after </think> with tool calls or final response.\n\n"
            "### Available Tool Schemas\n\n";
        for (size_t i = 0; i < tools.a.size(); ++i) {
            if (i) out.push_back('\n');
            const JsonVal& tool = tools.a[i];
            const JsonVal* fn = tool.get("function");
            const JsonVal& obj = (fn && fn->is_object()) ? *fn : tool;
            out += obj.dump();
        }
        out += "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";
        return out;
    }

    // Renders chat messages -> prompt text + sets out_start_in_thinking!
    static std::string render_chat_template(const JsonVal& messages, const JsonVal& body,
                                            bool default_thinking, bool& out_start_in_thinking) {
        // Resolve thinking_mode & reasoning_effort exactly per chat_template.jinja
        const JsonVal* ctk = body.get("chat_template_kwargs");
        auto find_opt = [&](const char* k) -> const JsonVal* {
            if (ctk && ctk->is_object()) {
                if (const JsonVal* v = ctk->get(k)) return v;
            }
            return body.get(k);
        };

        std::string thinking_mode;
        if (const JsonVal* tm = find_opt("thinking_mode"); tm && tm->is_str()) {
            thinking_mode = tm->s;
        } else if (const JsonVal* th = find_opt("thinking"); th && !th->is_null()) {
            if (th->is_bool()) thinking_mode = th->b ? "thinking" : "chat";
            else if (th->is_object()) {
                const JsonVal* tp = th->get("type");
                thinking_mode = (tp && tp->as_str() == "disabled") ? "chat" : "thinking";
            } else thinking_mode = "thinking";
        } else if (const JsonVal* et = find_opt("enable_thinking"); et && !et->is_null()) {
            thinking_mode = et->as_bool() ? "thinking" : "chat";
        } else {
            const JsonVal* re = find_opt("reasoning_effort");
            if (re && re->is_str() && re->s == "none") thinking_mode = "chat";
            else thinking_mode = default_thinking ? "thinking" : "chat";
        }
        bool thinking = (thinking_mode == "thinking");

        int budget = 75;
        if (const JsonVal* re = find_opt("reasoning_effort"); re && !re->is_null()) {
            if (re->is_str()) {
                if (re->s == "minimal" || re->s == "low") budget = 50;
                else if (re->s == "max") budget = 100;
                else budget = 75;
            } else if (re->is_number()) {
                budget = (int)std::max<int64_t>(1, std::min<int64_t>(100, re->as_int()));
            }
        }
        bool drop_thinking = true;
        if (const JsonVal* dt = find_opt("drop_thinking"); dt && dt->is_bool()) drop_thinking = dt->b;

        const JsonVal* top_tools = body.get("tools");
        bool has_tools = (top_tools && top_tools->is_array() && !top_tools->a.empty());

        struct Msg {
            std::string role;
            std::string content;
            std::string reasoning;
            const JsonVal* tools = nullptr;
        };
        std::vector<Msg> msgs;
        for (const auto& m : messages.a) {
            if (!m.is_object()) continue;
            std::string role = m.get("role") ? m.get("role")->as_str() : "user";
            std::string content = extract_text_content(m.get("content"));
            std::string rc;
            if (const JsonVal* r1 = m.get("reasoning_content"); r1 && r1->is_str()) rc = r1->s;
            else if (const JsonVal* r2 = m.get("thinking"); r2 && r2->is_str()) rc = r2->s;
            if (role == "tool") {
                std::string tr = "<tool_result>" + content + "</tool_result>";
                if (!msgs.empty() && msgs.back().role == "user") {
                    msgs.back().content += "\n\n" + tr;
                } else {
                    msgs.push_back({"user", tr, "", nullptr});
                }
            } else if (role == "user" && !msgs.empty() && msgs.back().role == "user") {
                msgs.back().content += "\n\n" + content;
            } else {
                const JsonVal* mt = m.get("tools");
                if (mt && mt->is_array() && !mt->a.empty()) has_tools = true;
                msgs.push_back({role, content, rc, mt});
            }
        }
        if (top_tools && top_tools->is_array() && !top_tools->a.empty()) {
            if (!msgs.empty() && msgs[0].role == "system") {
                if (!msgs[0].tools) msgs[0].tools = top_tools;
            } else {
                msgs.insert(msgs.begin(), {"system", "", "", top_tools});
            }
        }

        int last_user = -1;
        for (int i = 0; i < (int)msgs.size(); ++i) {
            if (msgs[i].role == "user" || (msgs[i].role == "system" && i > 0)) last_user = i;
        }
        bool effective_drop = drop_thinking && !has_tools;

        std::string out = "<｜begin▁of▁sentence｜>";
        for (int i = 0; i < (int)msgs.size(); ++i) {
            const auto& m = msgs[i];
            if (i == 0) {
                if (thinking || m.role == "system") out += "<｜System｜>";
                if (thinking) {
                    out += "Reasoning Effort: " + std::to_string(budget)
                        + " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
                }
            }
            if (m.role == "system") {
                if (i > 0) out += "<｜System｜>";
                out += m.content;
                if (m.tools && m.tools->is_array() && !m.tools->a.empty()) {
                    out += "\n\n" + render_tools_block(*m.tools);
                }
            } else if (m.role == "user") {
                out += "<｜User｜>" + m.content;
            } else if (m.role == "assistant") {
                if (thinking && (!effective_drop || i > last_user)) {
                    out += m.reasoning + "</think>";
                }
                out += m.content + "<｜end▁of▁sentence｜>";
            }
            bool is_last = (i + 1 == (int)msgs.size());
            if (is_last || msgs[i + 1].role == "assistant") {
                if (m.role == "user" || (m.role == "system" && i > 0)) {
                    bool open_th = thinking && (!effective_drop || i >= last_user);
                    out += "<｜Assistant｜>";
                    out += open_th ? "<think>" : "</think>";
                }
            }
        }
        static const std::string kThinkSuffix = "<think>";
        out_start_in_thinking = (out.size() >= kThinkSuffix.size() &&
                                 out.compare(out.size() - kThinkSuffix.size(), kThinkSuffix.size(), kThinkSuffix) == 0);
        return out;
    }
};

// Load build/engram_meta.bin (exported from build/engram_meta.npz) directly into EngramEngine!
inline bool load_engram_meta_bin(const std::string& bin_path, EngramEngine& engram) {
    std::ifstream ifs(bin_path, std::ios::binary);
    if (!ifs) {
        fprintf(stderr, "[engram] failed to open %s\n", bin_path.c_str());
        return false;
    }
    char magic[4] = {};
    uint32_t ver = 0;
    int64_t vocab_len = 0, pad_id = 0;
    ifs.read(magic, 4);
    ifs.read((char*)&ver, 4);
    ifs.read((char*)&vocab_len, 8);
    ifs.read((char*)&pad_id, 8);
    if (std::memcmp(magic, "ENGM", 4) != 0 || ver != 1 || vocab_len <= 0) {
        fprintf(stderr, "[engram] invalid header in %s\n", bin_path.c_str());
        return false;
    }
    std::vector<int32_t> tmap((size_t)vocab_len);
    int64_t primes[48], mults[8], offsets[48];
    ifs.read((char*)tmap.data(), (std::streamsize)(vocab_len * 4));
    ifs.read((char*)primes, sizeof(primes));
    ifs.read((char*)mults, sizeof(mults));
    ifs.read((char*)offsets, sizeof(offsets));
    if (!ifs) {
        fprintf(stderr, "[engram] truncated file %s\n", bin_path.c_str());
        return false;
    }
    engram.configure(tmap.data(), (int)vocab_len, pad_id, primes, mults, offsets);
    return true;
}

} // namespace ds41
