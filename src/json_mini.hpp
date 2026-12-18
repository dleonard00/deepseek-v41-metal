#pragma once
// Minimal, fast, RFC-8259 compliant C++20 JSON parser & serializer (zero external dependencies).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace ds41 {

struct JsonVal {
    enum Type { Null, Bool, Int, Double, String, Array, Object };
    Type type = Null;
    bool b = false;
    int64_t i = 0;
    double d = 0.0;
    std::string s;
    std::vector<JsonVal> a;
    std::vector<std::pair<std::string, JsonVal>> o;

    static JsonVal make_null() { return JsonVal{}; }
    static JsonVal make_bool(bool v) { JsonVal j; j.type = Bool; j.b = v; return j; }
    static JsonVal make_int(int64_t v) { JsonVal j; j.type = Int; j.i = v; j.d = (double)v; return j; }
    static JsonVal make_double(double v) { JsonVal j; j.type = Double; j.d = v; j.i = (int64_t)v; return j; }
    static JsonVal make_str(std::string v) { JsonVal j; j.type = String; j.s = std::move(v); return j; }
    static JsonVal make_array() { JsonVal j; j.type = Array; return j; }
    static JsonVal make_object() { JsonVal j; j.type = Object; return j; }

    bool is_null()   const { return type == Null; }
    bool is_bool()   const { return type == Bool; }
    bool is_number() const { return type == Int || type == Double; }
    bool is_int()    const { return type == Int; }
    bool is_str()    const { return type == String; }
    bool is_array()  const { return type == Array; }
    bool is_object() const { return type == Object; }

    double as_double(double def = 0.0) const {
        if (type == Double) return d;
        if (type == Int) return (double)i;
        return def;
    }
    int64_t as_int(int64_t def = 0) const {
        if (type == Int) return i;
        if (type == Double) return (int64_t)d;
        return def;
    }
    bool as_bool(bool def = false) const {
        if (type == Bool) return b;
        return def;
    }
    const std::string& as_str() const {
        static const std::string empty;
        return (type == String) ? s : empty;
    }

    const JsonVal* get(const std::string& k) const {
        if (type != Object) return nullptr;
        for (const auto& kv : o) if (kv.first == k) return &kv.second;
        return nullptr;
    }
    JsonVal* get_mut(const std::string& k) {
        if (type != Object) return nullptr;
        for (auto& kv : o) if (kv.first == k) return &kv.second;
        return nullptr;
    }
    void set(const std::string& k, JsonVal v) {
        if (type != Object) type = Object;
        for (auto& kv : o) {
            if (kv.first == k) { kv.second = std::move(v); return; }
        }
        o.emplace_back(k, std::move(v));
    }
    void push(JsonVal v) {
        if (type != Array) type = Array;
        a.push_back(std::move(v));
    }

    static void append_escaped_str(std::string& out, const std::string& str) {
        out.push_back('"');
        for (unsigned char c : str) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                        out += buf;
                    } else {
                        out.push_back((char)c);
                    }
                    break;
            }
        }
        out.push_back('"');
    }

    void dump_to(std::string& out) const {
        switch (type) {
            case Null:   out += "null"; break;
            case Bool:   out += (b ? "true" : "false"); break;
            case Int: {
                char buf[32];
                snprintf(buf, sizeof(buf), "%lld", (long long)i);
                out += buf;
                break;
            }
            case Double: {
                if (!std::isfinite(d)) { out += "null"; break; }
                char buf[64];
                snprintf(buf, sizeof(buf), "%.10g", d);
                out += buf;
                break;
            }
            case String: append_escaped_str(out, s); break;
            case Array:
                out.push_back('[');
                for (size_t k = 0; k < a.size(); ++k) {
                    if (k) out.push_back(',');
                    a[k].dump_to(out);
                }
                out.push_back(']');
                break;
            case Object:
                out.push_back('{');
                for (size_t k = 0; k < o.size(); ++k) {
                    if (k) out.push_back(',');
                    append_escaped_str(out, o[k].first);
                    out.push_back(':');
                    o[k].second.dump_to(out);
                }
                out.push_back('}');
                break;
        }
    }

    std::string dump() const {
        std::string out;
        out.reserve(128);
        dump_to(out);
        return out;
    }
};

class JsonParser {
    const char* p;
    const char* end;
    JsonParser(const char* a, const char* b) : p(a), end(b) {}

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back((char)cp);
        } else if (cp <= 0x7FFu) {
            out.push_back((char)(0xC0u | (cp >> 6)));
            out.push_back((char)(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back((char)(0xE0u | (cp >> 12)));
            out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back((char)(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0x10FFFFu) {
            out.push_back((char)(0xF0u | (cp >> 18)));
            out.push_back((char)(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back((char)(0x80u | (cp & 0x3Fu)));
        }
    }

    bool parse_hex4(uint32_t& out) {
        if (end - p < 4) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = p[i];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
            else return false;
        }
        p += 4;
        out = v;
        return true;
    }

    bool parse_string(std::string& out) {
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end) {
            char c = *p++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= end) return false;
                char e = *p++;
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800u && cp <= 0xDBFFu && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                            p += 2;
                            uint32_t low = 0;
                            if (!parse_hex4(low)) return false;
                            if (low >= 0xDC00u && low <= 0xDFFFu) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_value(JsonVal& out) {
        skip_ws();
        if (p >= end) return false;
        char c = *p;
        if (c == '"') {
            out.type = JsonVal::String;
            return parse_string(out.s);
        }
        if (c == '{') {
            ++p;
            out.type = JsonVal::Object;
            skip_ws();
            if (p < end && *p == '}') { ++p; return true; }
            while (p < end) {
                skip_ws();
                std::string k;
                if (!parse_string(k)) return false;
                skip_ws();
                if (p >= end || *p != ':') return false;
                ++p;
                JsonVal v;
                if (!parse_value(v)) return false;
                out.o.emplace_back(std::move(k), std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            ++p;
            out.type = JsonVal::Array;
            skip_ws();
            if (p < end && *p == ']') { ++p; return true; }
            while (p < end) {
                JsonVal v;
                if (!parse_value(v)) return false;
                out.a.push_back(std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (c == 't' && end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            p += 4; out = JsonVal::make_bool(true); return true;
        }
        if (c == 'f' && end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            p += 5; out = JsonVal::make_bool(false); return true;
        }
        if (c == 'n' && end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            p += 4; out = JsonVal::make_null(); return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const char* st = p;
            bool is_float = false;
            if (*p == '-') ++p;
            while (p < end && *p >= '0' && *p <= '9') ++p;
            if (p < end && *p == '.') {
                is_float = true; ++p;
                while (p < end && *p >= '0' && *p <= '9') ++p;
            }
            if (p < end && (*p == 'e' || *p == 'E')) {
                is_float = true; ++p;
                if (p < end && (*p == '+' || *p == '-')) ++p;
                while (p < end && *p >= '0' && *p <= '9') ++p;
            }
            std::string num(st, p - st);
            if (is_float) {
                out = JsonVal::make_double(std::strtod(num.c_str(), nullptr));
            } else {
                out = JsonVal::make_int(std::strtoll(num.c_str(), nullptr, 10));
            }
            return true;
        }
        return false;
    }

public:
    static bool parse(const char* data, size_t len, JsonVal& out) {
        JsonParser jp{data, data + len};
        return jp.parse_value(out);
    }
    static bool parse(const std::string& s, JsonVal& out) {
        return parse(s.data(), s.size(), out);
    }
};

} // namespace ds41
