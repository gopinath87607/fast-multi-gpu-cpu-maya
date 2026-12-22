// engine/src/nemochonk/nc_engram.cpp - Native NemoSand cross-model Engram graft for strata-nemochonk.
//
// Reads the donor DeepSeek-V4.1 Engram tables straight from the original safetensors shards (F8_E4M3
// codes + F8_E8M0 scales) via read-only mmap, applying the same Q8_0 round-trip quantization the NemoSand
// GGUF sidecar used so the pre-trained M4-Sparse adapter sees identical row values. No 208.9 GB sidecar
// copy is needed. Also supports an explicit pre-quantized Q8_0 flat sidecar file.
#include "nc_engram.hpp"

#include "nc_kernels.cuh"
#include "nc_safetensors.hpp"
#include "nc_tekken.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::nemochonk {

namespace {

// ---------------------------------------------------------------------------
// Small numeric helpers
// ---------------------------------------------------------------------------
inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float v;
    std::memcpy(&v, &u, 4);
    return v;
}
inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}
inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t man  = h & 0x03FFu;
    uint32_t u;
    if (exp == 0) {
        if (man == 0) {
            u = sign;
        } else {
            // subnormal half -> normal float
            float v = std::ldexp((float)man, -24);
            if (sign) v = -v;
            float f = v;
            std::memcpy(&u, &f, 4);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (man << 13);
    } else {
        u = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float out;
    std::memcpy(&out, &u, 4);
    return out;
}
inline uint16_t f32_to_fp16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t man = u & 0x007FFFFFu;
    if (((u >> 23) & 0xFFu) == 0xFFu) {
        return (uint16_t)(sign | 0x7C00u | (man ? 0x0200u : 0u));
    }
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        man |= 0x00800000u;
        int shift = 14 - exp;
        uint32_t half_man = man >> shift;
        uint32_t rem = man & ((1u << shift) - 1u);
        uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half_man & 1u))) half_man++;
        return (uint16_t)(sign | half_man);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t half_man = man >> 13;
    uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_man & 1u))) {
        half_man++;
        if (half_man == 0x0400u) {
            half_man = 0;
            exp++;
            if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | half_man);
}
inline float e4m3_to_f32(uint8_t b) {
    float sign = (b & 0x80u) ? -1.0f : 1.0f;
    int exp = (b >> 3) & 0x0F;
    int man = b & 0x07;
    if (exp == 15 && man == 7) return 0.0f;  // NaN in F8_E4M3FN: treat as zero
    if (exp == 0) return sign * ((float)man / 8.0f) * (1.0f / 64.0f);
    return sign * (1.0f + (float)man / 8.0f) * std::ldexp(1.0f, exp - 7);
}
inline float ue8m0_to_f32(uint8_t b) {
    if (b == 0) return std::ldexp(1.0f, -127);
    if (b == 255) return 0.0f;
    uint32_t u = (uint32_t)b << 23;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// ---------------------------------------------------------------------------
// DeepSeek-V4.1 byte-level BPE tokenizer (port of the deepseek3 pre-tokenizer)
// ---------------------------------------------------------------------------
struct DeepSeekTokenizer {
    int vocab_size = 0;
    std::unordered_map<std::string, int> vocab;         // raw byte token -> id
    std::unordered_map<std::string, int> pair_rank;     // length-prefixed pair key -> rank

    static std::string pair_key(const std::string& a, const std::string& b) {
        std::string k;
        uint32_t la = (uint32_t)a.size(), lb = (uint32_t)b.size();
        k.resize(8 + a.size() + b.size());
        std::memcpy(k.data(), &la, 4);
        std::memcpy(k.data() + 4, &lb, 4);
        if (!a.empty()) std::memcpy(k.data() + 8, a.data(), a.size());
        if (!b.empty()) std::memcpy(k.data() + 8 + a.size(), b.data(), b.size());
        return k;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) out.push_back((char)cp);
        else if (cp <= 0x7FF) {
            out.push_back((char)(0xC0 | (cp >> 6)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back((char)(0xE0 | (cp >> 12)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            out.push_back((char)(0xF0 | (cp >> 18)));
            out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }

    static bool parse_json_string(const std::string& s, size_t& p, std::string& out) {
        if (p >= s.size() || s[p] != '"') return false;
        ++p;
        out.clear();
        while (p < s.size()) {
            char c = s[p++];
            if (c == '"') return true;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (p >= s.size()) return false;
            char e = s[p++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (p + 4 > s.size()) return false;
                    auto hex4 = [&](size_t q) -> uint32_t {
                        uint32_t v = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = s[q + (size_t)i];
                            v <<= 4;
                            if (h >= '0' && h <= '9') v |= (uint32_t)(h - '0');
                            else if (h >= 'a' && h <= 'f') v |= (uint32_t)(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') v |= (uint32_t)(h - 'A' + 10);
                        }
                        return v;
                    };
                    uint32_t cp = hex4(p);
                    p += 4;
                    if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= s.size() && s[p] == '\\' && s[p + 1] == 'u') {
                        uint32_t lo = hex4(p + 2);
                        if (lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                            p += 6;
                        }
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: out.push_back(e); break;
            }
        }
        return false;
    }

    static uint32_t next_cp(const std::string& s, size_t& p) {
        unsigned char c = (unsigned char)s[p];
        if (c < 0x80) { ++p; return c; }
        if ((c & 0xE0) == 0xC0 && p + 1 < s.size()) {
            uint32_t cp = ((uint32_t)(c & 0x1F) << 6) | ((unsigned char)s[p + 1] & 0x3F);
            p += 2;
            return cp;
        }
        if ((c & 0xF0) == 0xE0 && p + 2 < s.size()) {
            uint32_t cp = ((uint32_t)(c & 0x0F) << 12) |
                          ((uint32_t)((unsigned char)s[p + 1] & 0x3F) << 6) |
                          ((unsigned char)s[p + 2] & 0x3F);
            p += 3;
            return cp;
        }
        if ((c & 0xF8) == 0xF0 && p + 3 < s.size()) {
            uint32_t cp = ((uint32_t)(c & 0x07) << 18) |
                          ((uint32_t)((unsigned char)s[p + 1] & 0x3F) << 12) |
                          ((uint32_t)((unsigned char)s[p + 2] & 0x3F) << 6) |
                          ((unsigned char)s[p + 3] & 0x3F);
            p += 4;
            return cp;
        }
        ++p;
        return c;
    }

    // Byte-level alphabet: unicode codepoint -> raw byte. Build from the GPT-2 definition.
    static const std::unordered_map<uint32_t, uint8_t>& byte_level_reverse() {
        static const std::unordered_map<uint32_t, uint8_t> rev = [] {
            std::unordered_map<uint32_t, uint8_t> m;
            std::vector<int> bs, cs;
            for (int b = 0x21; b <= 0x7E; ++b) bs.push_back(b);
            for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
            for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
            cs = bs;
            int n = 0;
            for (int b = 0; b < 256; ++b) {
                if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
                    bs.push_back(b);
                    cs.push_back(256 + n);
                    ++n;
                }
            }
            for (size_t i = 0; i < bs.size(); ++i) m[(uint32_t)cs[i]] = (uint8_t)bs[i];
            return m;
        }();
        return rev;
    }

    static bool unicode_to_raw_bytes(const std::string& unicode_str, std::string& raw) {
        raw.clear();
        const auto& rev = byte_level_reverse();
        size_t p = 0;
        while (p < unicode_str.size()) {
            uint32_t cp = next_cp(unicode_str, p);
            auto it = rev.find(cp);
            if (it == rev.end()) return false;
            raw.push_back((char)it->second);
        }
        return true;
    }

    bool load(const std::string& tokenizer_dir, std::string& err) {
        namespace fs = std::filesystem;
        const std::string vocab_path = (fs::path(tokenizer_dir) / "vocab.json").string();
        const std::string merges_path = (fs::path(tokenizer_dir) / "merges.txt").string();
        std::ifstream vf(vocab_path, std::ios::binary);
        if (!vf) { err = "DeepSeek tokenizer: cannot open " + vocab_path; return false; }
        std::string vtxt((std::istreambuf_iterator<char>(vf)), std::istreambuf_iterator<char>());

        vocab.clear();
        vocab.reserve(140000);
        size_t p = 0;
        auto skip_ws = [&]() { while (p < vtxt.size() && (vtxt[p] == ' ' || vtxt[p] == '\n' || vtxt[p] == '\r' || vtxt[p] == '\t')) ++p; };
        skip_ws();
        if (p >= vtxt.size() || vtxt[p] != '{') { err = "DeepSeek tokenizer: bad vocab.json"; return false; }
        ++p;
        int max_id = -1;
        while (p < vtxt.size()) {
            skip_ws();
            if (p < vtxt.size() && vtxt[p] == '}') { ++p; break; }
            std::string key;
            if (!parse_json_string(vtxt, p, key)) { err = "DeepSeek tokenizer: bad key in vocab.json"; return false; }
            skip_ws();
            if (p >= vtxt.size() || vtxt[p] != ':') { err = "DeepSeek tokenizer: missing : in vocab.json"; return false; }
            ++p;
            skip_ws();
            size_t q = p;
            while (q < vtxt.size() && vtxt[q] >= '0' && vtxt[q] <= '9') ++q;
            if (q == p) { err = "DeepSeek tokenizer: bad id in vocab.json"; return false; }
            int id = std::stoi(vtxt.substr(p, q - p));
            p = q;
            std::string raw;
            if (!unicode_to_raw_bytes(key, raw)) {
                // Special/extra token not in the byte alphabet: skip (parse_special=false never emits it).
                skip_ws();
                if (p < vtxt.size() && vtxt[p] == ',') ++p;
                continue;
            }
            vocab.emplace(std::move(raw), id);
            if (id > max_id) max_id = id;
            skip_ws();
            if (p < vtxt.size() && vtxt[p] == ',') ++p;
        }
        vocab_size = max_id + 1;
        if (vocab.empty()) { err = "DeepSeek tokenizer: empty vocab"; return false; }

        std::ifstream mf(merges_path, std::ios::binary);
        if (!mf) { err = "DeepSeek tokenizer: cannot open " + merges_path; return false; }
        std::string line;
        int rank = 0;
        pair_rank.clear();
        pair_rank.reserve(140000);
        while (std::getline(mf, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line[0] == '#') continue;
            size_t sp = line.find(' ');
            if (sp == std::string::npos) continue;
            std::string left_u = line.substr(0, sp);
            std::string right_u = line.substr(sp + 1);
            std::string left, right;
            if (!unicode_to_raw_bytes(left_u, left) || !unicode_to_raw_bytes(right_u, right)) continue;
            pair_rank.emplace(pair_key(left, right), rank++);
        }
        return true;
    }

    // ---- Unicode category approximations for the DeepSeek3 pre-tokenizer ----
    static bool is_space(uint32_t c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f' ||
               c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
               c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
    }
    static bool is_ascii_letter(uint32_t c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
    static bool is_letter(uint32_t c) {
        if (is_ascii_letter(c)) return true;
        if (c >= 0x00C0 && c <= 0x02AF && c != 0x00D7 && c != 0x00F7) return true;
        if (c >= 0x0370 && c <= 0x052F) return true;
        if (c >= 0x0530 && c <= 0x06FF) return true;
        if (c >= 0x0900 && c <= 0x0DFF) return true;
        if (c >= 0x0E00 && c <= 0x0EFF) return true;
        if (c >= 0x10A0 && c <= 0x1FFF) return true;
        if (c >= 0x2C00 && c <= 0x2DFF) return true;
        if (c >= 0x3040 && c <= 0x30FF) return true;
        if (c >= 0x3400 && c <= 0x4DBF) return true;
        if (c >= 0x4E00 && c <= 0x9FFF) return true;
        if (c >= 0xA000 && c <= 0xA4CF) return true;
        if (c >= 0xAC00 && c <= 0xD7AF) return true;
        if (c >= 0xF900 && c <= 0xFAFF) return true;
        if (c >= 0xFF21 && c <= 0xFF3A) return true;
        if (c >= 0xFF41 && c <= 0xFF5A) return true;
        if (c >= 0x10000 && c <= 0x1EFFFF) return true;
        return false;
    }
    static bool is_mark(uint32_t c) {
        return (c >= 0x0300 && c <= 0x036F) || (c >= 0x0483 && c <= 0x0489) ||
               (c >= 0x0591 && c <= 0x05BD) || (c >= 0x0610 && c <= 0x061A) ||
               (c >= 0x064B && c <= 0x065F) || (c >= 0x0900 && c <= 0x0903) ||
               (c >= 0x093A && c <= 0x094F) || (c >= 0x0951 && c <= 0x0957) ||
               (c >= 0x1AB0 && c <= 0x1AFF) || (c >= 0x1DC0 && c <= 0x1DFF) ||
               (c >= 0x20D0 && c <= 0x20FF) || (c >= 0xFE00 && c <= 0xFE0F) ||
               (c >= 0xFE20 && c <= 0xFE2F) || (c >= 0x3099 && c <= 0x309A);
    }
    static bool is_number(uint32_t c) {
        if (c >= '0' && c <= '9') return true;
        if (c >= 0x0660 && c <= 0x0669) return true;
        if (c >= 0x06F0 && c <= 0x06F9) return true;
        if (c >= 0x0966 && c <= 0x096F) return true;
        if (c >= 0x09E6 && c <= 0x09EF) return true;
        if (c >= 0x0A66 && c <= 0x0A6F) return true;
        if (c >= 0x0AE6 && c <= 0x0AEF) return true;
        if (c >= 0x0BE6 && c <= 0x0BEF) return true;
        if (c >= 0x0C66 && c <= 0x0C6F) return true;
        if (c >= 0x0CE6 && c <= 0x0CEF) return true;
        if (c >= 0x0D66 && c <= 0x0D6F) return true;
        if (c >= 0x0E50 && c <= 0x0E59) return true;
        if (c >= 0x0ED0 && c <= 0x0ED9) return true;
        if (c >= 0x0F20 && c <= 0x0F29) return true;
        if (c >= 0x1040 && c <= 0x1049) return true;
        if (c >= 0x17E0 && c <= 0x17E9) return true;
        if (c >= 0x1810 && c <= 0x1819) return true;
        if (c >= 0xFF10 && c <= 0xFF19) return true;
        if (c >= 0x00B2 && c <= 0x00B3) return true;
        if (c == 0x00B9 || (c >= 0x00BC && c <= 0x00BE)) return true;
        if (c >= 0x2150 && c <= 0x2189) return true;
        if (c >= 0x2460 && c <= 0x24FF) return true;
        return false;
    }
    static bool is_ascii_punct(uint32_t c) {
        switch (c) {
            case '!': case '"': case '#': case '$': case '%': case '&': case '\'': case '(':
            case ')': case '*': case '+': case ',': case '-': case '.': case '/': case ':':
            case ';': case '<': case '=': case '>': case '?': case '@': case '[': case '\\':
            case ']': case '^': case '_': case '`': case '{': case '|': case '}': case '~':
                return true;
            default: return false;
        }
    }
    static bool is_punct_symbol(uint32_t c) {
        if (is_ascii_punct(c)) return true;
        if (c >= 0x00A1 && c <= 0x00BF && c != 0x00AA && c != 0x00B2 && c != 0x00B3 &&
            c != 0x00B5 && c != 0x00B9 && c != 0x00BA && c != 0x00BC && c != 0x00BD && c != 0x00BE) return true;
        if (c >= 0x2000 && c <= 0x206F && !is_space(c)) return true;
        if (c >= 0x2070 && c <= 0x2BFF && !is_letter(c) && !is_number(c) && !is_mark(c)) return true;
        if (c >= 0x3001 && c <= 0x303F) return true;
        if (c >= 0xFE30 && c <= 0xFE6F) return true;
        if (c >= 0xFF01 && c <= 0xFF0F) return true;
        if (c >= 0xFF1A && c <= 0xFF20) return true;
        if (c >= 0xFF3B && c <= 0xFF40) return true;
        if (c >= 0xFF5B && c <= 0xFF65) return true;
        if (c >= 0x1F000 && c <= 0x1FAFF) return true;
        return false;
    }
    static bool is_cjk(uint32_t c) {
        return (c >= 0x4E00 && c <= 0x9FA5) || (c >= 0x3040 && c <= 0x309F) || (c >= 0x30A0 && c <= 0x30FF);
    }
    static bool is_ws_or_not_eps(uint32_t c) { return c != '\r' && c != '\n' && !is_letter(c) && !is_punct_symbol(c); }

    struct Cp { uint32_t cp; size_t start, end; };
    static std::vector<Cp> decode_cps(const std::string& text) {
        std::vector<Cp> out;
        size_t p = 0;
        while (p < text.size()) {
            size_t s = p;
            uint32_t cp = next_cp(text, p);
            out.push_back({cp, s, p});
        }
        return out;
    }

    template <typename Fn>
    static std::vector<std::string> isolated_split(const std::vector<std::string>& input,
                                                   const std::string& text, Fn&& match_len) {
        std::vector<std::string> out;
        for (const auto& piece : input) {
            auto cps = decode_cps(piece);
            std::string raw = piece;
            size_t pending_start = 0; // byte offset in piece
            size_t i = 0;
            while (i < cps.size()) {
                int ml = match_len(cps, i);
                if (ml > 0) {
                    size_t ms = cps[(size_t)i].start;
                    size_t me = cps[(size_t)(i + (size_t)ml - 1)].end;
                    if (ms > pending_start) out.push_back(raw.substr(pending_start, ms - pending_start));
                    out.push_back(raw.substr(ms, me - ms));
                    pending_start = me;
                    i += (size_t)ml;
                } else {
                    ++i;
                }
            }
            if (pending_start < raw.size()) out.push_back(raw.substr(pending_start));
        }
        return out;
    }

    static bool ascii_letter(char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }

    std::vector<std::string> pre_tokenize(const std::string& text) const {
        std::vector<std::string> pieces{text};
        // Stage 1: \p{N}{1,3}
        pieces = isolated_split(pieces, text, [&](const std::vector<Cp>& cps, size_t i) -> int {
            if (!is_number(cps[i].cp)) return 0;
            int n = 1;
            while (n < 3 && i + (size_t)n < cps.size() && is_number(cps[i + (size_t)n].cp)) ++n;
            return n;
        });
        // Stage 2: [\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+
        pieces = isolated_split(pieces, text, [&](const std::vector<Cp>& cps, size_t i) -> int {
            if (!is_cjk(cps[i].cp)) return 0;
            int n = 1;
            while (i + (size_t)n < cps.size() && is_cjk(cps[i + (size_t)n].cp)) ++n;
            return n;
        });
        // Stage 3: word/punctuation/whitespace pattern (Isolated finditer semantics).
        std::vector<std::string> out;
        for (const auto& piece : pieces) {
            auto cps = decode_cps(piece);
            const size_t n = cps.size();
            // Match length in codepoints at i (0 = no match).
            auto match_at = [&](size_t i) -> size_t {
                const uint32_t c0 = cps[i].cp;
                // a) [punct][A-Za-z]+
                if (is_ascii_punct(c0)) {
                    size_t j = i + 1;
                    size_t st = j;
                    while (j < n && ascii_letter((char)cps[j].cp)) ++j;
                    if (j > st) return j - i;
                }
                // b) [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
                {
                    size_t j = i;
                    if (is_ws_or_not_eps(cps[j].cp) && j + 1 < n &&
                        (is_letter(cps[j + 1].cp) || is_mark(cps[j + 1].cp))) {
                        ++j;
                    }
                    size_t st = j;
                    while (j < n && (is_letter(cps[j].cp) || is_mark(cps[j].cp))) ++j;
                    if (j > st) return j - i;
                }
                // c) ' ?'[\p{P}\p{S}]+[\r\n]*
                {
                    size_t j = i;
                    if (cps[j].cp == ' ' && j + 1 < n && is_punct_symbol(cps[j + 1].cp)) ++j;
                    if (j < n && is_punct_symbol(cps[j].cp)) {
                        while (j < n && is_punct_symbol(cps[j].cp)) ++j;
                        while (j < n && (cps[j].cp == '\r' || cps[j].cp == '\n')) ++j;
                        return j - i;
                    }
                }
                // d) \s*[\r\n]+
                if (is_space(c0)) {
                    size_t j = i, last_nl_end = 0;
                    bool has_nl = false;
                    while (j < n && is_space(cps[j].cp)) {
                        if (cps[j].cp == '\r' || cps[j].cp == '\n') { last_nl_end = j + 1; has_nl = true; }
                        ++j;
                    }
                    if (has_nl) return last_nl_end - i;
                }
                // e) \s+(?!\S)
                if (is_space(c0)) {
                    size_t j = i;
                    while (j < n && is_space(cps[j].cp)) ++j;
                    if (j == n) return j - i;              // end of piece: all whitespace
                    if (j - i >= 2) return (j - i) - 1;    // backtrack one whitespace before a non-space
                }
                // f) \s+
                if (is_space(c0)) {
                    size_t j = i;
                    while (j < n && is_space(cps[j].cp)) ++j;
                    return j - i;
                }
                return 0;
            };
            size_t i = 0;
            size_t pending_start = 0;
            while (i < n) {
                size_t ml = match_at(i);
                if (ml > 0) {
                    size_t ms = cps[i].start;
                    size_t me = cps[i + ml - 1].end;
                    if (ms > pending_start) out.push_back(piece.substr(pending_start, ms - pending_start));
                    out.push_back(piece.substr(ms, me - ms));
                    pending_start = me;
                    i += ml;
                } else {
                    ++i;
                }
            }
            if (pending_start < piece.size()) out.push_back(piece.substr(pending_start));
        }
        return out;
    }

    std::vector<int> bpe_piece(const std::string& raw) const {
        std::vector<std::string> parts;
        parts.reserve(raw.size());
        for (unsigned char b : raw) parts.emplace_back(1, (char)b);
        while (parts.size() > 1) {
            int best = -1, best_rank = INT32_MAX;
            std::string best_l, best_r;
            for (size_t i = 0; i + 1 < parts.size(); ++i) {
                auto it = pair_rank.find(pair_key(parts[i], parts[i + 1]));
                if (it != pair_rank.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best = (int)i;
                    best_l = parts[i];
                    best_r = parts[i + 1];
                }
            }
            if (best < 0) break;
            parts[(size_t)best] = best_l + best_r;
            parts.erase(parts.begin() + best + 1);
        }
        std::vector<int> ids;
        ids.reserve(parts.size());
        for (const auto& t : parts) {
            auto it = vocab.find(t);
            if (it == vocab.end()) return {};
            ids.push_back(it->second);
        }
        return ids;
    }

    bool encode(const std::string& text, std::vector<int>& ids) const {
        ids.clear();
        if (text.empty()) return true;
        for (const auto& piece : pre_tokenize(text)) {
            if (piece.empty()) continue;
            auto got = bpe_piece(piece);
            if (got.empty() && !piece.empty()) return false;
            ids.insert(ids.end(), got.begin(), got.end());
        }
        return true;
    }
};

// ---------------------------------------------------------------------------
// Tiny JSON / binary metadata helpers
// ---------------------------------------------------------------------------
bool find_key_pos(const std::string& s, const std::string& key, size_t& out) {
    std::string pat = "\"" + key + "\"";
    size_t p = s.find(pat);
    if (p == std::string::npos) return false;
    p = s.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    out = p + 1;
    return true;
}
bool json_u64_field(const std::string& s, const std::string& key, uint64_t& out) {
    size_t p = 0;
    if (!find_key_pos(s, key, p)) return false;
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
    char* end = nullptr;
    unsigned long long v = std::strtoull(s.c_str() + p, &end, 10);
    if (end == s.c_str() + p) return false;
    out = (uint64_t)v;
    return true;
}
bool json_int_array(const std::string& s, const std::string& key, std::vector<uint64_t>& out) {
    size_t p = 0;
    if (!find_key_pos(s, key, p)) return false;
    p = s.find('[', p);
    if (p == std::string::npos) return false;
    size_t e = s.find(']', p);
    if (e == std::string::npos) return false;
    out.clear();
    size_t c = p + 1;
    while (c < e) {
        while (c < e && (s[c] == ' ' || s[c] == '\n' || s[c] == '\r' || s[c] == '\t' || s[c] == ',' || s[c] == '"')) ++c;
        if (c >= e) break;
        size_t q = c;
        while (q < e && s[q] >= '0' && s[q] <= '9') ++q;
        if (q == c) { ++c; continue; }
        out.push_back(std::strtoull(s.substr(c, q - c).c_str(), nullptr, 10));
        c = q;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Engram metadata (NemoSand meta JSON or DeepSeek pack engram.bin)
// ---------------------------------------------------------------------------
struct EngramMeta {
    int n_layers = 2;
    int ngram = 4;
    int heads = 8;
    int head_dim = 256;
    int vocab = 129280;
    int pad_id = 2;
    int pad_mapped = 2;
    int cols = 24;
    std::vector<int> ds_layer_ids = {1, 14};
    std::vector<int32_t> token_map;        // DS token id -> compressed canonical id
    std::vector<uint64_t> mult;            // [n_layers][ngram]
    std::vector<uint64_t> primes;          // [n_layers][cols]
    std::vector<uint64_t> offsets;         // [n_layers][cols] local per-layer offsets
    std::vector<uint64_t> layer_base;      // [n_layers] base row in concatenated Q8 sidecar
};

bool load_meta_json(const std::string& path, EngramMeta& m, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "engram: cannot open " + path; return false; }
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    uint64_t v = 0;
    if (!json_u64_field(s, "ngram_size", v)) { err = "engram meta: missing ngram_size"; return false; }
    m.ngram = (int)v;
    if (!json_u64_field(s, "heads_per_ngram", v)) { err = "engram meta: missing heads_per_ngram"; return false; }
    m.heads = (int)v;
    if (!json_u64_field(s, "ple_head_dim", v)) { err = "engram meta: missing ple_head_dim"; return false; }
    m.head_dim = (int)v;
    if (!json_u64_field(s, "token_map_size", v)) { err = "engram meta: missing token_map_size"; return false; }
    m.vocab = (int)v;
    if (json_u64_field(s, "engram_pad_token_id", v)) m.pad_id = (int)v;
    if (json_u64_field(s, "engram_pad_mapped_id", v)) m.pad_mapped = (int)v;
    m.cols = (m.ngram - 1) * m.heads;

    std::vector<uint64_t> pl;
    if (json_int_array(s, "ple_layers", pl) && !pl.empty()) {
        m.ds_layer_ids.clear();
        for (uint64_t x : pl) m.ds_layer_ids.push_back((int)x);
    }
    m.n_layers = (int)m.ds_layer_ids.size();
    if (m.n_layers <= 0) { err = "engram meta: no ple_layers"; return false; }

    std::vector<uint64_t> mult;
    if (!json_int_array(s, "layer_multipliers_u64", mult)) {
        if (!json_int_array(s, "layer_multipliers", mult)) {
            err = "engram meta: missing layer_multipliers";
            return false;
        }
    }
    if ((int)mult.size() != m.n_layers * m.ngram) {
        err = "engram meta: multiplier count mismatch";
        return false;
    }
    m.mult = mult;

    std::vector<uint64_t> primes, offs;
    if (!json_int_array(s, "head_vocab_sizes", primes) ||
        !json_int_array(s, "head_offsets", offs)) {
        err = "engram meta: missing head tables";
        return false;
    }
    if ((int)primes.size() != m.n_layers * m.cols || (int)offs.size() != m.n_layers * m.cols) {
        err = "engram meta: head table size mismatch";
        return false;
    }
    // Meta offsets are global (layer 2 starts after layer 1's rows); normalize to local per-layer offsets
    // matching the separate per-layer safetensors tensors.
    m.primes = primes;
    m.offsets.assign(offs.size(), 0);
    m.layer_base.assign((size_t)m.n_layers, 0);
    for (int l = 0; l < m.n_layers; ++l) {
        const uint64_t base = offs[(size_t)l * (size_t)m.cols];
        m.layer_base[(size_t)l] = base;
        for (int c = 0; c < m.cols; ++c) {
            const size_t idx = (size_t)l * (size_t)m.cols + (size_t)c;
            if (offs[idx] < base) { err = "engram meta: bad layer offsets"; return false; }
            m.offsets[idx] = offs[idx] - base;
        }
    }
    return true;
}

bool load_engram_bin_meta(const std::string& path, EngramMeta& m, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "engram.bin: cannot open " + path; return false; }
    char magic[4];
    int32_t hdr[6];
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(hdr), 24);
    if (!f || std::memcmp(magic, "DSE1", 4) != 0) { err = "engram.bin: bad magic"; return false; }
    m.vocab = hdr[0];
    m.n_layers = hdr[1];
    m.ngram = hdr[2];
    m.heads = hdr[3];
    m.head_dim = hdr[4];
    m.pad_id = hdr[5];
    m.cols = (m.ngram - 1) * m.heads;
    m.ds_layer_ids.clear();
    for (int l = 0; l < m.n_layers; ++l) m.ds_layer_ids.push_back(l == 0 ? 1 : 14);
    m.token_map.resize((size_t)m.vocab);
    f.read(reinterpret_cast<char*>(m.token_map.data()), (std::streamsize)m.vocab * 4);
    m.mult.resize((size_t)m.n_layers * (size_t)m.ngram);
    m.primes.resize((size_t)m.n_layers * (size_t)m.cols);
    m.offsets.resize((size_t)m.n_layers * (size_t)m.cols);
    f.read(reinterpret_cast<char*>(m.mult.data()), (std::streamsize)m.mult.size() * 8);
    f.read(reinterpret_cast<char*>(m.primes.data()), (std::streamsize)m.primes.size() * 8);
    f.read(reinterpret_cast<char*>(m.offsets.data()), (std::streamsize)m.offsets.size() * 8);
    if (!f) { err = "engram.bin: truncated"; return false; }
    m.layer_base.assign((size_t)m.n_layers, 0);
    m.pad_mapped = (m.pad_id >= 0 && m.pad_id < (int)m.token_map.size()) ? m.token_map[(size_t)m.pad_id] : 2;
    return true;
}

// ---------------------------------------------------------------------------
// Engram table reader (original safetensors FP8 mmap or Q8_0 sidecar)
// ---------------------------------------------------------------------------
struct EngramTable {
    struct LayerMap {
        const uint8_t* w_ptr = nullptr;
        const uint8_t* s_ptr = nullptr;
        size_t w_len = 0;
        size_t s_len = 0;
        uint64_t w_off = 0;
        uint64_t s_off = 0;
        uint64_t n_rows = 0;
        std::string dtype;
        int w_fd = -1;
        int s_fd = -1;
        bool mmap_w = false;
        bool mmap_s = false;
    };

    EngramMeta meta;
    bool use_q8_file = false;
    int q8_fd = -1;
    uint8_t* q8_mmap = nullptr;
    size_t q8_mmap_len = 0;
    uint64_t q8_data_offset = 0;
    uint64_t q8_num_rows = 0;
    std::vector<LayerMap> layers;
    std::vector<int> fds;
    std::vector<uint8_t*> mmaps;
    std::vector<size_t> mmap_lens;

    ~EngramTable() { close(); }
    EngramTable() = default;
    EngramTable(const EngramTable&) = delete;
    EngramTable& operator=(const EngramTable&) = delete;

    void close() {
#if !defined(_WIN32)
        for (size_t i = 0; i < mmaps.size(); ++i) {
            if (mmaps[i]) ::munmap(mmaps[i], mmap_lens[i]);
        }
#endif
        for (int fd : fds) {
#if !defined(_WIN32)
            if (fd >= 0) ::close(fd);
#endif
        }
        mmaps.clear();
        mmap_lens.clear();
        fds.clear();
        layers.clear();
        q8_mmap = nullptr;
        q8_fd = -1;
    }

    static bool map_ro(const std::string& path, int& fd, const uint8_t*& ptr, size_t& len, std::string& err) {
#if defined(_WIN32)
        (void)path; (void)fd; (void)ptr; (void)len;
        err = "engram: POSIX mmap required";
        return false;
#else
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) { err = "engram: cannot open " + path; return false; }
        struct stat sb{};
        if (::fstat(fd, &sb) != 0 || sb.st_size <= 0) {
            ::close(fd); fd = -1;
            err = "engram: cannot stat " + path;
            return false;
        }
        len = (size_t)sb.st_size;
        void* p = ::mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) {
            ::close(fd); fd = -1;
            err = "engram: mmap failed for " + path;
            return false;
        }
        ::madvise(p, len, MADV_RANDOM);
        ptr = static_cast<const uint8_t*>(p);
        return true;
#endif
    }

    bool open_q8(const std::string& path, uint64_t data_offset, uint64_t num_rows, std::string& err) {
        close();
        use_q8_file = true;
        q8_data_offset = data_offset;
        q8_num_rows = num_rows;
        const uint64_t row_bytes = (uint64_t)(meta.head_dim / 32) * 34ULL;
        int fd = -1;
        const uint8_t* p = nullptr;
        size_t len = 0;
        if (!map_ro(path, fd, p, len, err)) return false;
        if (data_offset > len || num_rows > (len - data_offset) / row_bytes) {
            ::munmap((void*)p, len);
            ::close(fd);
            err = "engram: Q8 sidecar truncated vs metadata";
            return false;
        }
        q8_fd = fd;
        q8_mmap = const_cast<uint8_t*>(p);
        q8_mmap_len = len;
        fds.push_back(fd);
        mmaps.push_back(q8_mmap);
        mmap_lens.push_back(len);
        return true;
    }

    bool open_safetensors(const std::string& ds_model_dir, std::string& err) {
        close();
        use_q8_file = false;
        SafetensorsDir st;
        if (!st.open(ds_model_dir, err)) return false;
        st.auto_dontneed = false;
        struct Want { std::string wname, sname; uint64_t n_rows; std::string dtype; uint64_t w_off, s_off, w_nb, s_nb; int w_shard, s_shard; };
        std::vector<Want> wants;
        uint64_t base = 0;
        for (int l = 0; l < meta.n_layers; ++l) {
            const int lid = meta.ds_layer_ids[(size_t)l];
            const std::string p = "layers." + std::to_string(lid) + ".engram.embed.";
            const TensorLoc* tw = st.find(p + "weight");
            const TensorLoc* ts = st.find(p + "scale");
            if (!tw || !ts) {
                err = "engram: missing " + p + "weight/scale in " + ds_model_dir;
                return false;
            }
            if (tw->shape.size() < 2 || tw->shape[1] != meta.head_dim) {
                err = "engram: unexpected " + p + "weight shape";
                return false;
            }
            const uint64_t n_rows = (uint64_t)tw->shape[0];
            Want w;
            w.wname = p + "weight";
            w.sname = p + "scale";
            w.n_rows = n_rows;
            w.dtype = tw->dtype;
            w.w_off = tw->abs_offset;
            w.w_nb = tw->nbytes;
            w.w_shard = tw->shard_idx;
            w.s_off = ts->abs_offset;
            w.s_nb = ts->nbytes;
            w.s_shard = ts->shard_idx;
            wants.push_back(w);
            meta.layer_base[(size_t)l] = base;
            base += n_rows;
        }
        // Open one mmap per unique shard path.
        std::unordered_map<int, const uint8_t*> shard_ptr;
        std::unordered_map<int, size_t> shard_len;
        for (size_t s = 0; s < st.shard_paths.size(); ++s) {
            bool used = false;
            for (const auto& w : wants) if (w.w_shard == (int)s || w.s_shard == (int)s) { used = true; break; }
            if (!used) continue;
            int fd = -1;
            const uint8_t* ptr = nullptr;
            size_t len = 0;
            if (!map_ro(st.shard_paths[s], fd, ptr, len, err)) return false;
            fds.push_back(fd);
            mmaps.push_back(const_cast<uint8_t*>(ptr));
            mmap_lens.push_back(len);
            shard_ptr[(int)s] = ptr;
            shard_len[(int)s] = len;
        }
        layers.resize(wants.size());
        for (size_t l = 0; l < wants.size(); ++l) {
            const auto& w = wants[l];
            LayerMap lm;
            lm.dtype = w.dtype;
            lm.n_rows = w.n_rows;
            lm.w_off = w.w_off;
            lm.s_off = w.s_off;
            lm.w_ptr = shard_ptr[w.w_shard];
            lm.s_ptr = shard_ptr[w.s_shard];
            lm.w_len = shard_len[w.w_shard];
            lm.s_len = shard_len[w.s_shard];
            if (!lm.w_ptr || !lm.s_ptr || lm.w_off + w.w_nb > lm.w_len || lm.s_off + w.s_nb > lm.s_len) {
                err = "engram: safetensors shard mmap bounds error";
                return false;
            }
            layers[l] = lm;
        }
        return true;
    }

    static void dequant_q8_row(const uint8_t* raw, float* out, int head_dim) {
        const int nb = head_dim / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = raw + b * 34;
            uint16_t h;
            std::memcpy(&h, p, 2);
            const float d = fp16_to_f32(h);
            const int8_t* qs = reinterpret_cast<const int8_t*>(p + 2);
            for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * (float)qs[j];
        }
    }

    static void dequant_fp8_row_q8_emulated(const uint8_t* wrow, const uint8_t* srow, float* out, int head_dim) {
        const int nb = head_dim / 32;
        for (int b = 0; b < nb; ++b) {
            float v[32];
            float amax = 0.0f;
            const float sc = ue8m0_to_f32(srow[b]);
            for (int j = 0; j < 32; ++j) {
                v[j] = e4m3_to_f32(wrow[b * 32 + j]) * sc;
                const float av = std::fabs(v[j]);
                if (av > amax) amax = av;
            }
            if (amax == 0.0f) {
                for (int j = 0; j < 32; ++j) out[b * 32 + j] = 0.0f;
                continue;
            }
            const float d = amax / 127.0f;
            const float id = 1.0f / d;
            const uint16_t dh = f32_to_fp16(d);
            const float dd = fp16_to_f32(dh);
            for (int j = 0; j < 32; ++j) {
                long q = std::lround((double)(v[j] * id));
                if (q < -127) q = -127;
                if (q > 127) q = 127;
                out[b * 32 + j] = (float)q * dd;
            }
        }
    }

    void collect_row_pages(int layer, uint64_t local_rid, int head_dim, std::vector<uintptr_t>& out) const {
        const uintptr_t page_mask = ~(uintptr_t)4095ULL;
        auto add_range = [&](const uint8_t* ptr, size_t n) {
            if (!ptr || n == 0) return;
            const uintptr_t a = ((uintptr_t)ptr) & page_mask;
            const uintptr_t b = ((uintptr_t)(ptr + n - 1)) & page_mask;
            out.push_back(a);
            if (b != a) out.push_back(b);
        };
        if (use_q8_file) {
            if (layer < 0 || layer >= meta.n_layers) return;
            const uint64_t global = meta.layer_base[(size_t)layer] + local_rid;
            if (global >= q8_num_rows) return;
            const size_t row_bytes = (size_t)(head_dim / 32) * 34u;
            add_range(q8_mmap + q8_data_offset + global * row_bytes, row_bytes);
            return;
        }
        if (layer < 0 || layer >= (int)layers.size()) return;
        const auto& lm = layers[(size_t)layer];
        if (local_rid >= lm.n_rows) return;
        if (lm.dtype == "F8_E4M3") {
            add_range(lm.w_ptr + lm.w_off + local_rid * (uint64_t)head_dim, (size_t)head_dim);
            add_range(lm.s_ptr + lm.s_off + local_rid * (uint64_t)(head_dim / 32), (size_t)(head_dim / 32));
        } else if (lm.dtype == "BF16" || lm.dtype == "F16") {
            add_range(lm.w_ptr + lm.w_off + local_rid * (uint64_t)head_dim * 2ULL, (size_t)head_dim * 2u);
        } else if (lm.dtype == "F32") {
            add_range(lm.w_ptr + lm.w_off + local_rid * (uint64_t)head_dim * 4ULL, (size_t)head_dim * 4u);
        }
    }

    bool read_row(int layer, uint64_t local_rid, float* out, int head_dim) const {
        if (layer < 0 || layer >= (int)layers.size() && !use_q8_file) return false;
        if (use_q8_file) {
            if (layer >= meta.n_layers) return false;
            const uint64_t global = meta.layer_base[(size_t)layer] + local_rid;
            if (global >= q8_num_rows) return false;
            const size_t row_bytes = (size_t)(head_dim / 32) * 34u;
            dequant_q8_row(q8_mmap + q8_data_offset + global * row_bytes, out, head_dim);
            return true;
        }
        const auto& lm = layers[(size_t)layer];
        if (local_rid >= lm.n_rows) return false;
        if (lm.dtype == "F8_E4M3") {
            const uint8_t* wrow = lm.w_ptr + lm.w_off + local_rid * (uint64_t)head_dim;
            const uint8_t* srow = lm.s_ptr + lm.s_off + local_rid * (uint64_t)(head_dim / 32);
            dequant_fp8_row_q8_emulated(wrow, srow, out, head_dim);
            return true;
        } else if (lm.dtype == "BF16" || lm.dtype == "F16") {
            const uint16_t* row = reinterpret_cast<const uint16_t*>(lm.w_ptr + lm.w_off + local_rid * (uint64_t)head_dim * 2ULL);
            for (int j = 0; j < head_dim; ++j) {
                out[j] = (lm.dtype == "BF16") ? bf16_to_f32(row[j]) : fp16_to_f32(row[j]);
            }
            return true;
        } else if (lm.dtype == "F32") {
            const float* row = reinterpret_cast<const float*>(lm.w_ptr + lm.w_off + local_rid * (uint64_t)head_dim * 4ULL);
            std::memcpy(out, row, (size_t)head_dim * 4);
            return true;
        }
        return false;
    }
};

// ---------------------------------------------------------------------------
// NemoSand hash / gating helpers
// ---------------------------------------------------------------------------
inline int32_t shuffle_bucket(int32_t rid, uint64_t offset, uint64_t prime, uint64_t seed, int slot, int col) {
    uint64_t r = (uint64_t)((uint32_t)rid - (uint32_t)offset);
    uint64_t x = r + 0x9e3779b97f4a7c15ULL * (seed * 64ULL + (uint64_t)slot * 24ULL + (uint64_t)col + 1ULL);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x = x ^ (x >> 31);
    return (int32_t)(offset + (x % prime));
}

inline bool is_turn_boundary(int tk) {
    return tk == 1 || tk == 2 || tk == 3 || tk == 4 || tk == 7 || tk == 8 || tk == 17 || tk == 18;
}

}  // namespace

// ---------------------------------------------------------------------------
// Environment / CLI config
// ---------------------------------------------------------------------------
NcEngramConfig nc_engram_config_from_env(const std::string& nc_model_dir,
                                         const std::string& opt_ds_dir,
                                         const std::string& opt_adapter_dir,
                                         const std::string& opt_tokenizer_dir,
                                         const std::string& opt_engram_file,
                                         const std::string& opt_tekken_json) {
    NcEngramConfig cfg;
    namespace fs = std::filesystem;
    auto env = [](const char* k) -> std::string {
        const char* v = std::getenv(k);
        return (v && v[0]) ? std::string(v) : std::string();
    };
    auto dir_exists = [](const std::string& p) -> bool {
        std::error_code ec;
        return !p.empty() && fs::is_directory(p, ec);
    };
    auto file_exists = [](const std::string& p) -> bool {
        std::error_code ec;
        return !p.empty() && fs::is_regular_file(p, ec);
    };

    const std::string env_auto = env("NEMOSAND_ENGRAM_AUTO");
    const std::string env_file = env("NEMOSAND_ENGRAM_FILE");
    const std::string env_ds = env("NEMOSAND_DS_DIR");
    const std::string env_adapter = env("NEMOSAND_ADAPTER_DIR");
    const std::string env_tok = env("NEMOSAND_DS_TOK_DIR");

    cfg.enabled = (!opt_ds_dir.empty() || !opt_adapter_dir.empty() || !opt_engram_file.empty() ||
                   (env_auto == "1") || !env_file.empty() || !env_ds.empty());

    // Adapter dir resolution
    cfg.adapter_dir = !opt_adapter_dir.empty() ? opt_adapter_dir : env_adapter;
    if (cfg.adapter_dir.empty()) {
        for (const std::string& cand : {
                 nc_model_dir + "/nemosand-m4-sparse-adapter-v0.1.0",
                 std::string("nemosand-m4-sparse-adapter-v0.1.0"),
                 std::string("adapters/nemosand-m4-sparse-adapter-v0.1.0"),
                 std::string("../nemosand-m4-sparse-adapter-v0.1.0")}) {
            if (dir_exists(cand)) { cfg.adapter_dir = cand; break; }
        }
    }
    // Donor model dir / file
    cfg.ds_model_dir = !opt_ds_dir.empty() ? opt_ds_dir : env_ds;
    cfg.engram_file = !opt_engram_file.empty() ? opt_engram_file : env_file;
    if (file_exists(cfg.engram_file) && cfg.ds_model_dir.empty()) {
        std::string p = cfg.engram_file;
        // optional env NEMOSAND_DS_DIR still preferred; leave ds_model_dir empty for table if Q8 file
    } else if (cfg.engram_file == cfg.ds_model_dir) {
        cfg.engram_file.clear();
    }
    if (cfg.ds_model_dir.empty() && !env_file.empty() && dir_exists(env_file)) {
        cfg.ds_model_dir = env_file;
        cfg.engram_file.clear();
    }
    if (cfg.ds_tokenizer_dir.empty()) {
        cfg.ds_tokenizer_dir = !opt_tokenizer_dir.empty() ? opt_tokenizer_dir : env_tok;
        if (cfg.ds_tokenizer_dir.empty() && !cfg.ds_model_dir.empty()) {
            const std::string cand = cfg.ds_model_dir + "/maya-ds4/tokenizer";
            if (dir_exists(cand)) cfg.ds_tokenizer_dir = cand;
            else cfg.ds_tokenizer_dir = cfg.ds_model_dir;
        }
    }
    // Adapter files
    cfg.meta_json = env("NEMOSAND_META_JSON");
    if (cfg.meta_json.empty() && !cfg.adapter_dir.empty()) cfg.meta_json = cfg.adapter_dir + "/ds41_engram_meta.json";
    cfg.token_map_bin = env("NEMOSAND_TOKEN_MAP");
    if (cfg.token_map_bin.empty() && !cfg.adapter_dir.empty()) cfg.token_map_bin = cfg.adapter_dir + "/ds41_token_map.bin";
    cfg.kv_bin[0] = env("NEMOSAND_KV_BIN");
    cfg.gate_bin[0] = env("NEMOSAND_GATE_BIN");
    if (cfg.kv_bin[0].empty() && !cfg.adapter_dir.empty()) cfg.kv_bin[0] = cfg.adapter_dir + "/adapter_m4mx_slot0_kv_f16.bin";
    if (cfg.gate_bin[0].empty() && !cfg.adapter_dir.empty()) cfg.gate_bin[0] = cfg.adapter_dir + "/adapter_m4mx_slot0_gate_f32.bin";
    cfg.kv_bin[1] = env("NEMOSAND_KV1_BIN");
    cfg.gate_bin[1] = env("NEMOSAND_GATE1_BIN");

    // Tuning env
    if (const char* v = std::getenv("NEMOSAND_WINDOW")) cfg.window_tokens = std::max(1, std::atoi(v));
    if (const char* v = std::getenv("NEMOSAND_ALPHA0")) cfg.alpha[0] = std::strtof(v, nullptr);
    if (const char* v = std::getenv("NEMOSAND_ALPHA1")) cfg.alpha[1] = std::strtof(v, nullptr);
    if (const char* v = std::getenv("NEMOSAND_TAU0")) cfg.tau[0] = std::max(0.0f, std::strtof(v, nullptr));
    if (const char* v = std::getenv("NEMOSAND_TAU1")) cfg.tau[1] = std::max(0.0f, std::strtof(v, nullptr));
    if (const char* v = std::getenv("NEMOSAND_SMOOTH_TEMP0")) cfg.smooth_temp[0] = std::max(0.0f, std::strtof(v, nullptr));
    if (const char* v = std::getenv("NEMOSAND_SMOOTH_TEMP1")) cfg.smooth_temp[1] = std::max(0.0f, std::strtof(v, nullptr));
    if (const char* v = std::getenv("NEMOSAND_SMASK")) {
        float a = 0, b = 0, c = 1;
        if (std::sscanf(v, "%f,%f,%f", &a, &b, &c) >= 1) {
            cfg.stream_mask[0] = a; cfg.stream_mask[1] = b; cfg.stream_mask[2] = c;
        }
    }
    if (const char* v = std::getenv("NEMOSAND_PREFILL_ONLY")) cfg.prefill_only = (std::strcmp(v, "1") == 0);
    if (const char* v = std::getenv("NEMOSAND_PHASE_ENABLE")) cfg.phase_enable = (std::strcmp(v, "1") == 0);
    if (const char* v = std::getenv("NEMOSAND_THINK_BRIDGE")) cfg.think_bridge_mode = std::max(0, std::min(2, std::atoi(v)));
    if (const char* v = std::getenv("NEMOSAND_ALPHA_THINK")) cfg.alpha_think = std::strtof(v, nullptr);
    if (const char* v = std::getenv("NEMOSAND_TAU_THINK")) cfg.tau_think = std::max(0.0f, std::strtof(v, nullptr));
    if (const char* v = std::getenv("NEMOSAND_ALPHA_ANS")) cfg.alpha_ans = std::strtof(v, nullptr);
    if (const char* v = std::getenv("NEMOSAND_TAU_ANS")) cfg.tau_ans = std::max(0.0f, std::strtof(v, nullptr));
    if (const char* v = std::getenv("NEMOSAND_SHUFFLE_HASH")) cfg.shuffled = (std::strcmp(v, "1") == 0);
    if (const char* v = std::getenv("NEMOSAND_SHUFFLE_SEED")) cfg.shuffle_seed = std::strtoull(v, nullptr, 10);
    if (const char* v = std::getenv("NEMOSAND_MODE")) {
        std::string s(v);
        if (s == "shuffled" || s == "SHUFFLED_HASH") cfg.shuffled = true;
    }
    cfg.tekken_json = !opt_tekken_json.empty() ? opt_tekken_json : env("NEMOSAND_TEKKEN_JSON");
    if (cfg.tekken_json.empty() && !nc_model_dir.empty()) {
        cfg.tekken_json = nc_model_dir + "/tekken.json";
        if (!fs::is_directory(nc_model_dir) || !file_exists(cfg.tekken_json)) {
            // GGUF path: try model file's directory
            std::error_code ec;
            if (fs::is_regular_file(nc_model_dir, ec)) {
                cfg.tekken_json = fs::path(nc_model_dir).parent_path().string() + "/tekken.json";
            }
        }
    }
    return cfg;
}

// ---------------------------------------------------------------------------
// NcEngram implementation
// ---------------------------------------------------------------------------
struct NcEngram::Impl {
    static constexpr int TILE = 64;

    struct SlotRt {
        bool enabled = false;
        bool loaded = false;
        int block = -1;
        int layer = 0;
        int dev_id = -1;

        uint8_t* d_w_kv = nullptr;        // F16 [12288, 6144]
        float* d_gate = nullptr;          // F32 [3, 3072]
        __nv_bfloat16* d_rows = nullptr;  // BF16 [TILE, 6144]
        float* d_kv = nullptr;            // F32 [TILE, 12288]
        __nv_bfloat16* d_scratch = nullptr; // F16 activation scratch [TILE, 6144]
        float* d_alpha = nullptr;
        float* d_tau = nullptr;
        float* d_smooth = nullptr;
        float* d_keep = nullptr;

        uint16_t* h_rows = nullptr;       // pinned BF16 [TILE, 6144]
        float* h_alpha = nullptr;
        float* h_tau = nullptr;
        float* h_smooth = nullptr;
        float* h_keep = nullptr;
        cudaEvent_t ev_copy = nullptr;
        bool ev_recorded = false;
    };

    NcEngramConfig cfg;
    EngramMeta meta;
    DeepSeekTokenizer ds_tok;
    TekkenTokenizer nc_tok;
    EngramTable table;
    SlotRt slots[2];

    // 128K-slot direct-mapped FP32 hot-row cache (128 MiB), shared across slots
    static constexpr uint32_t CACHE_BITS = 17;
    static constexpr uint32_t CACHE_SLOTS = 1u << CACHE_BITS;
    static constexpr uint32_t CACHE_HEAD_DIM = 256;
    std::vector<int64_t> cache_tags;
    std::vector<float> cache_vals;
    std::mutex mu;
    NcEngramStats st;

    int head_dim = 256;
    int n_cols = 24;
    int n_gram = 4;
    int n_heads = 8;
    int row_dim = 6144;
    int H = 3072;
    int R = 3;

    static inline uint32_t cache_slot(int64_t tag) {
        return ((uint32_t)((uint64_t)tag * 2654435761ULL)) >> (32 - CACHE_BITS);
    }

    void cleanup() {
        for (int e = 0; e < 2; ++e) {
            auto& s = slots[e];
            if (s.dev_id >= 0) cudaSetDevice(s.dev_id);
            if (s.ev_copy) { cudaEventDestroy(s.ev_copy); s.ev_copy = nullptr; }
            if (s.d_w_kv) cudaFree(s.d_w_kv);
            if (s.d_gate) cudaFree(s.d_gate);
            if (s.d_rows) cudaFree(s.d_rows);
            if (s.d_kv) cudaFree(s.d_kv);
            if (s.d_scratch) cudaFree(s.d_scratch);
            if (s.d_alpha) cudaFree(s.d_alpha);
            if (s.d_tau) cudaFree(s.d_tau);
            if (s.d_smooth) cudaFree(s.d_smooth);
            if (s.d_keep) cudaFree(s.d_keep);
            if (s.h_rows) cudaFreeHost(s.h_rows);
            if (s.h_alpha) cudaFreeHost(s.h_alpha);
            if (s.h_tau) cudaFreeHost(s.h_tau);
            if (s.h_smooth) cudaFreeHost(s.h_smooth);
            if (s.h_keep) cudaFreeHost(s.h_keep);
            s = SlotRt{};
        }
        table.close();
        cache_tags.clear();
        cache_vals.clear();
    }

    bool load_tokenizers(std::string& err) {
        if (cfg.ds_tokenizer_dir.empty()) { err = "engram: DeepSeek tokenizer dir not configured"; return false; }
        if (!ds_tok.load(cfg.ds_tokenizer_dir, err)) return false;
        if (cfg.tekken_json.empty()) { err = "engram: tekken.json path not configured"; return false; }
        if (!nc_tok.load(cfg.tekken_json, err)) return false;
        return true;
    }

    bool load_meta_and_map(std::string& err) {
        bool have_meta = false;
        if (!cfg.meta_json.empty() && std::filesystem::is_regular_file(cfg.meta_json)) {
            if (!load_meta_json(cfg.meta_json, meta, err)) return false;
            have_meta = true;
        } else if (!cfg.ds_model_dir.empty()) {
            const std::string eb = cfg.ds_model_dir + "/maya-ds4/engram.bin";
            if (std::filesystem::is_regular_file(eb)) {
                if (!load_engram_bin_meta(eb, meta, err)) return false;
                have_meta = true;
            }
        }
        if (!have_meta) {
            err = "engram: no metadata found (need adapter ds41_engram_meta.json or maya-ds4/engram.bin)";
            return false;
        }
        // Token map: prefer adapter token_map_bin, else meta loaded from engram.bin, else read from adapters.
        if (!cfg.token_map_bin.empty() && std::filesystem::is_regular_file(cfg.token_map_bin)) {
            std::ifstream f(cfg.token_map_bin, std::ios::binary | std::ios::ate);
            if (!f) { err = "engram: cannot open " + cfg.token_map_bin; return false; }
            const auto sz = (size_t)f.tellg();
            f.seekg(0);
            if (sz == (size_t)meta.vocab * 8u) {
                std::vector<int64_t> tmp((size_t)meta.vocab);
                f.read(reinterpret_cast<char*>(tmp.data()), (std::streamsize)sz);
                meta.token_map.resize((size_t)meta.vocab);
                for (int i = 0; i < meta.vocab; ++i) meta.token_map[(size_t)i] = (int32_t)tmp[(size_t)i];
            } else if (sz == (size_t)meta.vocab * 4u) {
                meta.token_map.resize((size_t)meta.vocab);
                f.read(reinterpret_cast<char*>(meta.token_map.data()), (std::streamsize)sz);
            } else {
                err = "engram: unexpected token_map size";
                return false;
            }
        }
        if ((int)meta.token_map.size() != meta.vocab && !cfg.ds_model_dir.empty()) {
            const std::string eb = cfg.ds_model_dir + "/maya-ds4/engram.bin";
            if (std::filesystem::is_regular_file(eb)) {
                EngramMeta tmp;
                std::string e2;
                if (load_engram_bin_meta(eb, tmp, e2)) meta.token_map = std::move(tmp.token_map);
            }
        }
        if ((int)meta.token_map.size() != meta.vocab) {
            err = "engram: token map missing or wrong size";
            return false;
        }
        if (meta.pad_mapped < 0 || meta.pad_mapped > 100000000) {
            meta.pad_mapped = (meta.pad_id >= 0 && meta.pad_id < (int)meta.token_map.size()) ? meta.token_map[(size_t)meta.pad_id] : 2;
        }
        head_dim = meta.head_dim;
        n_cols = meta.cols;
        n_gram = meta.ngram;
        n_heads = meta.heads;
        row_dim = n_cols * head_dim;
        if (head_dim != 256 || n_cols != 24 || n_gram != 4 || n_heads != 8 || meta.n_layers < 1) {
            err = "engram: unsupported donor metadata dimensions";
            return false;
        }
        return true;
    }

    bool load_table(std::string& err) {
        table.meta = meta;
        if (!cfg.engram_file.empty() && std::filesystem::is_regular_file(cfg.engram_file)) {
            // Q8_0 flat sidecar: data offset/num rows from meta JSON if present, else default NemoSand layout.
            uint64_t data_offset = 192;
            uint64_t num_rows = 0;
            for (int l = 0; l < meta.n_layers; ++l) num_rows += 0; // computed below
            if (!cfg.meta_json.empty() && std::filesystem::is_regular_file(cfg.meta_json)) {
                std::ifstream mf(cfg.meta_json, std::ios::binary);
                std::string txt((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
                uint64_t v = 0;
                if (json_u64_field(txt, "engram_data_offset", v)) data_offset = v;
                if (json_u64_field(txt, "engram_ne1", v)) num_rows = v;
            }
            if (num_rows == 0) {
                // infer from file size if needed (Q8_0 row bytes)
                const uint64_t rb = (uint64_t)(head_dim / 32) * 34ULL;
                std::error_code ec;
                auto sz = std::filesystem::file_size(cfg.engram_file, ec);
                if (!ec && sz > data_offset) num_rows = (sz - data_offset) / rb;
            }
            if (num_rows == 0) { err = "engram: cannot determine Q8 sidecar row count"; return false; }
            return table.open_q8(cfg.engram_file, data_offset, num_rows, err);
        }
        if (cfg.ds_model_dir.empty()) {
            err = "engram: no donor table path (set NEMOSAND_DS_DIR or NEMOSAND_ENGRAM_FILE)";
            return false;
        }
        return table.open_safetensors(cfg.ds_model_dir, err);
    }

    bool load_slot(int e, int dev_id, std::string& err) {
        auto& s = slots[e];
        s.block = cfg.block_index[e];
        s.layer = cfg.layer_index[e];
        s.dev_id = dev_id;
        if (s.block < 0 || s.layer < 0 || s.layer >= meta.n_layers) {
            err = "engram: invalid slot block/layer";
            return false;
        }
        const bool have_files = !cfg.kv_bin[e].empty() && !cfg.gate_bin[e].empty() &&
                                std::filesystem::is_regular_file(cfg.kv_bin[e]) &&
                                std::filesystem::is_regular_file(cfg.gate_bin[e]);
        if (!have_files) {
            if (e == 0) {
                err = "engram: slot 0 adapter files not found (expected " + cfg.kv_bin[0] + " and " + cfg.gate_bin[0] + ")";
                return false;
            }
            s.enabled = false;
            return true;
        }
        const size_t kv_bytes = (size_t)(R + 1) * (size_t)H * (size_t)row_dim * sizeof(uint16_t);
        const size_t gate_bytes = (size_t)R * (size_t)H * sizeof(float);
        std::ifstream kf(cfg.kv_bin[e], std::ios::binary | std::ios::ate);
        std::ifstream gf(cfg.gate_bin[e], std::ios::binary | std::ios::ate);
        if (!kf || !gf) { err = "engram: cannot open slot adapter bins"; return false; }
        if ((size_t)kf.tellg() != kv_bytes) {
            err = "engram: kv_bin size mismatch (expected " + std::to_string(kv_bytes) + ")";
            return false;
        }
        if ((size_t)gf.tellg() != gate_bytes) {
            err = "engram: gate_bin size mismatch";
            return false;
        }
        std::vector<uint8_t> kv_host(kv_bytes), gate_host(gate_bytes);
        kf.seekg(0); gf.seekg(0);
        kf.read(reinterpret_cast<char*>(kv_host.data()), (std::streamsize)kv_bytes);
        gf.read(reinterpret_cast<char*>(gate_host.data()), (std::streamsize)gate_bytes);
        if (!kf || !gf) { err = "engram: failed reading adapter bins"; return false; }

        cudaSetDevice(dev_id);
        const size_t rows_bytes = (size_t)TILE * (size_t)row_dim * sizeof(uint16_t);
        const size_t kv_tile_bytes = (size_t)TILE * (size_t)((R + 1) * H) * sizeof(float);
        const size_t scratch_bytes = (size_t)TILE * (size_t)row_dim * sizeof(uint16_t);
        auto ck = [&](cudaError_t ce, const char* what) -> bool {
            if (ce == cudaSuccess) return true;
            err = std::string("engram: ") + what + " failed: " + cudaGetErrorString(ce);
            return false;
        };
        if (!ck(cudaMalloc(reinterpret_cast<void**>(&s.d_w_kv), kv_bytes), "cudaMalloc(w_kv)")) return false;
        if (!ck(cudaMalloc(reinterpret_cast<void**>(&s.d_gate), gate_bytes), "cudaMalloc(gate)")) return false;
        if (!ck(cudaMalloc(reinterpret_cast<void**>(&s.d_rows), rows_bytes), "cudaMalloc(rows)")) return false;
        if (!ck(cudaMalloc(reinterpret_cast<void**>(&s.d_kv), kv_tile_bytes), "cudaMalloc(kv)")) return false;
        if (!ck(cudaMalloc(reinterpret_cast<void**>(&s.d_scratch), scratch_bytes), "cudaMalloc(scratch)")) return false;
        if (!ck(cudaMalloc(reinterpret_cast<void**>(&s.d_alpha), (size_t)TILE * 4), "cudaMalloc(alpha)")) return false;
        if (!ck(cudaMalloc(reinterpret_cast<void**>(&s.d_tau), (size_t)TILE * 4), "cudaMalloc(tau)")) return false;
        if (!ck(cudaMalloc(reinterpret_cast<void**>(&s.d_smooth), (size_t)TILE * 4), "cudaMalloc(smooth)")) return false;
        if (!ck(cudaMalloc(reinterpret_cast<void**>(&s.d_keep), (size_t)TILE * 4), "cudaMalloc(keep)")) return false;
        if (!ck(cudaMallocHost(reinterpret_cast<void**>(&s.h_rows), rows_bytes), "cudaMallocHost(rows)")) return false;
        if (!ck(cudaMallocHost(reinterpret_cast<void**>(&s.h_alpha), (size_t)TILE * 4), "cudaMallocHost(alpha)")) return false;
        if (!ck(cudaMallocHost(reinterpret_cast<void**>(&s.h_tau), (size_t)TILE * 4), "cudaMallocHost(tau)")) return false;
        if (!ck(cudaMallocHost(reinterpret_cast<void**>(&s.h_smooth), (size_t)TILE * 4), "cudaMallocHost(smooth)")) return false;
        if (!ck(cudaMallocHost(reinterpret_cast<void**>(&s.h_keep), (size_t)TILE * 4), "cudaMallocHost(keep)")) return false;
        if (!ck(cudaEventCreateWithFlags(&s.ev_copy, cudaEventDisableTiming), "cudaEventCreate")) return false;
        if (!ck(cudaMemcpy(s.d_w_kv, kv_host.data(), kv_bytes, cudaMemcpyHostToDevice), "upload w_kv")) return false;
        if (!ck(cudaMemcpy(s.d_gate, gate_host.data(), gate_bytes, cudaMemcpyHostToDevice), "upload gate")) return false;
        s.enabled = true;
        s.loaded = true;
        return true;
    }

    // --- causal suffix bridge / phase / hash ---
    int token_at(const NcEngramRow& row, int pos) const {
        if (pos < 0) return -1;
        if (pos < row.base_len) return row.base_tokens ? row.base_tokens[pos] : -1;
        const int q = pos - row.base_len;
        if (q < row.ext_len && row.ext_tokens) return row.ext_tokens[q];
        return -1;
    }

    bool is_nano_control(int tk) const {
        if (tk < 0 || tk < 1000) return true;
        if (tk >= (int)nc_tok.is_control.size()) return true;
        return nc_tok.is_control[(size_t)tk];
    }

    bool hash_from_ds_ids(int slot,
                          const std::vector<int>& ds_ids,
                          std::vector<int32_t>& out_rows) const {
        const int layer = cfg.layer_index[slot];
        if (layer < 0 || layer >= meta.n_layers) return false;
        auto cid = [&](int t) -> int64_t {
            if (t < 0 || (size_t)t >= meta.token_map.size()) return -1;
            const int32_t c = meta.token_map[(size_t)t];
            return c < 0 ? -1 : c;
        };
        const int n_ds = (int)ds_ids.size();
        if (n_ds <= 0) return false;
        const int64_t c0 = cid(ds_ids[(size_t)n_ds - 1]);
        if (c0 < 0) return false;
        uint64_t toks[4];
        toks[0] = (uint64_t)c0;
        bool blocked = false;
        for (int s = 1; s < n_gram; ++s) {
            const int idx = n_ds - 1 - s;
            const int64_t c = idx < 0 ? -1 : cid(ds_ids[(size_t)idx]);
            blocked = blocked || (c < 0);
            toks[s] = blocked ? (uint64_t)meta.pad_mapped : (uint64_t)c;
        }
        const uint64_t* mult = meta.mult.data() + (size_t)layer * (size_t)n_gram;
        const uint64_t* primes = meta.primes.data() + (size_t)layer * (size_t)n_cols;
        const uint64_t* offs = meta.offsets.data() + (size_t)layer * (size_t)n_cols;
        out_rows.assign((size_t)n_cols, 0);
        uint64_t rolling = toks[0] * mult[0];
        for (int o = 1; o < n_gram; ++o) {
            rolling ^= toks[o] * mult[o];
            for (int h = 0; h < n_heads; ++h) {
                const int col = (o - 1) * n_heads + h;
                const uint64_t prime = primes[col];
                if (prime == 0) return false;
                int32_t rid = (int32_t)((rolling % prime) + offs[col]);
                if (cfg.shuffled) rid = shuffle_bucket(rid, offs[col], prime, cfg.shuffle_seed, slot, col);
                out_rows[(size_t)col] = rid;
            }
        }
        return true;
    }

    // Build the recipient UTF-8 suffix (and phase metadata) and return donor canonical-token ids.
    bool build_suffix_and_phase(const NcEngramRow& row, int& phase,
                                int64_t& think_open_pos, int64_t& think_close_pos,
                                std::vector<int>& canonical_ids, std::string& err) const {
        phase = 0;
        think_open_pos = -1;
        think_close_pos = -1;
        const int pos = row.pos;
        const int cur_tok = token_at(row, pos);
        if (cur_tok < 0 || is_nano_control(cur_tok)) return false;

        if (cfg.phase_enable || cfg.think_bridge_mode != 0) {
            for (int64_t k = (int64_t)pos - 1; k >= 0; --k) {
                const int tk = token_at(row, (int)k);
                if (tk == 35) { // [/THINK]
                    if (think_close_pos < 0) think_close_pos = k;
                    if (phase == 0) phase = 2;
                    if (cfg.think_bridge_mode != 2) break;
                } else if (tk == 34) { // [THINK]
                    think_open_pos = k;
                    if (phase == 0) phase = 1;
                    break;
                } else if (is_turn_boundary(tk)) {
                    if (phase == 0 && (tk == 4 || tk == 8)) phase = 2;
                    break;
                }
            }
        }

        std::string utf8;
        utf8.reserve(512);
        const int W = std::max(1, cfg.window_tokens);
        auto append_tok = [&](int tk) {
            utf8 += nc_tok.decode_token(tk, false);
        };
        if (cfg.think_bridge_mode == 0) {
            int start = std::max(0, pos - (W - 1));
            for (int64_t k = pos; k >= start; --k) {
                const int tk = token_at(row, (int)k);
                if (is_nano_control(tk)) { start = (int)k + 1; break; }
                if (k == 0) break;
            }
            for (int k = start; k <= pos; ++k) append_tok(token_at(row, k));
        } else if (cfg.think_bridge_mode == 2 && phase == 2 && think_close_pos >= 0) {
            std::vector<int> win_toks, prompt_toks;
            for (int64_t k = pos; k > think_close_pos; --k) {
                int tk = token_at(row, (int)k);
                if (is_nano_control(tk)) break;
                win_toks.push_back(tk);
                if ((int)win_toks.size() >= W) break;
            }
            std::reverse(win_toks.begin(), win_toks.end());
            const int rem = W - (int)win_toks.size();
            if (rem > 0 && think_open_pos > 0) {
                int64_t pk = think_open_pos - 1;
                while (pk >= 0 && (token_at(row, (int)pk) == 4 || token_at(row, (int)pk) == 8)) --pk;
                while (pk >= 0 && (int)prompt_toks.size() < rem) {
                    int tk = token_at(row, (int)pk);
                    if (is_nano_control(tk)) break;
                    prompt_toks.push_back(tk);
                    --pk;
                }
                std::reverse(prompt_toks.begin(), prompt_toks.end());
            }
            if (!prompt_toks.empty()) {
                for (int tk : prompt_toks) append_tok(tk);
                utf8.push_back('\n');
            }
            for (int tk : win_toks) append_tok(tk);
        } else {
            std::vector<int> win_toks;
            int n_real = 0;
            bool pending_nl = false;
            for (int64_t k = pos; k >= 0; --k) {
                int tk = token_at(row, (int)k);
                if (tk == 34 || tk == 35 || tk == 4) { // [THINK] [/THINK] [/INST]
                    if (n_real > 0) pending_nl = true;
                    continue;
                }
                if (is_nano_control(tk)) break;
                if (pending_nl) {
                    win_toks.push_back(-9999);
                    pending_nl = false;
                }
                win_toks.push_back(tk);
                ++n_real;
                if (n_real >= W) break;
            }
            for (auto it = win_toks.rbegin(); it != win_toks.rend(); ++it) {
                if (*it == -9999) utf8.push_back('\n');
                else append_tok(*it);
            }
        }
        if (utf8.empty()) return false;
        std::vector<int> ds_ids;
        if (!ds_tok.encode(utf8, ds_ids) || ds_ids.empty()) return false;
        canonical_ids.clear();
        canonical_ids.reserve(ds_ids.size());
        for (int id : ds_ids) {
            if (id >= 0 && (size_t)id < meta.token_map.size()) canonical_ids.push_back(meta.token_map[(size_t)id]);
            else canonical_ids.push_back(-1);
        }
        return !canonical_ids.empty();
    }

    bool fetch_row(int layer, int32_t rid, float* out, uint64_t& hits, uint64_t& misses, double& deq_us) {
        const int64_t tag = ((int64_t)rid << 4) | (int64_t)layer;
        const uint32_t cs = cache_slot(tag);
        float* cptr = cache_vals.data() + (size_t)cs * CACHE_HEAD_DIM;
        if (cache_tags[cs] == tag) {
            ++hits;
            std::memcpy(out, cptr, (size_t)head_dim * sizeof(float));
            return true;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = table.read_row(layer, (uint64_t)rid, cptr, head_dim);
        const auto t1 = std::chrono::steady_clock::now();
        deq_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
        if (!ok) return false;
        cache_tags[cs] = tag;
        ++misses;
        std::memcpy(out, cptr, (size_t)head_dim * sizeof(float));
        return true;
    }
};

bool nc_engram_cpu_self_test(const NcEngramConfig& cfg,
                             const std::vector<std::string>& texts,
                             std::string& report,
                             std::string& err) {
    NcEngram::Impl im;
    im.cfg = cfg;
    if (!im.load_tokenizers(err)) return false;
    if (!im.load_meta_and_map(err)) return false;
    if (!im.load_table(err)) return false;
    std::vector<std::string> use_texts = texts;
    if (use_texts.empty()) {
        use_texts = {
            "hello world",
            "attribute - specifier - sequence",
            "The quick brown fox jumps over 13 lazy dogs!",
            "日本語のテスト 123456",
            "import torch; x = y**2",
            "  multiple   spaces\n\nnew line  ",
            "café naïve résumé ① ¼",
            "def foo(x):\n    return x + 1\n",
            "😀🚀 emoji test",
            "Hello, world! It's 2026.",
            "１２３４５",
        };
    }
    std::ostringstream oss;
    oss << "donor_layers=" << im.meta.n_layers << " ngram=" << im.meta.ngram
        << " heads=" << im.meta.heads << " hd=" << im.meta.head_dim
        << " vocab=" << im.meta.vocab << " cols=" << im.meta.cols
        << " pad_mapped=" << im.meta.pad_mapped << "\n";
    oss << "ds_layers=";
    for (int x : im.meta.ds_layer_ids) oss << x << ",";
    oss << "\n";
    for (int l = 0; l < im.meta.n_layers; ++l) {
        oss << "layer" << l << " base=" << im.meta.layer_base[(size_t)l]
            << " mult=";
        for (int g = 0; g < im.meta.ngram; ++g) oss << (g ? "," : "") << im.meta.mult[(size_t)l * im.meta.ngram + g];
        oss << " off0=" << im.meta.offsets[(size_t)l * im.meta.cols]
            << " prime0=" << im.meta.primes[(size_t)l * im.meta.cols] << "\n";
    }
    for (const auto& txt : use_texts) {
        std::vector<int> ids;
        if (!im.ds_tok.encode(txt, ids)) { err = "DeepSeek tokenizer encode failed for: " + txt; return false; }
        oss << "tok[" << txt << "] n=" << ids.size() << " ids=";
        for (size_t i = 0; i < ids.size(); ++i) oss << (i ? "," : "") << ids[i];
        oss << "\n";
    }
    for (int l = 0; l < im.meta.n_layers; ++l) {
        float row[256];
        if (!im.table.read_row(l, 0, row, 256)) { err = "table read_row failed"; return false; }
        double ss = 0.0;
        for (int j = 0; j < 256; ++j) ss += (double)row[j] * (double)row[j];
        oss << "layer" << l << " row0 first4=" << row[0] << "," << row[1] << "," << row[2] << "," << row[3]
            << " norm=" << std::sqrt(ss) << "\n";
    }
    report = oss.str();
    return true;
}

NcEngram::NcEngram() : impl_(std::make_unique<Impl>()) {}
NcEngram::~NcEngram() {
    if (impl_) impl_->cleanup();
}

bool NcEngram::init(const NcEngramConfig& cfg,
                    const std::vector<NcEngramBlockGpu>& block_gpus,
                    std::string& err) {
    impl_->cfg = cfg;
    if (!cfg.enabled) return true;
    if (!impl_->load_tokenizers(err)) return false;
    if (!impl_->load_meta_and_map(err)) return false;
    if (!impl_->load_table(err)) return false;
    impl_->H = 3072;
    impl_->R = 3;
    impl_->cache_tags.assign(Impl::CACHE_SLOTS, -1);
    impl_->cache_vals.assign((size_t)Impl::CACHE_SLOTS * Impl::CACHE_HEAD_DIM, 0.0f);

    auto gpu_for_block = [&](int block) -> int {
        for (const auto& bg : block_gpus) if (bg.block == block) return bg.gpu_dev;
        return -1;
    };
    for (int e = 0; e < 2; ++e) {
        const int block = cfg.block_index[e];
        const int dev = gpu_for_block(block);
        if (dev < 0) {
            if (e == 0) { err = "engram: block index " + std::to_string(block) + " not assigned to a GPU"; return false; }
            continue;
        }
        if (!impl_->load_slot(e, dev, err)) {
            if (e == 1) {
                // Slot 1 is optional; ignore missing files unless explicitly requested with alpha1 != 0.
                impl_->slots[1].enabled = false;
                continue;
            }
            return false;
        }
    }
    if (!impl_->slots[0].enabled && !impl_->slots[1].enabled) {
        err = "engram: no active slot (slot0 adapter missing and slot1 disabled)";
        return false;
    }
    return true;
}

bool NcEngram::active() const {
    if (!impl_) return false;
    return impl_->slots[0].enabled || impl_->slots[1].enabled;
}

bool NcEngram::active_for_block(int block) const {
    if (!impl_) return false;
    for (int e = 0; e < 2; ++e) {
        if (impl_->slots[e].enabled && impl_->slots[e].block == block) return true;
    }
    return false;
}

void NcEngram::set_alpha(float alpha0, float alpha1) {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->cfg.alpha[0] = alpha0;
    impl_->cfg.alpha[1] = alpha1;
}
void NcEngram::set_tau(float tau0, float tau1) {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->cfg.tau[0] = std::max(0.0f, tau0);
    impl_->cfg.tau[1] = std::max(0.0f, tau1);
}
void NcEngram::set_mode(bool shuffled, uint64_t shuffle_seed) {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->cfg.shuffled = shuffled;
    impl_->cfg.shuffle_seed = shuffle_seed;
}
const NcEngramConfig& NcEngram::config() const { return impl_->cfg; }
NcEngramStats NcEngram::stats() const {
    if (!impl_) return {};
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->st;
}
void NcEngram::reset_stats() {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->st = {};
}

bool NcEngram::inject_block(int block,
                            const NcEngramRow* rows, int n_rows,
                            int dev_id,
                            cudaStream_t stream,
                            cublasHandle_t cublas,
                            float* d_streams,
                            int H, int R, float norm_eps,
                            bool single_token_decode,
                            std::string& err) {
    if (!impl_) return true;
    int e_found = -1;
    for (int e = 0; e < 2; ++e) {
        const auto& s = impl_->slots[e];
        if (!s.enabled || s.block != block) continue;
        const bool phase_act = (e == 0 && impl_->cfg.phase_enable &&
                                (impl_->cfg.alpha_think != 0.0f || impl_->cfg.alpha_ans != 0.0f ||
                                 impl_->cfg.alpha[0] != 0.0f));
        if (impl_->cfg.alpha[e] == 0.0f && !phase_act) continue;
        e_found = e;
        break;
    }
    if (e_found < 0 || n_rows <= 0) return true;
    if (impl_->cfg.prefill_only && single_token_decode) return true;
    if (H != impl_->H || R != impl_->R) {
        err = "engram: residual geometry mismatch";
        return false;
    }

    std::lock_guard<std::mutex> lk(impl_->mu);
    auto& slot = impl_->slots[e_found];
    auto& cfg = impl_->cfg;
    if (slot.dev_id != dev_id) {
        cudaSetDevice(slot.dev_id);
    }

    const auto t_begin = std::chrono::steady_clock::now();
    const int slot_mode = e_found;
    const int layer = cfg.layer_index[e_found];
    const int n_cols = impl_->n_cols;
    const int head_dim = impl_->head_dim;
    const int row_dim = impl_->row_dim;
    const int W = std::max(1, cfg.window_tokens);
    const int n_kv_rows = (R + 1) * H;
    const size_t kv_tile_elems = (size_t)Impl::TILE * (size_t)n_kv_rows;
    const size_t rows_tile_elems = (size_t)Impl::TILE * (size_t)row_dim;

    // Slot0 phase schedule lookup; slot1 uses scalar config.
    const bool phase_enable = (e_found == 0 && cfg.phase_enable);

    impl_->st.ubatches += 1;
    impl_->st.tokens_seen += (uint64_t)n_rows;

    // Phase 1 (host): compute the causal suffix, donor token ids, 24 Engram row IDs and per-token
    // phase schedule for every row once. This lets prefill issue a deduplicated MADV_WILLNEED readahead
    // across the whole chunk before the tile loop (same cold-speedup strategy as NemoSand).
    std::vector<float> p_keep((size_t)n_rows, 0.0f);
    std::vector<float> p_alpha((size_t)n_rows, cfg.alpha[e_found]);
    std::vector<float> p_tau((size_t)n_rows, cfg.tau[e_found]);
    std::vector<float> p_smooth((size_t)n_rows, cfg.smooth_temp[e_found]);
    std::vector<int32_t> p_rids((size_t)n_rows * (size_t)n_cols, -1);
    const uint64_t* mult = impl_->meta.mult.data() + (size_t)layer * (size_t)impl_->n_gram;
    const uint64_t* primes = impl_->meta.primes.data() + (size_t)layer * (size_t)n_cols;
    const uint64_t* offs = impl_->meta.offsets.data() + (size_t)layer * (size_t)n_cols;

    for (int i = 0; i < n_rows; ++i) {
        const NcEngramRow& row = rows[i];
        float& alpha = p_alpha[(size_t)i];
        float& tau = p_tau[(size_t)i];
        float& smooth = p_smooth[(size_t)i];
        const auto th0 = std::chrono::steady_clock::now();
        bool ok = false;
        const int cur_tok = impl_->token_at(row, row.pos);
        if (cur_tok >= 0 && !impl_->is_nano_control(cur_tok)) {
            int phase = 0;
            int64_t top = -1, tcl = -1;
            std::vector<int> canonical;
            if (impl_->build_suffix_and_phase(row, phase, top, tcl, canonical, err) && !canonical.empty()) {
                auto cid = [&](int idx) -> int64_t {
                    if (idx < 0 || idx >= (int)canonical.size()) return -1;
                    return canonical[(size_t)idx];
                };
                const int64_t c0 = cid((int)canonical.size() - 1);
                if (c0 >= 0) {
                    uint64_t toks[4];
                    toks[0] = (uint64_t)c0;
                    bool blocked = false;
                    for (int s = 1; s < impl_->n_gram; ++s) {
                        const int idx = (int)canonical.size() - 1 - s;
                        const int64_t c = idx < 0 ? -1 : cid(idx);
                        blocked = blocked || (c < 0);
                        toks[s] = blocked ? (uint64_t)impl_->meta.pad_mapped : (uint64_t)c;
                    }
                    int32_t* rdst = p_rids.data() + (size_t)i * (size_t)n_cols;
                    uint64_t rolling = toks[0] * mult[0];
                    bool hok = true;
                    for (int o = 1; o < impl_->n_gram && hok; ++o) {
                        rolling ^= toks[o] * mult[o];
                        for (int h = 0; h < impl_->n_heads; ++h) {
                            const int col = (o - 1) * impl_->n_heads + h;
                            const uint64_t prime = primes[col];
                            if (prime == 0) { hok = false; break; }
                            int32_t rid = (int32_t)((rolling % prime) + offs[col]);
                            if (cfg.shuffled) rid = shuffle_bucket(rid, offs[col], prime, cfg.shuffle_seed, slot_mode, col);
                            rdst[col] = rid;
                        }
                    }
                    ok = hok;
                    if (phase_enable) {
                        alpha = (phase == 1) ? cfg.alpha_think : ((phase == 2) ? cfg.alpha_ans : cfg.alpha[e_found]);
                        tau = (phase == 1) ? cfg.tau_think : ((phase == 2) ? cfg.tau_ans : cfg.tau[e_found]);
                    }
                }
            }
        }
        const auto th1 = std::chrono::steady_clock::now();
        impl_->st.hash_us += std::chrono::duration<double, std::micro>(th1 - th0).count();
        if (ok) {
            p_keep[(size_t)i] = 1.0f;
            if (e_found == 0) impl_->st.active_tokens_slot0 += 1;
            else impl_->st.active_tokens_slot1 += 1;
        } else {
            impl_->st.dead_tokens += 1;
        }
    }

    // Phase 2 (prefill only): deduplicated 4 KiB page MADV_WILLNEED across the chunk's rows.
#if !defined(_WIN32)
    if (n_rows > 1) {
        std::vector<uintptr_t> pages;
        pages.reserve((size_t)n_rows * (size_t)n_cols * 2u);
        for (int i = 0; i < n_rows; ++i) {
            if (p_keep[(size_t)i] == 0.0f) continue;
            const int32_t* src = p_rids.data() + (size_t)i * (size_t)n_cols;
            for (int c = 0; c < n_cols; ++c) {
                impl_->table.collect_row_pages(layer, (uint64_t)src[c], head_dim, pages);
            }
        }
        if (!pages.empty()) {
            std::sort(pages.begin(), pages.end());
            pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
            size_t idx = 0;
            while (idx < pages.size()) {
                uintptr_t start_p = pages[idx];
                uintptr_t end_p = start_p;
                while (idx + 1 < pages.size() && pages[idx + 1] == end_p + 4096ULL) {
                    end_p = pages[++idx];
                }
                ::madvise((void*)start_p, (end_p - start_p) + 4096ULL, MADV_WILLNEED);
                ++idx;
            }
        }
    }
#endif

    bool have_prev_copy = slot.ev_recorded;
    for (int tile0 = 0; tile0 < n_rows; tile0 += Impl::TILE) {
        const int tn = std::min(Impl::TILE, n_rows - tile0);
        if (have_prev_copy) {
            cudaEventSynchronize(slot.ev_copy);
            have_prev_copy = false;
        }

        // Host gather for this tile (cache/page-cache reads + BF16 pack into pinned staging).
        double deq_us = 0.0;
        for (int i = 0; i < tn; ++i) {
            const int gi_row = tile0 + i;
            slot.h_alpha[i] = p_alpha[(size_t)gi_row];
            slot.h_tau[i] = p_tau[(size_t)gi_row];
            slot.h_smooth[i] = p_smooth[(size_t)gi_row];
            slot.h_keep[i] = 0.0f;
            if (p_keep[(size_t)gi_row] == 0.0f) continue;
            uint8_t* dst = reinterpret_cast<uint8_t*>(slot.h_rows) + (size_t)i * (size_t)row_dim * 2u;
            const int32_t* src = p_rids.data() + (size_t)gi_row * (size_t)n_cols;
            bool rok = true;
            for (int c = 0; c < n_cols; ++c) {
                float vals[256];
                if (!impl_->fetch_row(layer, src[c], vals,
                                      impl_->st.cache_hits, impl_->st.cache_misses, deq_us)) {
                    rok = false;
                    break;
                }
                uint16_t* bdst = reinterpret_cast<uint16_t*>(dst + (size_t)c * (size_t)head_dim * 2u);
                for (int j = 0; j < head_dim; ++j) bdst[j] = f32_to_bf16(vals[j]);
                impl_->st.rows_fetched += 1;
            }
            if (rok) slot.h_keep[i] = 1.0f;
        }
        impl_->st.dequant_us += deq_us;

        // Upload tile metadata + rows on the block GPU stream.
        cudaError_t ce = cudaSuccess;
        if ((ce = cudaMemcpyAsync(slot.d_rows, slot.h_rows, (size_t)tn * (size_t)row_dim * 2u,
                                  cudaMemcpyHostToDevice, stream)) != cudaSuccess ||
            (ce = cudaMemcpyAsync(slot.d_alpha, slot.h_alpha, (size_t)tn * 4u, cudaMemcpyHostToDevice, stream)) != cudaSuccess ||
            (ce = cudaMemcpyAsync(slot.d_tau, slot.h_tau, (size_t)tn * 4u, cudaMemcpyHostToDevice, stream)) != cudaSuccess ||
            (ce = cudaMemcpyAsync(slot.d_smooth, slot.h_smooth, (size_t)tn * 4u, cudaMemcpyHostToDevice, stream)) != cudaSuccess ||
            (ce = cudaMemcpyAsync(slot.d_keep, slot.h_keep, (size_t)tn * 4u, cudaMemcpyHostToDevice, stream)) != cudaSuccess) {
            err = std::string("engram: tile upload failed: ") + cudaGetErrorString(ce);
            return false;
        }
        cudaEventRecord(slot.ev_copy, stream);
        slot.ev_recorded = true;

        // Folded W_kv is F16 [12288, 6144]; rows are BF16 [tn, 6144].
        NcLinearWeight w;
        w.qtype = NcQuantType::F16;
        w.raw = slot.d_w_kv;
        w.N = n_kv_rows;
        w.K = row_dim;
        w.is_fp8 = false;
        nc_linear_f32(cublas, slot.d_rows, w, slot.d_kv, tn,
                      slot.d_scratch, stream, nullptr, nullptr);
        nc_engram_inject_f32(d_streams + (size_t)tile0 * (size_t)R * (size_t)H,
                             slot.d_kv, slot.d_gate,
                             slot.d_alpha, slot.d_tau, slot.d_smooth, slot.d_keep,
                             cfg.stream_mask, tn, H, norm_eps, stream);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            err = std::string("engram: inject launch failed: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    const auto t_end = std::chrono::steady_clock::now();
    impl_->st.inject_ms += std::chrono::duration<double, std::milli>(t_end - t_begin).count();
    (void)kv_tile_elems;
    (void)rows_tile_elems;
    (void)W;
    return true;
}

}  // namespace strata::nemochonk
