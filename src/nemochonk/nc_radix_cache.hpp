// engine/src/nemochonk/nc_radix_cache.hpp - 5-Tier Hybrid Radix Cache + 1-Turn Rewind + Semantic JSON Canonicalizer
// Supports compressed-edge multi-branch RAM/NVMe Radix Trie with O_DIRECT CRC32C spillover,
// ancestor superseding, smart fork/root/fresh-turn eviction protection, and lossless semantic JSON diffing.
// Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
// Inspired by LocalMaxxer 5-tier hybrid Radix cache (MIT) and NimbleChonk ChonkStream semantic JSON + turn-rewind (MIT).
#pragma once

#include "nc_direct_io.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::nemochonk {

// ---- Self-contained Recursive Semantic JSON Canonicalizer (C++17, zero external deps) ----
// Normalizes object key order (lexicographic sort), strips insignificant whitespace, and maps "" -> "{}".
// Any malformed JSON falls back safely to the trimmed raw string without throwing.
namespace detail {

struct CanonJsonParser {
    const std::string& s;
    size_t pos = 0;

    void skip_ws() noexcept {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) ++pos;
    }

    bool parse_string(std::string& raw_quoted_out) {
        if (pos >= s.size() || s[pos] != '"') return false;
        const size_t start = pos++;
        while (pos < s.size()) {
            char c = s[pos++];
            if (c == '\\') {
                if (pos >= s.size()) return false;
                if (s[pos] == 'u') {
                    if (pos + 4 >= s.size()) return false;
                    pos += 5;
                } else {
                    ++pos;
                }
            } else if (c == '"') {
                raw_quoted_out.assign(s, start, pos - start);
                return true;
            } else if ((unsigned char)c < 0x20u) {
                return false;
            }
        }
        return false;
    }

    bool parse_number(std::string& out) {
        const size_t start = pos;
        if (pos < s.size() && s[pos] == '-') ++pos;
        if (pos >= s.size()) return false;
        if (s[pos] == '0') {
            ++pos;
        } else if (s[pos] >= '1' && s[pos] <= '9') {
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
        } else {
            return false;
        }
        if (pos < s.size() && s[pos] == '.') {
            ++pos;
            if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') return false;
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
        }
        if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
            ++pos;
            if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) ++pos;
            if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') return false;
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
        }
        out.assign(s, start, pos - start);
        return true;
    }

    bool parse_value(std::string& out, int depth = 0) {
        if (depth > 64) return false;
        skip_ws();
        if (pos >= s.size()) return false;
        char c = s[pos];
        if (c == '"') return parse_string(out);
        if (c == '{') {
            ++pos;
            skip_ws();
            std::vector<std::pair<std::string, std::string>> entries;
            if (pos < s.size() && s[pos] == '}') {
                ++pos;
                out = "{}";
                return true;
            }
            while (pos < s.size()) {
                skip_ws();
                std::string k;
                if (!parse_string(k)) return false;
                skip_ws();
                if (pos >= s.size() || s[pos] != ':') return false;
                ++pos;
                std::string v;
                if (!parse_value(v, depth + 1)) return false;
                entries.emplace_back(std::move(k), std::move(v));
                skip_ws();
                if (pos >= s.size()) return false;
                if (s[pos] == '}') { ++pos; break; }
                if (s[pos] != ',') return false;
                ++pos;
            }
            std::sort(entries.begin(), entries.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            out = "{";
            for (size_t i = 0; i < entries.size(); ++i) {
                if (i > 0) out.push_back(',');
                out += entries[i].first;
                out.push_back(':');
                out += entries[i].second;
            }
            out.push_back('}');
            return true;
        }
        if (c == '[') {
            ++pos;
            skip_ws();
            if (pos < s.size() && s[pos] == ']') {
                ++pos;
                out = "[]";
                return true;
            }
            out = "[";
            bool first = true;
            while (pos < s.size()) {
                std::string v;
                if (!parse_value(v, depth + 1)) return false;
                if (!first) out.push_back(',');
                first = false;
                out += v;
                skip_ws();
                if (pos >= s.size()) return false;
                if (s[pos] == ']') { ++pos; break; }
                if (s[pos] != ',') return false;
                ++pos;
            }
            out.push_back(']');
            return true;
        }
        if (c == 't' && s.compare(pos, 4, "true") == 0)  { pos += 4; out = "true";  return true; }
        if (c == 'f' && s.compare(pos, 5, "false") == 0) { pos += 5; out = "false"; return true; }
        if (c == 'n' && s.compare(pos, 4, "null") == 0)  { pos += 4; out = "null";  return true; }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out);
        return false;
    }
};

}  // namespace detail

inline std::string nc_canonicalize_json_str(const std::string& raw) {
    size_t b = 0, e = raw.size();
    while (b < e && std::isspace((unsigned char)raw[b])) ++b;
    while (e > b && std::isspace((unsigned char)raw[e - 1])) --e;
    if (b == e) return "{}";
    std::string trimmed = raw.substr(b, e - b);
    detail::CanonJsonParser parser{trimmed, 0};
    std::string canon;
    if (parser.parse_value(canon)) {
        parser.skip_ws();
        if (parser.pos == trimmed.size()) return canon;
    }
    return trimmed;
}

// ---- 5-Tier Hybrid Radix Cache ----
enum class RadixTier : uint8_t {
    MISS         = 0,
    MSG_CONTINUE = 1,  // Tier 1: live GPU slot exact continuation
    TURN_REWIND  = 2,  // Tier 2: 1-turn pre_gen_pos anchor rewind
    EXACT_PREFIX = 3,  // Tier 3: RAM Radix Trie exact leaf/checkpoint match
    RADIX_REWIND = 4,  // Tier 4: RAM Radix Trie deepest ancestor fork/branch rewind
    NVME_RADIX   = 5   // Tier 5: O_DIRECT CRC32C NVMe checkpoint spillover
};

inline const char* nc_radix_tier_name(RadixTier t) noexcept {
    switch (t) {
        case RadixTier::MSG_CONTINUE: return "msg-continue";
        case RadixTier::TURN_REWIND:  return "radix-turn-rewind";
        case RadixTier::EXACT_PREFIX: return "exact-prefix";
        case RadixTier::RADIX_REWIND: return "radix-rewind";
        case RadixTier::NVME_RADIX:   return "nvme-radix";
        default:                      return "miss";
    }
}

class NcRadixCache {
public:
    struct Stats {
        uint64_t hits_msg_continue = 0;
        uint64_t hits_turn_rewind  = 0;
        uint64_t hits_exact_prefix = 0;
        uint64_t hits_radix_rewind = 0;
        uint64_t hits_nvme_radix   = 0;
        uint64_t misses            = 0;
        uint64_t disk_saves        = 0;
        uint64_t disk_loads        = 0;
        uint64_t disk_evictions    = 0;
        uint64_t disk_superseded   = 0;
        uint64_t disk_bytes_used   = 0;
        uint64_t disk_bytes_budget = 0;
        size_t   nodes_count       = 1;
        size_t   anchors_count     = 0;
    };

    struct LookupResult {
        RadixTier   tier = RadixTier::MISS;
        int         matched_tokens = 0;
        std::string disk_path;
        uint64_t    node_id = 0;
    };

    NcRadixCache() {
        root_ = std::make_unique<Node>();
        root_->id = next_node_id_++;
        root_->is_root = true;
    }

    void configure_disk(const std::string& disk_dir, double max_gb, int min_tokens = 4096) {
        std::lock_guard<std::mutex> lk(mu_);
        disk_dir_ = disk_dir;
        min_disk_tokens_ = std::max(256, min_tokens);
        if (!disk_dir_.empty() && max_gb > 0.0) {
            std::error_code ec;
            std::filesystem::create_directories(disk_dir_, ec);
            disk_enabled_ = !ec && std::filesystem::is_directory(disk_dir_, ec);
            disk_budget_bytes_ = (uint64_t)(max_gb * 1024.0 * 1024.0 * 1024.0);
        } else {
            disk_enabled_ = false;
            disk_budget_bytes_ = 0ULL;
        }
        stats_.disk_bytes_budget = disk_budget_bytes_;
    }

    bool disk_enabled() const {
        std::lock_guard<std::mutex> lk(mu_);
        return disk_enabled_;
    }

    int min_disk_tokens() const {
        std::lock_guard<std::mutex> lk(mu_);
        return min_disk_tokens_;
    }

    std::string make_disk_path(const std::vector<uint64_t>& hashes, int kv_variant) const {
        uint64_t h = prefix_fingerprint(hashes, kv_variant);
        char buf[64];
        std::snprintf(buf, sizeof(buf), "rdx_%016llx_v%d_n%zu.ncrdx",
                      (unsigned long long)h, kv_variant, hashes.size());
        return (std::filesystem::path(disk_dir_) / buf).string();
    }

    // Record a 1-turn pre-generation anchor (radix-turn-rewind) and insert into compressed Radix Trie.
    void record_turn_anchor(const std::vector<uint64_t>& pre_gen_hashes, int kv_variant, bool has_ram_ckpt = true) {
        std::lock_guard<std::mutex> lk(mu_);
        if (pre_gen_hashes.empty()) return;
        Node* n = insert_locked(pre_gen_hashes, kv_variant);
        n->has_ram_ckpt = n->has_ram_ckpt || has_ram_ckpt;
        n->last_use = ++clock_;
        // Rolling ring of freshest 16 turn anchors for fast Tier 2 O(1) prefix match
        for (auto it = recent_anchors_.begin(); it != recent_anchors_.end(); ++it) {
            if (it->kv_variant == kv_variant && it->hashes.size() == pre_gen_hashes.size() &&
                it->hashes == pre_gen_hashes) {
                recent_anchors_.erase(it);
                break;
            }
        }
        TurnAnchor ta;
        ta.kv_variant = kv_variant;
        ta.hashes = pre_gen_hashes;
        ta.last_use = n->last_use;
        recent_anchors_.push_front(std::move(ta));
        while (recent_anchors_.size() > 16u) recent_anchors_.pop_back();
        stats_.anchors_count = recent_anchors_.size();
    }

    // Register a saved NVMe checkpoint at `hashes`, superseding linear non-fork ancestors and enforcing disk budget.
    void register_disk_checkpoint(const std::vector<uint64_t>& hashes, int kv_variant,
                                  const std::string& path, uint64_t file_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        if (hashes.empty()) return;
        Node* n = insert_locked(hashes, kv_variant);
        if (!n->disk_path.empty() && n->disk_path != path) {
            remove_disk_file_locked(n, false);
        } else if (n->disk_path == path) {
            if (stats_.disk_bytes_used >= n->disk_bytes) stats_.disk_bytes_used -= n->disk_bytes;
        }
        n->disk_path = path;
        n->disk_bytes = file_bytes;
        n->has_ram_ckpt = true;
        n->last_use = ++clock_;
        stats_.disk_bytes_used += file_bytes;
        stats_.disk_saves++;

        // Ancestor superseding (LocalMaxxer/ChonkStream rule):
        // On a linear chat (ancestor has <= 1 child, is not root, and is not a branch fork),
        // supersede the old ancestor disk snapshot so linear chats don't duplicate gigabytes of NVMe data.
        Node* p = n->parent;
        while (p && !p->is_root) {
            if (!p->disk_path.empty() && p->children.size() <= 1u) {
                remove_disk_file_locked(p, true);
            }
            p = p->parent;
        }

        evict_disk_if_needed_locked(n);
    }

    // Classify an already-resolved VRAM/RAM hit into Tier 1..4 and check if Tier 5 NVMe offers a deeper match.
    LookupResult resolve(const std::vector<uint64_t>& prompt_hashes,
                         int kv_variant,
                         int ram_reused_tokens,
                         bool slot_was_exact_continuation) {
        std::lock_guard<std::mutex> lk(mu_);
        LookupResult res;

        // Check Tier 5 NVMe deepest disk node along prefix path
        Node* best_disk = nullptr;
        int best_disk_depth = 0;
        Node* best_ram = nullptr;
        int best_ram_depth = 0;
        bool exact_trie_match = false;
        walk_prefix_locked(prompt_hashes, kv_variant, best_ram, best_ram_depth, best_disk, best_disk_depth, exact_trie_match);

        // If NVMe disk checkpoint strictly beats live RAM/VRAM reuse by > 256 tokens, prefer Tier 5 NVMe load!
        if (disk_enabled_ && best_disk != nullptr && best_disk_depth > ram_reused_tokens + 256) {
            std::error_code ec;
            if (std::filesystem::is_regular_file(best_disk->disk_path, ec)) {
                best_disk->last_use = ++clock_;
                res.tier = RadixTier::NVME_RADIX;
                res.matched_tokens = best_disk_depth;
                res.disk_path = best_disk->disk_path;
                res.node_id = best_disk->id;
                stats_.hits_nvme_radix++;
                stats_.disk_loads++;
                return res;
            } else {
                // File vanished externally; clean metadata cleanly.
                remove_disk_file_locked(best_disk, false);
            }
        }

        if (ram_reused_tokens <= 0) {
            stats_.misses++;
            res.tier = RadixTier::MISS;
            return res;
        }

        res.matched_tokens = ram_reused_tokens;
        if (slot_was_exact_continuation) {
            res.tier = RadixTier::MSG_CONTINUE;
            stats_.hits_msg_continue++;
            return res;
        }

        // Check Tier 2: did we hit one of the recent 1-turn pre_gen_pos anchors?
        for (const auto& ta : recent_anchors_) {
            if (ta.kv_variant == kv_variant && (int)ta.hashes.size() == ram_reused_tokens &&
                (int)prompt_hashes.size() >= ram_reused_tokens &&
                std::equal(ta.hashes.begin(), ta.hashes.end(), prompt_hashes.begin())) {
                res.tier = RadixTier::TURN_REWIND;
                stats_.hits_turn_rewind++;
                return res;
            }
        }

        if (exact_trie_match && best_ram_depth == ram_reused_tokens) {
            res.tier = RadixTier::EXACT_PREFIX;
            res.node_id = best_ram ? best_ram->id : 0;
            stats_.hits_exact_prefix++;
        } else {
            res.tier = RadixTier::RADIX_REWIND;
            res.node_id = best_ram ? best_ram->id : 0;
            stats_.hits_radix_rewind++;
        }
        return res;
    }

    Stats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        return stats_;
    }

    // Helper for unit tests / diagnostics: count live disk nodes currently tracked.
    size_t disk_entry_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t c = 0;
        collect_disk_count_locked(root_.get(), c);
        return c;
    }

private:
    struct Node {
        uint64_t id = 0;
        bool is_root = false;
        int kv_variant = 0;
        int depth = 0;  // total token length from root to end of this node's edge
        std::vector<uint64_t> edge;  // compressed hash segment
        Node* parent = nullptr;
        std::unordered_map<uint64_t, std::unique_ptr<Node>> children;  // keyed by edge[0] ^ variant_tag
        bool has_ram_ckpt = false;
        std::string disk_path;
        uint64_t disk_bytes = 0;
        uint64_t last_use = 0;
    };

    struct TurnAnchor {
        int kv_variant = 0;
        std::vector<uint64_t> hashes;
        uint64_t last_use = 0;
    };

    static uint64_t child_key(uint64_t first_hash, int kv_variant, bool at_root) noexcept {
        return at_root ? (first_hash ^ ((uint64_t)(uint32_t)(kv_variant + 1) * 0x9E3779B97F4A7C15ULL)) : first_hash;
    }

    static uint64_t prefix_fingerprint(const std::vector<uint64_t>& hashes, int kv_variant) noexcept {
        uint64_t h = 14695981039346656037ULL ^ (uint64_t)(uint32_t)kv_variant;
        for (uint64_t x : hashes) {
            h ^= x;
            h *= 1099511628211ULL;
        }
        return h | 1ULL;
    }

    Node* insert_locked(const std::vector<uint64_t>& seq, int kv_variant) {
        Node* cur = root_.get();
        size_t pos = 0;
        while (pos < seq.size()) {
            const uint64_t ck = child_key(seq[pos], kv_variant, cur->is_root);
            auto it = cur->children.find(ck);
            if (it == cur->children.end()) {
                auto leaf = std::make_unique<Node>();
                leaf->id = next_node_id_++;
                leaf->kv_variant = kv_variant;
                leaf->parent = cur;
                leaf->edge.assign(seq.begin() + (std::ptrdiff_t)pos, seq.end());
                leaf->depth = cur->depth + (int)leaf->edge.size();
                Node* ptr = leaf.get();
                cur->children.emplace(ck, std::move(leaf));
                stats_.nodes_count++;
                return ptr;
            }
            Node* child = it->second.get();
            size_t m = 0;
            const size_t lim = std::min(child->edge.size(), seq.size() - pos);
            while (m < lim && child->edge[m] == seq[pos + m]) ++m;
            if (m == child->edge.size()) {
                cur = child;
                pos += m;
                continue;
            }
            // Split compressed edge at index m
            auto mid = std::make_unique<Node>();
            mid->id = next_node_id_++;
            mid->kv_variant = kv_variant;
            mid->parent = cur;
            mid->edge.assign(child->edge.begin(), child->edge.begin() + (std::ptrdiff_t)m);
            mid->depth = cur->depth + (int)m;

            std::unique_ptr<Node> moved_child = std::move(it->second);
            moved_child->edge.erase(moved_child->edge.begin(), moved_child->edge.begin() + (std::ptrdiff_t)m);
            moved_child->parent = mid.get();
            const uint64_t old_sub_ck = child_key(moved_child->edge[0], kv_variant, false);
            mid->children.emplace(old_sub_ck, std::move(moved_child));

            Node* mid_ptr = mid.get();
            it->second = std::move(mid);
            stats_.nodes_count++;
            pos += m;
            if (pos == seq.size()) return mid_ptr;

            auto leaf = std::make_unique<Node>();
            leaf->id = next_node_id_++;
            leaf->kv_variant = kv_variant;
            leaf->parent = mid_ptr;
            leaf->edge.assign(seq.begin() + (std::ptrdiff_t)pos, seq.end());
            leaf->depth = mid_ptr->depth + (int)leaf->edge.size();
            Node* leaf_ptr = leaf.get();
            const uint64_t new_ck = child_key(leaf->edge[0], kv_variant, false);
            mid_ptr->children.emplace(new_ck, std::move(leaf));
            stats_.nodes_count++;
            return leaf_ptr;
        }
        return cur;
    }

    void walk_prefix_locked(const std::vector<uint64_t>& seq, int kv_variant,
                            Node*& best_ram, int& best_ram_depth,
                            Node*& best_disk, int& best_disk_depth,
                            bool& exact_match) const {
        best_ram = nullptr;
        best_ram_depth = 0;
        best_disk = nullptr;
        best_disk_depth = 0;
        exact_match = false;
        Node* cur = root_.get();
        size_t pos = 0;
        while (pos < seq.size()) {
            const uint64_t ck = child_key(seq[pos], kv_variant, cur->is_root);
            auto it = cur->children.find(ck);
            if (it == cur->children.end()) return;
            Node* child = it->second.get();
            size_t m = 0;
            const size_t lim = std::min(child->edge.size(), seq.size() - pos);
            while (m < lim && child->edge[m] == seq[pos + m]) ++m;
            if (m < child->edge.size()) return;
            cur = child;
            pos += m;
            if (cur->has_ram_ckpt && cur->depth > best_ram_depth) {
                best_ram = cur;
                best_ram_depth = cur->depth;
            }
            if (!cur->disk_path.empty() && cur->depth > best_disk_depth) {
                best_disk = cur;
                best_disk_depth = cur->depth;
            }
        }
        exact_match = (pos == seq.size() && cur->has_ram_ckpt);
    }

    void remove_disk_file_locked(Node* n, bool is_supersede) {
        if (!n || n->disk_path.empty()) return;
        std::error_code ec;
        std::filesystem::remove(n->disk_path, ec);
        if (stats_.disk_bytes_used >= n->disk_bytes) stats_.disk_bytes_used -= n->disk_bytes;
        else stats_.disk_bytes_used = 0;
        n->disk_path.clear();
        n->disk_bytes = 0;
        if (is_supersede) stats_.disk_superseded++;
        else stats_.disk_evictions++;
    }

    void collect_disk_nodes_locked(Node* n, std::vector<Node*>& out) const {
        if (!n) return;
        if (!n->disk_path.empty()) out.push_back(n);
        for (const auto& kv : n->children) collect_disk_nodes_locked(kv.second.get(), out);
    }

    void collect_disk_count_locked(const Node* n, size_t& out) const {
        if (!n) return;
        if (!n->disk_path.empty()) ++out;
        for (const auto& kv : n->children) collect_disk_count_locked(kv.second.get(), out);
    }

    // Smart eviction: protects root, branch fork nodes (children.size() > 1), newest node, and 3 freshest checkpoints.
    void evict_disk_if_needed_locked(const Node* keep_node) {
        if (disk_budget_bytes_ == 0ULL || stats_.disk_bytes_used <= disk_budget_bytes_) return;
        std::vector<Node*> nodes;
        collect_disk_nodes_locked(root_.get(), nodes);
        if (nodes.size() <= 1u) return;

        // Sort newest-first to identify top-3 freshest turns to protect
        std::sort(nodes.begin(), nodes.end(),
                  [](const Node* a, const Node* b) { return a->last_use > b->last_use; });
        const size_t protect_fresh = std::min<size_t>(3u, nodes.size());

        // Pass 1: evict oldest non-fork, non-fresh nodes first
        for (int pass = 0; pass < 2 && stats_.disk_bytes_used > disk_budget_bytes_; ++pass) {
            for (size_t i = nodes.size(); i > 0 && stats_.disk_bytes_used > disk_budget_bytes_; --i) {
                Node* cand = nodes[i - 1];
                if (cand == keep_node || cand->is_root || cand->disk_path.empty()) continue;
                if (pass == 0) {
                    if (i - 1 < protect_fresh) continue;       // protect 3 freshest turns
                    if (cand->children.size() > 1u) continue;  // protect branch forks
                }
                remove_disk_file_locked(cand, false);
            }
        }
    }

    mutable std::mutex mu_;
    std::unique_ptr<Node> root_;
    uint64_t next_node_id_ = 1;
    uint64_t clock_ = 0;
    std::deque<TurnAnchor> recent_anchors_;
    std::string disk_dir_;
    bool disk_enabled_ = false;
    int min_disk_tokens_ = 4096;
    uint64_t disk_budget_bytes_ = 0;
    Stats stats_{};
};

}  // namespace strata::nemochonk
