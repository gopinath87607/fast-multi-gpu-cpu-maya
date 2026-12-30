#pragma once

#include <cstddef>
#include <unordered_map>
#include <vector>

namespace maya::ds4 {

// Compact a device's batched (addr, val) table updates in-place with last-write-wins semantics so every target
// vram_tab/rh_tab address appears at most once per tab_set_kernel launch.  tab_set_kernel runs all pairs in parallel
// across GPU threads without intra-launch ordering; duplicate addresses in one batch are a GPU write-write data race
// (e.g. a recent slot mapped in loop 2 and evicted in loop 3 of the same rc_tick can let the non-zero pointer beat 0).
inline void compact_table_updates(std::vector<unsigned long long>& pairs) {
    const size_t n = pairs.size() / 2;
    if (n <= 1) return;
    if (n <= 64) {
        size_t out = 0;
        for (size_t i = 0; i < n; ++i) {
            const unsigned long long addr = pairs[i * 2];
            const unsigned long long val = pairs[i * 2 + 1];
            bool updated = false;
            for (size_t j = 0; j < out; ++j) {
                if (pairs[j * 2] == addr) {
                    pairs[j * 2 + 1] = val;
                    updated = true;
                    break;
                }
            }
            if (!updated) {
                pairs[out * 2] = addr;
                pairs[out * 2 + 1] = val;
                ++out;
            }
        }
        pairs.resize(out * 2);
        return;
    }
    std::unordered_map<unsigned long long, size_t> pos;
    pos.reserve(n);
    size_t out = 0;
    for (size_t i = 0; i < n; ++i) {
        const unsigned long long addr = pairs[i * 2];
        const unsigned long long val = pairs[i * 2 + 1];
        auto [it, inserted] = pos.emplace(addr, out);
        if (inserted) {
            pairs[out * 2] = addr;
            pairs[out * 2 + 1] = val;
            ++out;
        } else {
            pairs[it->second * 2 + 1] = val;
        }
    }
    pairs.resize(out * 2);
}

// A spare is publishable only after the source read and every member's transfer (including its wait) succeeded.
// Callers own all buffers until this returns; failure never means that the spare contains a complete expert.
template<class Read, class Copy>
bool prepare_cache_swap(int members, Read&& read, Copy&& copy) {
    if (!read()) return false;
    for (int member = 0; member < members; ++member)
        if (!copy(member)) return false;
    return true;
}

// Retire a failed completion at the same between-window point as a successful one. The active mappings and both
// spares remain owned by their original experts; only the pending reservation is released, allowing a later retry.
// A device's table inputs between windows (tick_flush): `slots` host-mapped inputs used in turn, each with its own
// event, recorded on the layer stream right after the tab_set that reads it.  The input taken next is overwritten
// only once its own last reader is done: `done(k)` (the event's query: 0 done or never recorded, 1 not yet, -1 an
// error), then, not yet, `wait(k)` (the event's wait: false an error).  A tick after a window finds that tab_set long
// done (the window ran after it on the same stream), so the host waits for nothing - where waiting for the whole
// stream (v1.1.69) put a host wait on a GPU the window's own end never waited for (#1086, #1027).  -1: an error.
template<class Done, class Wait>
int take_table_input(int& next, int slots, Done&& done, Wait&& wait) {
    const int k = next;
    next = (k + 1) % slots;
    const int q = done(k);
    if (q == 0) return k;
    if (q == 1 && wait(k)) return k;
    return -1;
}

inline bool discard_failed_cache_swap(bool ready, bool& pending, int& incoming, int& inflight) {
    if (ready) return false;
    pending = false;
    incoming = -1;
    --inflight;
    return true;
}

}  // namespace maya::ds4
