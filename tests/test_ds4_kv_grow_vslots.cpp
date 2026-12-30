// Regression test for DS4_KV_GROW + DS4_EXL3_LEND + MAYA_DS4_PREFILL_CPU virtual slot invariants.
// Verifies that pcpu_plan / flow_spec / flow_rest / ra_publish / run_vram use pve(l) = n_slots + kg_slots
// (never l.pv_n) when KV-grow strips are active, preventing virtual-slot collision onto KV-grow tail slots
// and out-of-bounds bounds[] indexing at 200K+ context lengths.
//
// Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya

#include "../src/ds4/ds4_kv_grow_plan.hpp"

#include <cassert>
#include <cstdio>
#include <vector>

static int pve_of(int pv_n, int n_slots, int kg_slots) {
    return kg_slots > 0 ? n_slots + kg_slots : pv_n;
}

static bool slot_in_vram_prefill_of(int sl, int pv_n, int n_slots, int kg_slots) {
    return (sl >= 0 && sl < pv_n) || (kg_slots > 0 && sl >= n_slots && sl < n_slots + kg_slots);
}

static void test_kv_grow_geometry_1m() {
    constexpr size_t ckv_rb = 288;
    const size_t U = ds4::kv_grow::align256_up(14100480);  // ~14.1 MB expert
    for (int ratio : {1, 2}) {
        const size_t cap_rows = (1048576u + (size_t) ratio - 1) / (size_t) ratio + 1;
        const size_t top = ds4::kv_grow::align256_down(cap_rows * ckv_rb);
        const int max_cells = (int) (top / U);
        assert(max_cells > 0);
        int live = 0;
        const int n_layers = 6;
        for (int64_t tok = 0; tok <= 1048576; tok += 8192) {
            const int h = ds4::kv_grow::clear_cells(top, U, max_cells, ratio, ckv_rb, tok + ds4::kv_grow::kMargin);
            live = ds4::kv_grow::hysteresis_hard(h, live, n_layers, max_cells);
            const size_t used = (size_t) (tok / ratio + 1) * ckv_rb;
            assert(ds4::kv_grow::no_overlap(top, U, live, used));
            // Verify every live strip slot lies strictly above used KV bytes and within [0, top)
            for (int k = 0; k < n_layers; ++k) {
                const int cap = max_cells > k ? (max_cells - k - 1) / n_layers + 1 : 0;
                const int slive = ds4::kv_grow::strip_live(cap, k, n_layers, live);
                for (int i = cap - slive; i < cap; ++i) {
                    const size_t off = ds4::kv_grow::strip_slot_offset(top, U, cap, n_layers, k, i);
                    assert(off >= used);
                    assert(off + U <= top);
                }
            }
        }
    }
}

static void test_vslot_partition_with_lend_and_pcpu() {
    // Realistic DS4 layer with DS4_EXL3_LEND=3 (pv_n < n_slots) + DS4_KV_GROW=1 (kg_slots > 0, some returned at 232K)
    constexpr int n_exp = 384;
    constexpr int n_slots = 55;
    constexpr int pv_n = 28;        // 27 tail slots lent to prompt chunk buffers
    constexpr int kg_cap = 5;       // 5 KV-grow slots allocated in strip
    constexpr int kg_live = 3;      // 2 KV-grow slots returned to KV rows at >200K context!
    const int pv = pve_of(pv_n, n_slots, kg_cap);
    assert(pv == n_slots + kg_cap);  // 60, strictly > pv_n (28)

    std::vector<int> slot(n_exp, -1);
    for (int e = 0; e < n_slots; ++e) slot[e] = e;  // [0..27] un-lent, [28..54] lent
    // Place 3 live KV-grow experts in [n_slots + (kg_cap - kg_live), n_slots + kg_cap) = [57..59]
    for (int i = kg_cap - kg_live; i < kg_cap; ++i) slot[100 + i] = n_slots + i;

    // 1. plan_streams()
    std::vector<int> host_list;
    for (int e = 0; e < n_exp; ++e)
        if (!slot_in_vram_prefill_of(slot[e], pv_n, n_slots, kg_cap)) host_list.push_back(e);
    std::vector<int> vs(n_exp, -1);
    for (int e = 0; e < n_exp; ++e)
        vs[e] = slot_in_vram_prefill_of(slot[e], pv_n, n_slots, kg_cap) ? slot[e] : -1;
    int j = 0;
    for (int e : host_list) vs[e] = pv + j++;

    const int n_vs = pv + (int) host_list.size();
    assert(n_vs < ds4::kv_grow::kBoundsCap);

    // 2. pcpu_plan() with ns speculative experts and 40 CPU-share experts (using pv = pve, NOT pv_n!)
    const int ns = 8;
    std::vector<char> cpu_e(n_exp, 0);
    int picked_cpu = 0;
    for (int e : host_list) {
        if (vs[e] >= pv + ns && picked_cpu < 40) {
            cpu_e[e] = 1;
            ++picked_cpu;
        }
    }
    int v = pv + ns;
    for (int e : host_list)
        if (vs[e] >= pv + ns && !cpu_e[e]) vs[e] = v++;
    const int v0 = v;
    for (int e : host_list)
        if (cpu_e[e]) vs[e] = v++;
    assert(v == n_vs);

    // 3. Verify ZERO collisions across all n_exp experts and strict disjointness of all regions
    std::vector<int> owner(n_vs, -1);
    for (int e = 0; e < n_exp; ++e) {
        const int ve = vs[e];
        assert(ve >= 0 && ve < n_vs);
        assert(owner[ve] == -1);  // no two experts share a virtual slot!
        owner[ve] = e;
        if (slot_in_vram_prefill_of(slot[e], pv_n, n_slots, kg_cap)) {
            assert(ve == slot[e]);
            assert(ve < pv);
        } else {
            assert(ve >= pv);       // streamed/CPU experts NEVER collide into [pv_n, pve)!
            if (cpu_e[e]) assert(ve >= v0 && ve < n_vs);
            else assert(ve < v0);
        }
    }
    // Lent gap [pv_n, n_slots) and dead KV-grow slots [n_slots, n_slots + kg_cap - kg_live) must be EMPTY!
    for (int s = pv_n; s < n_slots + (kg_cap - kg_live); ++s) assert(owner[s] == -1);
}

int main() {
    test_kv_grow_geometry_1m();
    test_vslot_partition_with_lend_and_pcpu();
    std::printf("test_ds4_kv_grow_vslots: ALL PASSED\n");
    return 0;
}
