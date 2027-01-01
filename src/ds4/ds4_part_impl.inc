// src/ds4/ds4_part_impl.inc - inside Model::Impl: the pool.  Two PCs run one model: the front (the PC the server
// talks to) runs the trunk's layers [0, K), the part server the layers [K, nl), the head, the sampling and the DSpark
// drafter.  Every window's and chunk's rows leaving layer K - 1 (the hand-off a layer split passes between GPUs: the
// streams, pre, the index picks and the candidates, F32 as computed - bit for bit what the next layer would read on
// one PC) go to the part with the new rows of the KV sources its layers read; the part sends back what the front needs
// (a sampled token, a verify's verdict and the next round's drafts).  Each side keeps its own layers' state; every
// call that changes the state (windows, runs of chunks, a verify's undo, checkpoints, restore points, reset) is made on
// both, in order, so the two halves always hold the same positions.  A link that fails or times out: the front drops
// it, reads the conversation again through all its layers (it keeps the whole model) and finishes the request alone.
//
// One conversation (--parallel 1); no pictures, no slots and no log-probabilities through the link (each falls back).

// ---- state
int part_lo = 0, part_hi = 1 << 30;   // the trunk layers this process runs now (a front with a live link: [0, K))
bool part_srv = false;                // this process is a part server
bool front_only = false;              // a front that holds only its own layers (MAYA_MIXED_FRONT): no fallback
std::unique_ptr<part::Conn> pc;       // a front's link to its part (null or closed: none)
std::string part_host;
int part_port = 0, part_k = 0;
bool part_failed = false;   // a front: the link failed under the last call
bool part_pending = false;  // a front: the link failed between calls - the conversation must be read again here
bool front_dead = false;    // a MAYA_MIXED_FRONT front whose link failed: it cannot go on (broken(): the engine ends)
bool part_defer = false;    // a front: forward() keeps its window's frame in part_w (verify sends it)
int part_timeout_ms = 20000;
part::Writer part_w;
double part_net_ms = 0, part_wait_ms = 0, part_local_ms = 0;   // a front: time sending; waiting for replies; own layers
double part_remote_ms = 0;   // a front: the part's own time on the calls it answered (it says so in each answer)
double part_busy_ms = 0;     // a part: its time on the calls since its last answer
double part_busy_total = 0;
int64_t part_waits = 0, part_pre_hits = 0;
int64_t part_rounds = 0, part_tx_bytes = 0;
// DS4_POOL_PROF (a part server): every step of a call waits for the GPU and adds its time to a slot; the session's end
// prints them (the waits cost a little - for measuring only)
bool pp_on = false;
double pp_t = 0, pp_ms[16] = {};
int64_t pp_n[16] = {};
int pp_redirect = -1;   // (a run of chunks: every step into its own slot)
void pp_mark(int s) {
    if (!pp_on) return;
    cudaDeviceSynchronize();
    const double t = now_ms();
    const int k = pp_redirect >= 0 ? pp_redirect : s;
    pp_ms[k] += t - pp_t;
    ++pp_n[k];
    pp_t = t;
}
struct PartSrc {
    int sidx = -1;
};
std::vector<PartSrc> part_srcs;   // the KV sources before K that layers from K on read
// a front's run of chunks: two pinned slots, a sender thread
struct PartTxJob {
    int k = 0, sl = 0, hdr_idx = 0;
    size_t raw_wire = 0, h_off = 0, h_floats = 0, tail_bytes = 0;
    bool bf16 = false;
};
struct PartTx {
    uint8_t* slot[2] = {nullptr, nullptr};
    size_t cap = 0;
    cudaEvent_t ev[2] = {nullptr, nullptr};
    std::mutex mu;
    std::condition_variable cv;
    std::deque<PartTxJob> q;
    std::vector<std::vector<uint8_t>> hdr;  // a header a chunk
    std::atomic<int> busy[2];
    std::atomic<bool> bad{false};
    bool done = false;
    std::thread th;
    std::string err;
    int dev_id = 0;
    double send_ms = 0;
    bool shm = false;   // the slots are the shared block's (pshm): the part copies the rows out of them itself
} ptx;
// Protocol v2 capability bits (negotiated in kHello; 0 for v1 peers = 100% wire-compatible)
static constexpr uint32_t kPoolCapTrim   = 1u << 0;  // omit unused cand / topk / ik per frame (bit-exact)
static constexpr uint32_t kPoolCapBf16   = 1u << 1;  // pack hand-off h + taps as BF16 over TCP (opt-in)
static constexpr uint32_t kPoolCapVision = 1u << 2;  // mirror image token spans (kImages) for remote bias_vl routing
static constexpr uint32_t kPoolCapTurbo  = 1u << 3;  // mirror live route turbo settings (kTurbo) to remote part layers
static constexpr uint8_t kHandH    = 1u << 0;
static constexpr uint8_t kHandPre  = 1u << 1;
static constexpr uint8_t kHandTopk = 1u << 2;
static constexpr uint8_t kHandCand = 1u << 3;
static constexpr uint8_t kHandBf16 = 1u << 4;
uint32_t part_caps = 0;
int64_t part_idle_settled = 0;
std::vector<float> prx_h_f32[2];   // part server: unpacked F32 hand-off buffer when kHandBf16 is set
// DS4_POOL_PIPESPEC: full-window speculative pipeline overlap for --parallel 1 (100% lossless)
std::atomic<bool> pspec_abort{false};
bool pspec_in_fwd = false;
int pspec_il_done = 0;
struct PipeSpec {
    bool ready = false;
    int64_t p0 = 0;
    int T = 0;
    int tk[kWin] = {};
    double pending_overlap_ms = 0;
    int draft_y = -1;
    std::vector<int> draft_full;
    int64_t launched = 0, aborts = 0, hits_full = 0, hits_part = 0, discards = 0;
    int64_t src_ngram = 0, src_draft = 0;
    double overlap_ms = 0, abort_ms = 0;
} pspec;
static bool part_trim_env() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_POOL_TRIM");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}
static bool part_bf16_env() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_POOL_BF16");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}
static bool part_bf16_srv_ok() {
    static const bool ok = [] {
        const char* e = std::getenv("DS4_POOL_BF16");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return ok;
}
static bool part_idle_settle() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_POOL_IDLE_SETTLE");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}
static bool pspec_on() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_POOL_PIPESPEC");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}
static bool pspec_exact() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_POOL_PIPESPEC_EXACT");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}
static int pspec_min_pm() {
    static const int v = [] {
        const char* e = std::getenv("DS4_POOL_PIPESPEC_MIN_PM");
        return e != nullptr ? std::clamp(std::atoi(e), 1, kWin) : 3;
    }();
    return v;
}
static int pspec_pace_depth() {
    static const int v = [] {
        const char* e = std::getenv("DS4_POOL_PIPESPEC_PACE");
        return e != nullptr ? std::clamp(std::atoi(e), 0, 4) : 1;
    }();
    return v;
}
static int pspec_min_ngram() {
    static const int v = [] {
        const char* e = std::getenv("DS4_POOL_PIPESPEC_NGRAM");
        return e != nullptr ? std::clamp(std::atoi(e), 2, 8) : 4;
    }();
    return v;
}
static void pack_f32_to_bf16(uint16_t* dst, const float* src, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t u;
        std::memcpy(&u, src + i, 4);
        if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u)
            u |= 0x00400000u;
        else
            u += 0x7fffu + ((u >> 16) & 1u);   // round-to-nearest-even
        dst[i] = (uint16_t) (u >> 16);
    }
}
static void unpack_bf16_to_f32(float* dst, const uint16_t* src, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const uint32_t u = (uint32_t) src[i] << 16;
        std::memcpy(dst + i, &u, 4);
    }
}
// a front and its part on one PC: the block of host memory both map (the front: created and pinned; the part: opened)
part::Shm pshm;
static bool part_trace() {   // MAYA_MIXED_TRACE=1: a line a prompt run on each side (where its time went)
    static const bool on = std::getenv("MAYA_MIXED_TRACE") != nullptr && std::atoi(std::getenv("MAYA_MIXED_TRACE")) != 0;
    return on;
}
// a part server's input: the frame being read, its sources' rows and its hand-off rows
struct PartRows {
    std::vector<uint8_t> buf;
    struct S {
        int sidx;
        int64_t g_first;
        int ng;
        const uint8_t *ckv, *ik;
    };
    std::vector<S> src;
    const uint8_t* hand = nullptr;
    const uint8_t* taps = nullptr;
    int T = 0, r0 = 0;   // the hand-off's rows: [r0, T) of the window / chunk
    int tap_nr = 0;      // front-computed DSpark tap rows (< part_lo)
    int k = -1;
    uint8_t hmask = kHandH | kHandPre | kHandTopk | kHandCand;
};
const PartRows* part_cur = nullptr;
const FeedPlan* part_plan_force = nullptr;
// a part server's chunks: frames the reader thread queued (k -1: the front's run ended; -2: the link closed)
std::mutex prx_mu;
std::condition_variable prx_cv;
std::deque<std::unique_ptr<PartRows>> prx_chunks;
std::deque<std::pair<uint32_t, std::vector<uint8_t>>> prx_ops;
std::unique_ptr<PartRows> prx_hold[2];
std::vector<std::vector<uint8_t>> prx_pool;   // frames' buffers to use again (a chunk's rows: hundreds of MB)
bool prx_run = false;                         // a run of chunks is being read (the reader holds back past two waiting)
double prx_wait_ms = 0, prx_copy_ms = 0;      // a run: waiting for the front's rows; copying them out of the block
void prx_recycle(std::unique_ptr<PartRows>& f) {   // (prx_mu held)
    if (f != nullptr && f->buf.capacity() > (1u << 20) && prx_pool.size() < 4) prx_pool.push_back(std::move(f->buf));
    f.reset();
}
// pre-drafting: the part drafts the next round right after a verify, with the last draft call's arguments
struct DraftArgs {
    bool set = false;
    float t = 0, tp = 1, mp = 0, conf_min = 0, cum_min = 0;
    int tk = 0, max_n = 0, min_n = 0;
    uint64_t seed = 0, counter = 0;
    bool same(const DraftArgs& o, bool counter_too) const {
        return set && o.set && t == o.t && tp == o.tp && mp == o.mp && conf_min == o.conf_min && cum_min == o.cum_min &&
               tk == o.tk && max_n == o.max_n && min_n == o.min_n && seed == o.seed && (!counter_too || counter == o.counter);
    }
};
DraftArgs part_dargs;   // the part: the last draft()'s; the front: the args its pre-draft was made with
struct PreDraft {
    bool have = false, q = false;
    int y = -1;
    std::vector<int> d;
    std::vector<float> c;
} part_pre;

// ---- common
bool away(int il) const { return il < g.nl && (il < part_lo || il >= part_hi); }
// a part server leaves the front's layers' dense weights on disk (~5 GB of VRAM for experts; MAYA_POOL_SKIP_DENSE=0:
// loads them)
static bool part_skip_dense() {
    static const bool on = [] {
        const char* e = std::getenv("MAYA_POOL_SKIP_DENSE");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}
bool part_link() const { return pc != nullptr && pc->ok() && part_hi < g.nl; }
bool part_trim() const { return (part_caps & kPoolCapTrim) != 0; }
bool part_bf16() const { return (part_caps & kPoolCapBf16) != 0; }
bool part_v2_hdr() const { return (part_caps & (kPoolCapTrim | kPoolCapBf16)) != 0; }
bool part_need_topk() const {
    const int K = part_srv ? part_lo : part_hi;
    for (int il = K; il < g.nl; ++il) {
        if (L[(size_t) il].ratio <= 0) continue;
        return !L[(size_t) il].ix_src;
    }
    return false;
}
bool part_need_cand() const {
    const int K = part_srv ? part_lo : part_hi;
    for (int il = K; il < g.nl; ++il)
        if (L[(size_t) il].uses_cand) return true;
    return false;
}
bool part_need_ik(int sidx) const {
    const int K = part_srv ? part_lo : part_hi;
    for (int il = K; il < g.nl; ++il)
        if (L[(size_t) il].ix_src && L[(size_t) il].ik_src == sidx) return true;
    return false;
}
bool part_send_ik(int sidx, int dev) const {
    return srcs[(size_t) sidx].ik[(size_t) dev] != nullptr && (!part_trim() || part_need_ik(sidx));
}
uint8_t part_hand_mask(int64_t p0, int T) const {
    uint8_t m = kHandH | kHandPre;
    if (!part_trim() || part_need_topk()) m |= kHandTopk;
    const bool cand_ctx = g.cand_blk > 0 && g.cand_topk > 0 &&
                          (p0 + T + (int64_t) g.cand_blk - 1) / g.cand_blk > g.cand_topk;
    if (!part_trim() || (part_need_cand() && cand_ctx)) m |= kHandCand;
    if (part_bf16()) m |= kHandBf16;
    return m;
}
size_t part_hand_part_row(int i, uint8_t mask) const {
    switch (i) {
    case 0: return (mask & kHandH) ? (size_t) g.hc * g.dim * ((mask & kHandBf16) ? 2u : 4u) : 0u;
    case 1: return (mask & kHandPre) ? (size_t) 8 * 4 : 0u;
    case 2: return (mask & kHandTopk) ? topk_stride() * 4 : 0u;
    case 3: return (mask & kHandCand) ? cand_stride() * 4 : 0u;
    default: return 0u;
    }
}
size_t part_hand_row_mask(uint8_t mask) const {
    return part_hand_part_row(0, mask) + part_hand_part_row(1, mask) +
           part_hand_part_row(2, mask) + part_hand_part_row(3, mask);
}
size_t part_hand_row_max() const {
    return (size_t) g.hc * g.dim * 4 + 8 * 4 + topk_stride() * 4 + cand_stride() * 4;
}
size_t part_hand_row() const {
    return part_hand_row_mask(part_hand_mask(o.max_context, 0));
}
void part_src_list(int K) {
    part_srcs.clear();
    for (size_t s = 0; s < srcs.size(); ++s) {
        if (srcs[s].layer >= K) continue;
        bool used = false;
        for (int il = K; il < g.nl; ++il) used = used || L[(size_t) il].src == (int) s || L[(size_t) il].ik_src == (int) s;
        if (used) part_srcs.push_back({(int) s});
    }
}
// a run's / window's rows of the sources: g_first, ng of source s for positions [p0, p0 + T)
void part_src_rows(int s, int64_t p0, int T, int64_t& g_first, int& ng) const {
    const Src& sr = srcs[(size_t) s];
    g_first = p0 / sr.ratio;
    ng = (int) std::max<int64_t>(0, (p0 + T) / sr.ratio - g_first);
}
// DSpark target layers computed on the front (< split K) whose taps must ship with windows / last chunk
int part_tap_count() const {
    if (g.n_mtp == 0) return 0;
    const int K = part_srv ? part_lo : part_hi;
    int n = 0;
    for (int il : g.d_targets)
        if (il < K) ++n;
    return n;
}
// pack front-computed DSpark tap rows from h_taps into dst (syncing any other GPU that wrote them)
bool part_taps_pack(uint8_t* dst, int tap_nr, int synced_dev, std::string& err, bool bf16 = false) {
    if (tap_nr <= 0 || h_taps == nullptr) return true;
    const size_t nt = g.d_targets.size(), D = (size_t) g.dim;
    int cur_id = -1;
    for (size_t j = 0; j < nt; ++j) {
        const int il = g.d_targets[j];
        if (il >= part_hi) continue;
        const int td = L[(size_t) il].dev;
        if (td != synced_dev) {
            if (cur_id < 0) cudaGetDevice(&cur_id);
            cudaSetDevice(devs[(size_t) td].id);
            CK(cudaStreamSynchronize(devs[(size_t) td].st));
        }
    }
    if (cur_id >= 0) cudaSetDevice(cur_id);
    for (int r = 0; r < tap_nr; ++r) {
        for (size_t j = 0; j < nt; ++j) {
            if (g.d_targets[j] >= part_hi) continue;
            const float* src = h_taps + ((size_t) r * nt + j) * D;
            if (bf16) {
                pack_f32_to_bf16((uint16_t*) dst, src, D);
                dst += D * 2;
            } else {
                std::memcpy(dst, src, D * 4);
                dst += D * 4;
            }
        }
    }
    return true;
}
// the header of a rows block (sources, then the hand-off of T rows or none, then front DSpark taps if any) and its wire bytes
size_t part_rows_hdr(part::Writer& w, int64_t p0, int T, bool hand, int dev, int r0 = 0, int tap_nr = 0,
                     uint8_t* out_mask = nullptr, size_t* out_d2h = nullptr, size_t* out_h_off = nullptr,
                     size_t* out_h_floats = nullptr) const {
    const uint8_t hmask = part_hand_mask(p0, T);
    if (out_mask != nullptr) *out_mask = hmask;
    size_t raw_src = 0;
    w.put<uint32_t>((uint32_t) part_srcs.size());
    for (const PartSrc& ps : part_srcs) {
        const Src& sr = srcs[(size_t) ps.sidx];
        int64_t gf;
        int ng;
        part_src_rows(ps.sidx, p0, T, gf, ng);
        const bool hc = sr.ckv[(size_t) dev] != nullptr, hi = part_send_ik(ps.sidx, dev);
        w.put<int32_t>(ps.sidx);
        w.put<int64_t>(gf);
        w.put<int32_t>(ng);
        w.put<uint8_t>(hc ? 1 : 0);
        w.put<uint8_t>(hi ? 1 : 0);
        raw_src += (size_t) ng * ((hc ? ckv_rb() : 0) + (hi ? ik_rb() : 0));
    }
    w.put<int32_t>(hand ? T : 0);
    w.put<int32_t>(hand ? r0 : 0);
    const int nt_front = part_tap_count();
    if (nt_front > 0) w.put<int32_t>(tap_nr);
    if (part_v2_hdr()) w.put<uint8_t>(hmask);
    const size_t hand_wire = hand ? (size_t) (T - r0) * part_hand_row_mask(hmask) : 0u;
    const size_t hand_d2h = hand ? (size_t) (T - r0) * part_hand_row_mask((uint8_t) (hmask & ~kHandBf16)) : 0u;
    const size_t tap_elem = (hmask & kHandBf16) ? 2u : 4u;
    const size_t tap_bytes = (nt_front > 0 && tap_nr > 0) ? (size_t) tap_nr * (size_t) nt_front * (size_t) g.dim * tap_elem : 0u;
    if (out_h_off != nullptr) *out_h_off = raw_src;
    if (out_h_floats != nullptr) *out_h_floats = (hand && (hmask & kHandH)) ? (size_t) (T - r0) * (size_t) g.hc * (size_t) g.dim : 0u;
    if (out_d2h != nullptr) *out_d2h = raw_src + hand_d2h + tap_bytes;
    return raw_src + hand_wire + tap_bytes;
}
// the raw bytes after it, from device dev into dst on stream s: each source's KV rows, its index keys, then the enabled
// parts of the hand-off in device F32 layout (x: the window's or the chunk's buffers)
bool part_rows_d2h(uint8_t* dst, int64_t p0, int T, const Xfer* hand, int dev, cudaStream_t s, std::string& err,
                   int r0 = 0, uint8_t hmask = kHandH | kHandPre | kHandTopk | kHandCand) {
    for (const PartSrc& ps : part_srcs) {
        const Src& sr = srcs[(size_t) ps.sidx];
        int64_t gf;
        int ng;
        part_src_rows(ps.sidx, p0, T, gf, ng);
        if (ng <= 0) continue;
        if (sr.ckv[(size_t) dev] != nullptr) {
            CK(cudaMemcpyAsync(dst, sr.ckv[(size_t) dev] + (size_t) gf * ckv_rb(), (size_t) ng * ckv_rb(),
                               cudaMemcpyDeviceToHost, s));
            dst += (size_t) ng * ckv_rb();
        }
        if (part_send_ik(ps.sidx, dev)) {
            CK(cudaMemcpyAsync(dst, sr.ik[(size_t) dev] + (size_t) gf * ik_rb(), (size_t) ng * ik_rb(),
                               cudaMemcpyDeviceToHost, s));
            dst += (size_t) ng * ik_rb();
        }
    }
    if (hand != nullptr)
        for (int i = 0; i < hand->n; ++i) {   // (each enabled part's rows [r0, T))
            if (!(hmask & (1u << i))) continue;
            const size_t row = hand->bytes[i] / (size_t) T, n = (size_t) (T - r0) * row;
            CK(cudaMemcpyAsync(dst, (const uint8_t*) hand->src[i] + (size_t) r0 * row, n, cudaMemcpyDeviceToHost, s));
            dst += n;
        }
    return true;
}
// a part server: a rows block read from r (pointers into its frame)
bool part_rows_parse(part::Reader& r, PartRows& pr) {
    const uint32_t ns = r.get<uint32_t>();
    struct M {
        int sidx;
        int64_t gf;
        int ng;
        bool hc, hi;
    };
    std::vector<M> ms;
    for (uint32_t i = 0; i < ns && !r.bad; ++i) {
        M m;
        m.sidx = r.get<int32_t>();
        m.gf = r.get<int64_t>();
        m.ng = r.get<int32_t>();
        m.hc = r.get<uint8_t>() != 0;
        m.hi = r.get<uint8_t>() != 0;
        ms.push_back(m);
    }
    pr.T = r.get<int32_t>();
    pr.r0 = r.get<int32_t>();
    pr.tap_nr = 0;
    pr.taps = nullptr;
    const int nt_front = part_tap_count();
    if (nt_front > 0) pr.tap_nr = r.get<int32_t>();
    pr.hmask = part_v2_hdr() ? r.get<uint8_t>() : (uint8_t) (kHandH | kHandPre | kHandTopk | kHandCand);
    if (r.bad || pr.r0 < 0 || (pr.T > 0 && pr.r0 >= pr.T) || pr.tap_nr < 0 || pr.tap_nr > tap_cap) return false;
    pr.src.clear();
    for (const M& m : ms) {
        if (m.sidx < 0 || m.sidx >= (int) srcs.size()) return false;
        PartRows::S s{m.sidx, m.gf, m.ng, nullptr, nullptr};
        if (m.hc) s.ckv = r.bytes((size_t) m.ng * ckv_rb());
        if (m.hi) s.ik = r.bytes((size_t) m.ng * ik_rb());
        pr.src.push_back(s);
    }
    pr.hand = pr.T > 0 ? r.bytes((size_t) (pr.T - pr.r0) * part_hand_row_mask(pr.hmask)) : nullptr;
    if (nt_front > 0 && pr.tap_nr > 0) {
        const size_t tap_elem = (pr.hmask & kHandBf16) ? 2u : 4u;
        pr.taps = r.bytes((size_t) pr.tap_nr * (size_t) nt_front * (size_t) g.dim * tap_elem);
    }
    return !r.bad;
}
// a part server: the sources' rows of pr into this device's copies (before the first layer reads them), plus any front DSpark taps
bool part_src_h2d(const PartRows& pr, int di, cudaStream_t s, std::string& err) {
    for (const PartRows::S& x : pr.src) {
        Src& sr = srcs[(size_t) x.sidx];
        if (x.ng <= 0) continue;
        if (x.ckv != nullptr && sr.ckv[(size_t) di] != nullptr)
            CK(cudaMemcpyAsync(sr.ckv[(size_t) di] + (size_t) x.g_first * ckv_rb(), x.ckv, (size_t) x.ng * ckv_rb(),
                               cudaMemcpyHostToDevice, s));
        if (x.ik != nullptr && sr.ik[(size_t) di] != nullptr)
            CK(cudaMemcpyAsync(sr.ik[(size_t) di] + (size_t) x.g_first * ik_rb(), x.ik, (size_t) x.ng * ik_rb(),
                               cudaMemcpyHostToDevice, s));
    }
    if (pr.tap_nr > 0 && pr.taps != nullptr && h_taps != nullptr) {
        for (Dev& e : devs)
            if (e.ev_seed != nullptr) CK(cudaEventSynchronize(e.ev_seed));
        const size_t nt = g.d_targets.size(), D = (size_t) g.dim;
        const bool bf16 = (pr.hmask & kHandBf16) != 0;
        const uint8_t* q = pr.taps;
        for (int r = 0; r < pr.tap_nr; ++r) {
            for (size_t j = 0; j < nt; ++j) {
                if (g.d_targets[j] >= part_lo) continue;
                float* dst = h_taps + ((size_t) r * nt + j) * D;
                if (bf16) {
                    unpack_bf16_to_f32(dst, (const uint16_t*) q, D);
                    q += D * 2;
                } else {
                    std::memcpy(dst, q, D * 4);
                    q += D * 4;
                }
            }
        }
    }
    return true;
}
bool part_hand_h2d(const PartRows& pr, const Xfer& x, int T, cudaStream_t s, std::string& err) {
    if (pr.hand == nullptr || pr.T != T) {
        err = "pool: a hand-off of " + std::to_string(pr.T) + " rows for a window of " + std::to_string(T);
        return false;
    }
    const uint8_t* q = pr.hand;
    for (int i = 0; i < x.n; ++i) {
        if (!(pr.hmask & (1u << i))) continue;
        const size_t row = x.bytes[i] / (size_t) T, n = (size_t) (T - pr.r0) * row;
        if (i == 0 && (pr.hmask & kHandBf16)) {
            const size_t nf = n / 4;
            std::vector<float>& tmp = prx_h_f32[pr.k >= 0 ? (pr.k & 1) : 0];
            tmp.resize(nf);
            unpack_bf16_to_f32(tmp.data(), (const uint16_t*) q, nf);
            CK(cudaMemcpyAsync((uint8_t*) x.dst[0] + (size_t) pr.r0 * row, tmp.data(), n, cudaMemcpyHostToDevice, s));
            q += nf * 2;
        } else {
            CK(cudaMemcpyAsync((uint8_t*) x.dst[i] + (size_t) pr.r0 * row, q, n, cudaMemcpyHostToDevice, s));
            q += n;
        }
    }
    return true;
}

// ---- the front
bool part_send(uint32_t op, const part::Writer& w, const void* raw = nullptr, size_t nraw = 0) {
    if (!part_link()) return false;
    const double t0 = now_ms();
    const bool ok = pc->send_frame(op, w.b.data(), w.b.size(), raw, nraw);
    part_net_ms += now_ms() - t0;
    part_tx_bytes += (int64_t) (w.b.size() + nraw);
    if (!ok) part_lost("sending: " + pc->last_error());
    return ok;
}
// a reply: its status (0 ok, else the part's error, given in err)
bool part_reply(std::vector<uint8_t>& out, std::string& err, int timeout_ms = -1) {
    if (!part_link()) {
        err = "pool: no link";
        part_failed = true;
        return false;
    }
    const double t0 = now_ms();
    pc->set_timeout(timeout_ms > 0 ? timeout_ms : part_timeout_ms);
    uint32_t op = 0;
    const bool ok = pc->recv_frame(op, out);
    part_wait_ms += now_ms() - t0;
    if (!ok || op != part::kReply) {
        err = "pool: " + (ok ? std::string("an unexpected frame") : pc->last_error());
        part_lost(err);
        return false;
    }
    part::Reader r(out);
    const int32_t st = r.get<int32_t>();
    if (st != 0) {
        err = "pool: the part failed: " + r.str();
        part_lost(err);
        return false;
    }
    if (out.size() >= 12) {   // (the part's busy time, after the status: taken out here)
        double b = 0;
        std::memcpy(&b, out.data() + 4, 8);
        part_remote_ms += b;
        out.erase(out.begin() + 4, out.begin() + 12);
    }
    ++part_waits;
    return true;
}
// ---- PipeSpec helpers (DS4_POOL_PIPESPEC=1: overlap front L0..K-1 of Round R+1 with part verify of Round R)
bool pspec_can_run() const {
    return pspec_on() && !part_srv && part_link() && !par && !graphs_on && helper_n == 0 &&
           part_hi > 0 && part_hi < g.nl && !L.empty() && L[0].ring_bak2 != nullptr;
}
void pspec_sync_all_devs() {
    for (size_t di = 0; di < devs.size(); ++di) {
        cudaSetDevice(devs[di].id);
        cudaStreamSynchronize(devs[di].st);
        if (devs[di].st2 != nullptr) cudaStreamSynchronize(devs[di].st2);
        if (di < x3s_dev.size() && x3s_dev[di] != nullptr && x3s_dev[di]->cst != nullptr)
            cudaStreamSynchronize(x3s_dev[di]->cst);
    }
}
void pspec_clear_hits(int il_end) {
    const int lim = std::min(il_end, g.nl);
    for (int il = 0; il < lim; ++il) {
        if (away(il)) continue;
        for (int m = 0; m < L[(size_t) il].nm; ++m) member(L[(size_t) il], m).cpu_hits.clear();
    }
}
void pspec_reset() {
    pspec.ready = false;
    pspec.pending_overlap_ms = 0;
    pspec.draft_y = -1;
    pspec.draft_full.clear();
}
void pspec_discard() {
    if (!pspec.ready) return;
    pspec.ready = false;
    pspec.pending_overlap_ms = 0;
    ++pspec.discards;
    pspec_sync_all_devs();
    rollback_layers(pspec.p0, pspec.T, 0, part_hi);
    pspec_clear_hits(part_hi);
}
// Predict tokens starting at p1 = toks.size() assuming all Round R drafts are kept.
// Sources: (1) backward suffix n-gram match in toks[0..end), (2) leftover tokens in DSpark's last block.
bool pspec_guess(int y, int n_offered, int min_len, int* tk_out, int& T_out, int& src_kind) const {
    T_out = 0;
    src_kind = 0;
    const int64_t end = (int64_t) toks.size();
    const int max_T = (int) std::min<int64_t>({(int64_t) std::min(6, kWin), o.max_context - end});
    if (max_T < min_len || end < 2) return false;
    const int min_ng = pspec_min_ngram();
    // 1. Suffix n-gram backward search over up to last 32K tokens (most-recent tie-break; stop on >= 8)
    int best_ml = 0;
    int64_t best_j = -1;
    const int64_t lo = std::max<int64_t>(0, end - 32768);
    const int last_tok = toks[(size_t) (end - 1)];
    for (int64_t j = end - 2; j >= lo; --j) {
        if (toks[(size_t) j] != last_tok) continue;
        int ml = 1;
        const int cap = (int) std::min<int64_t>(16, j + 1);
        while (ml < cap && toks[(size_t) (j - ml)] == toks[(size_t) (end - 1 - ml)]) ++ml;
        if (ml > best_ml) {
            best_ml = ml;
            best_j = j;
            if (best_ml >= 8) break;
        }
    }
    const int ng_take = best_j >= 0 ? (int) std::min<int64_t>(max_T, (end - 1) - best_j) : 0;
    // 2. DSpark leftover tokens past n_offered (populated when keep < block size or MAYA_POOL_FULL_DRAFT=1)
    const int n_left = (pspec.draft_y == y && (int) pspec.draft_full.size() > n_offered)
                           ? std::min(max_T, (int) pspec.draft_full.size() - n_offered)
                           : 0;
    if (best_ml >= std::max(4, min_ng) && ng_take >= min_len) {
        for (int i = 0; i < ng_take; ++i) tk_out[i] = toks[(size_t) (best_j + 1 + i)];
        T_out = ng_take;
        src_kind = 1;
    } else if (n_left >= min_len) {
        for (int i = 0; i < n_left; ++i) tk_out[i] = pspec.draft_full[(size_t) (n_offered + i)];
        T_out = n_left;
        src_kind = 2;
    } else if (best_ml >= min_ng && ng_take >= min_len) {
        for (int i = 0; i < ng_take; ++i) tk_out[i] = toks[(size_t) (best_j + 1 + i)];
        T_out = ng_take;
        src_kind = 1;
    } else {
        return false;
    }
    for (int i = 0; i < T_out; ++i)
        if (tk_out[i] < 0 || tk_out[i] >= g.vocab) return false;
    return T_out >= min_len;
}
// the link is gone: the front takes every layer back; the conversation is read again before the next call uses it
void part_lost(const std::string& why) {
    if (pspec.ready) pspec_discard();
    if (pc != nullptr && part_hi < g.nl)
        std::fprintf(stderr, "ds4 pool: the link to the part failed (%s) - this PC runs every layer from here\n",
                     why.c_str());
    if (pc != nullptr) pc->close();
    if (!front_only) part_hi = 1 << 30;
    if (front_only && !front_dead) {
        front_dead = true;
        std::fprintf(stderr, "ds4 pool: MAYA_MIXED_FRONT: the second GPU's engine is gone (%s) - this engine holds only "
                             "layers 0-%d, so it ends after this request\n", why.c_str(), part_hi - 1);
    }
    part_failed = true;
    part_pending = true;
    part_pre.have = false;
    part_caps = 0;
}
bool part_connect(std::string& err) {
    pc = std::make_unique<part::Conn>();
    if (!pc->connect(part_host, part_port, 5000, err)) return false;
    pc->set_timeout(part_timeout_ms * 6);   // (the first answer: the part may still warm up)
    const uint32_t req_caps = (part_trim_env() ? kPoolCapTrim : 0u) | (part_bf16_env() ? kPoolCapBf16 : 0u) |
                              kPoolCapVision | kPoolCapTurbo;
    part::Writer w;
    w.put<uint32_t>(2);
    w.put<int32_t>(g.nl);
    w.put<int32_t>(g.dim);
    w.put<int32_t>(g.vocab);
    w.put<int64_t>(o.max_context);
    w.put<int32_t>(chunk);
    w.put<int32_t>(g.n_mtp);
    w.put<uint32_t>(req_caps);
    if (!pc->send_frame(part::kHello, w.b.data(), w.b.size())) {
        err = "pool: " + pc->last_error();
        return false;
    }
    uint32_t op = 0;
    std::vector<uint8_t> out;
    if (!pc->recv_frame(op, out) || op != part::kReply) {
        err = "pool: no answer to hello (" + pc->last_error() + ")";
        pc->close();
        return false;
    }
    part::Reader r(out);
    const int32_t st = r.get<int32_t>();
    const std::string msg = r.str();
    const int32_t K = r.get<int32_t>();
    if (st != 0 || r.bad || K <= 0 || K >= g.nl) {
        err = "pool: the part refused: " + msg;
        pc->close();
        return false;
    }
    if (front_only && K != part_hi) {
        err = "the part starts at layer " + std::to_string(K) + ", this front ends at " + std::to_string(part_hi);
        pc->close();
        return false;
    }
    part_caps = (r.at + 4 <= r.n) ? (r.get<uint32_t>() & req_caps) : 0u;
    part_k = K;
    part_hi = K;
    part_src_list(K);
    part_pending = false;
    part_failed = false;
    std::fprintf(stderr, "ds4 pool: layers 0-%d here, %d-%d, the head, sampling and the drafter on %s (%s); %zu KV "
                 "source(s) shipped, %zu bytes a row [v%d%s%s%s%s%s]\n",
                 K - 1, K, g.nl - 1, pc->peer().c_str(), msg.c_str(), part_srcs.size(), part_hand_row(),
                 part_v2_hdr() ? 2 : 1, part_trim() ? " trim" : "", part_bf16() ? " bf16" : "",
                 (part_caps & kPoolCapVision) ? " vision" : "", (part_caps & kPoolCapTurbo) ? " turbo" : "",
                 pspec_on() ? " pipespec" : "");
    if (turbo_live.active()) part_send_turbo();
    return true;
}
// forward()'s end on a front: the window's frame (its tokens, the sources' new rows, the hand-off) built - sent as
// kWin, or kept for verify (part_defer)
bool part_window_out(int64_t p0, int T, const int* tk, int logits_rows, int seed_rows, std::string& err) {
    const int dl = L[(size_t) part_hi - 1].dev;
    Dev& d = devs[(size_t) dl];
    cudaSetDevice(d.id);
    part::Writer w;
    w.put<int64_t>(p0);
    w.put<int32_t>(T);
    w.put<int32_t>(logits_rows);
    w.put<int32_t>(seed_rows);
    w.put_bytes(tk, (size_t) T * 4);
    const int nt_front = part_tap_count();
    const int tap_nr = (nt_front > 0 && h_taps != nullptr) ? T : 0;
    uint8_t hmask = 0;
    size_t raw_d2h = 0, h_off = 0, h_floats = 0;
    const size_t raw_wire = part_rows_hdr(w, p0, T, true, dl, 0, tap_nr, &hmask, &raw_d2h, &h_off, &h_floats);
    const bool bf16 = (hmask & kHandBf16) != 0;
    const size_t tap_bytes = (size_t) tap_nr * (size_t) nt_front * (size_t) g.dim * (bf16 ? 2u : 4u);
    const size_t at = w.b.size();
    w.b.resize(at + raw_d2h);
    const Xfer x = hand_xfer(nullptr, d, T, true);
    Xfer hx = x;   // (the device side of the hand-off: x.src)
    if (!part_rows_d2h(w.b.data() + at, p0, T, &hx, dl, d.st, err, 0, hmask)) return false;
    CK(cudaStreamSynchronize(d.st));
    if (tap_nr > 0 && !part_taps_pack(w.b.data() + at + (raw_d2h - tap_bytes), tap_nr, dl, err, bf16)) return false;
    if (bf16 && h_floats > 0) {
        uint8_t* base = w.b.data() + at;
        const size_t tail_off = h_off + h_floats * 4;
        const size_t tail_bytes = raw_d2h - tail_off;
        pack_f32_to_bf16((uint16_t*) (base + h_off), (const float*) (base + h_off), h_floats);
        if (tail_bytes > 0) std::memmove(base + h_off + h_floats * 2, base + tail_off, tail_bytes);
        w.b.resize(at + raw_wire);
    }
    part_local_ms += 0;
    if (part_defer) {
        part_w = std::move(w);
        return true;
    }
    if (!part_send(part::kWin, w)) {
        err = "pool: the link failed";
        return false;
    }
    return true;
}
bool part_verify(int y, const std::vector<int>& drafts, float temperature, float top_p, int top_k, float min_p,
                 uint64_t seed, uint64_t counter, int& accepted, int& next, std::string& err) {
    const int n = (int) std::min<size_t>(drafts.size(), (size_t) kWin - 1);
    const int T = n + 1;
    const int64_t p0 = pos;
    int tk[kWin];
    tk[0] = y;
    for (int i = 0; i < n; ++i) tk[i + 1] = drafts[(size_t) i];
    int T_use = T, n_use = n, T_spec = T;
    bool used_pspec = false;
    const double tv = now_ms();
    if (pspec.ready) {
        int pm = 0;
        if (pspec.p0 == p0)
            while (pm < T && pm < pspec.T && tk[pm] == pspec.tk[pm]) ++pm;
        const int min_pm = (pspec_exact() || T > 6) ? T : std::min(T, pspec_min_pm());
        if (pspec.p0 == p0 && pm >= min_pm) {
            used_pspec = true;
            T_use = pm;
            n_use = pm - 1;
            T_spec = pspec.T;
            pspec.ready = false;
            pspec.overlap_ms += pspec.pending_overlap_ms;
            pspec.pending_overlap_ms = 0;
            if (pm == T) ++pspec.hits_full;
            else ++pspec.hits_part;
            for (int t = 0; t < T_use; ++t) {
                toks.push_back(tk[t]);
                ctoks.push_back(ctok(p0 + t, tk[t]));
            }
            pos = p0 + T_use;
            st.tokens += T_use;
            part_defer = true;
            const bool wok = part_window_out(p0, T_use, tk, T_use, 0, err);
            part_defer = false;
            if (!wok) {
                pspec_sync_all_devs();
                rollback_layers(p0, T_spec, 0, part_hi);
                part_failed = true;
                return false;
            }
            cache_tick(T_use);
        } else {
            pspec_discard();
        }
    }
    if (!used_pspec) {
        part_defer = true;
        spec_win = true;
        const bool ok = forward(tk, T, T, err, 0);
        spec_win = false;
        part_defer = false;
        if (!ok) return false;
    }
    part_local_ms += now_ms() - tv;
    part::Writer w;
    w.put<float>(temperature);
    w.put<float>(top_p);
    w.put<int32_t>(top_k);
    w.put<float>(min_p);
    w.put<uint64_t>(seed);
    w.put<uint64_t>(counter);
    w.put_bytes(part_w.b.data(), part_w.b.size());
    if (!part_send(part::kVerify, w)) {
        err = "pool: the link failed";
        return false;
    }
    if (used_pspec && T_use < T_spec) {
        // Undo the unused tail [T_use, T_spec) while the part server runs verify on [0, T_use);
        // backups for [0, T_use) remain intact in ring_bak/c_snap/c_rows.
        rollback_layers(p0, T_spec, T_use, part_hi);
    }
    int m = 0;
    int tk1[kWin];
    int T1 = 0, src_kind = 0;
    const int min_guess_len = pspec_exact() ? 2 : std::max(1, pspec_min_pm());
    if (pspec_can_run() && pspec_guess(y, n_use, min_guess_len, tk1, T1, src_kind)) {
        ++pspec.launched;
        if (src_kind == 1) ++pspec.src_ngram;
        else ++pspec.src_draft;
        const int64_t p1 = p0 + T_use;
        swap_spec_bak(part_hi);   // Round R backups now safe in *2; active * holds Round R+1 backups
        struct RxRes {
            bool ok = false;
            uint32_t op = 0;
            std::vector<uint8_t> out;
            double wait_ms = 0, done_t = 0;
            std::string net_err;
        } rx;
        pc->set_timeout(part_timeout_ms);
        pspec_abort.store(false, std::memory_order_release);
        const bool want_exact = pspec_exact();
        const int want_min_pm = pspec_min_pm();
        std::array<int, kWin> tk1_copy{};
        for (int i = 0; i < T1; ++i) tk1_copy[(size_t) i] = tk1[i];
        std::thread rx_th([this, &rx, n_use, want_exact, want_min_pm, T1, tk1_copy] {
            const double t0 = now_ms();
            rx.ok = pc->recv_frame(rx.op, rx.out);
            rx.wait_ms = now_ms() - t0;
            if (!rx.ok) rx.net_err = pc->last_error();
            bool keep = false;
            if (rx.ok && rx.op == part::kReply && rx.out.size() >= 20) {
                int32_t st_v = 0, mv = 0, nv = -1;
                std::memcpy(&st_v, rx.out.data(), 4);
                std::memcpy(&mv, rx.out.data() + 12, 4);
                std::memcpy(&nv, rx.out.data() + 16, 4);
                if (st_v == 0 && mv == n_use && nv == tk1_copy[0]) {
                    int pm_est = 1;
                    int32_t pre_nd = 0;
                    if (rx.out.size() >= 25) std::memcpy(&pre_nd, rx.out.data() + 20, 4);
                    const int avail = (pre_nd > 0 && rx.out.size() >= 25 + (size_t) pre_nd * 4) ? pre_nd : 0;
                    while (pm_est < T1 && (pm_est - 1) < avail) {
                        int32_t d_i = -1;
                        std::memcpy(&d_i, rx.out.data() + 25 + (size_t) (pm_est - 1) * 4, 4);
                        if (d_i != tk1_copy[(size_t) pm_est]) break;
                        ++pm_est;
                    }
                    const int T_est = 1 + std::min(avail, kWin - 1);
                    const int need_pm = want_exact ? T_est : std::min(T_est, want_min_pm);
                    if (pm_est >= need_pm) keep = true;
                }
            }
            if (!keep) pspec_abort.store(true, std::memory_order_release);
            rx.done_t = now_ms();
        });
        pspec_in_fwd = true;
        spec_win = true;
        pspec_il_done = 0;
        int saved_topk_n[kWin], saved_cand_n[kWin];
        std::memcpy(saved_topk_n, cur_topk_n, sizeof saved_topk_n);
        std::memcpy(saved_cand_n, cur_cand_n, sizeof saved_cand_n);
        std::string perr;
        const bool pok = forward(tk1, T1, T1, perr, 0);
        spec_win = false;
        pspec_in_fwd = false;
        if (rx_th.joinable()) rx_th.join();
        part_wait_ms += rx.wait_ms;
        auto undo_pspec_and_restore_r = [&] {
            std::memcpy(cur_topk_n, saved_topk_n, sizeof saved_topk_n);
            std::memcpy(cur_cand_n, saved_cand_n, sizeof saved_cand_n);
            if (pspec_il_done > 0) {
                pspec_sync_all_devs();
                rollback_layers(p1, T1, 0, pspec_il_done);
                pspec_clear_hits(pspec_il_done);
            }
            swap_spec_bak(part_hi);
        };
        if (!rx.ok || rx.op != part::kReply) {
            undo_pspec_and_restore_r();
            err = "pool: " + (rx.ok ? std::string("an unexpected frame") : rx.net_err);
            part_lost(err);
            return false;
        }
        part::Reader r0(rx.out);
        const int32_t st_v = r0.get<int32_t>();
        if (st_v != 0) {
            undo_pspec_and_restore_r();
            err = "pool: the part failed: " + r0.str();
            part_lost(err);
            return false;
        }
        if (rx.out.size() >= 12) {
            double b = 0;
            std::memcpy(&b, rx.out.data() + 4, 8);
            part_remote_ms += b;
            rx.out.erase(rx.out.begin() + 4, rx.out.begin() + 12);
        }
        ++part_waits;
        part::Reader r(rx.out);
        (void) r.get<int32_t>();
        m = r.get<int32_t>();
        next = r.get<int32_t>();
        part_take_pre(r, next);
        if (r.bad || m < 0 || m > n_use) {
            undo_pspec_and_restore_r();
            err = "pool: a bad verify answer";
            part_lost(err);
            return false;
        }
        const bool spec_ok = pok && !pspec_abort.load(std::memory_order_acquire) &&
                             pspec_il_done == part_hi && m == n_use && next == tk1[0];
        if (spec_ok) {
            pspec.ready = true;
            pspec.p0 = p1;
            pspec.T = T1;
            pspec.pending_overlap_ms = rx.wait_ms;
            std::memcpy(pspec.tk, tk1, (size_t) T1 * 4);
        } else {
            ++pspec.aborts;
            if (rx.done_t > 0) pspec.abort_ms += std::max(0.0, now_ms() - rx.done_t);
            undo_pspec_and_restore_r();
            rollback_layers(p0, T_use, m + 1, part_hi);
        }
    } else {
        std::vector<uint8_t> out;
        if (!part_reply(out, err)) return false;
        part::Reader r(out);
        (void) r.get<int32_t>();
        m = r.get<int32_t>();
        next = r.get<int32_t>();
        part_take_pre(r, next);
        if (r.bad || m < 0 || m > n_use) {
            err = "pool: a bad verify answer";
            part_lost(err);
            return false;
        }
        rollback_layers(p0, T_use, m + 1, part_hi);
    }
    st.verify_ms += now_ms() - tv;
    drafts_q = false;
    accepted = m;
    mg_round(m, n_use);
    ++part_rounds;
    st.drafts_offered += n_use;
    st.drafts_accepted += m;
    for (int i = 0; i < n_use && i <= m && i < 8; ++i) {
        ++st.draft_reached[i];
        if (i < m) ++st.draft_kept[i];
    }
    return true;
}
bool part_draft(int y, std::vector<int>& out, std::vector<float>& conf, std::string& err, float temperature,
                float top_p, int top_k, float min_p, uint64_t seed, uint64_t counter, int max_n, float conf_min,
                float cum_min, int min_n) {
    DraftArgs a;
    a.set = true;
    a.t = temperature;
    a.tp = top_p;
    a.tk = top_k;
    a.mp = min_p;
    a.seed = seed;
    a.counter = counter;
    a.max_n = max_n;
    a.conf_min = conf_min;
    a.cum_min = cum_min;
    a.min_n = min_n;
    const double t0 = now_ms();
    DraftArgs a_cut = a;   // (the pre-draft's: the whole block, cut here)
    a_cut.max_n = part_dargs.max_n;
    a_cut.conf_min = part_dargs.conf_min;
    a_cut.cum_min = part_dargs.cum_min;
    a_cut.min_n = part_dargs.min_n;
    bool pre_hit = false;
    if (part_pre.have && part_pre.y == y && a_cut.same(part_dargs, part_pre.q)) {   // (drafted with the last answer)
        pre_hit = true;
        out.clear();
        conf.clear();
        double cum = 1.0;
        for (size_t i = 0; i < part_pre.d.size(); ++i) {   // (round()'s cut: draft_'s, on the block's rows)
            if (max_n > 0 && (int) i >= max_n) break;
            cum *= part_pre.c[i];
            if ((int) i >= min_n && (part_pre.c[i] < conf_min || cum < cum_min)) break;
            out.push_back(part_pre.d[i]);
            conf.push_back(part_pre.c[i]);
        }
        drafts_q = part_pre.q;
        part_pre.have = false;
        ++part_pre_hits;
    } else {
        part_pre.have = false;
        part::Writer w;
        w.put<int32_t>(y);
        w.put<float>(a.t);
        w.put<float>(a.tp);
        w.put<int32_t>(a.tk);
        w.put<float>(a.mp);
        w.put<uint64_t>(a.seed);
        w.put<uint64_t>(a.counter);
        w.put<int32_t>(a.max_n);
        w.put<float>(a.conf_min);
        w.put<float>(a.cum_min);
        w.put<int32_t>(a.min_n);
        if (!part_send(part::kDraft, w)) {
            err = "pool: the link failed";
            return false;
        }
        std::vector<uint8_t> rep;
        if (!part_reply(rep, err)) return false;
        part::Reader r(rep);
        (void) r.get<int32_t>();
        const int nd = r.get<int32_t>();
        drafts_q = r.get<uint8_t>() != 0;
        out.assign((size_t) std::max(0, nd), 0);
        conf.assign((size_t) std::max(0, nd), 0.0f);
        for (int i = 0; i < nd; ++i) out[(size_t) i] = r.get<int32_t>();
        for (int i = 0; i < nd; ++i) conf[(size_t) i] = r.get<float>();
        if (r.bad) {
            err = "pool: a bad draft answer";
            part_lost(err);
            return false;
        }
        dq_temp = temperature;
        dq_top_p = top_p;
        dq_top_k = top_k;
        dq_min_p = min_p;
        dq_seed = seed;
        dq_counter = counter;
    }
    part_dargs = a;
    if (max_drafts > 0 && (int) out.size() > max_drafts) {
        out.resize((size_t) max_drafts);
        conf.resize((size_t) max_drafts);
    }
    pspec.draft_y = y;
    pspec.draft_full = pre_hit ? part_pre.d : out;
    if (mg.on) mg_draft(y, pre_hit ? part_pre.d : out, out);
    st.draft_ms += now_ms() - t0;
    ++st.drafts_rounds;
    return true;
}
// sample() on a front: -2 when the link failed (Model::sample reads the conversation again and samples here)
int part_sample(float temperature, float top_p, int top_k, float min_p, uint64_t seed, uint64_t counter) {
    if (pspec.ready) pspec_discard();
    part::Writer w;
    w.put<float>(temperature);
    w.put<float>(top_p);
    w.put<int32_t>(top_k);
    w.put<float>(min_p);
    w.put<uint64_t>(seed);
    w.put<uint64_t>(counter);
    if (!part_send(part::kSample, w)) return -2;
    std::vector<uint8_t> rep;
    std::string err;
    if (!part_reply(rep, err)) return -2;
    part::Reader r(rep);
    (void) r.get<int32_t>();
    const int t = r.get<int32_t>();
    if (r.bad) return -2;
    part_take_pre(r, t);
    return t;
}
// a simple call made on the part too (no answer: a failure there shows at the next answer)
void part_mirror(uint32_t op, const part::Writer& w) {
    if (part_link()) (void) part_send(op, w);
}
void part_send_images() {
    if (!part_link()) return;
    if ((part_caps & kPoolCapVision) == 0) {
        static bool warned = false;
        if (!imgs.empty() && !warned) {
            warned = true;
            std::fprintf(stderr, "ds4 pool: vision encoded on front GPU; rebuild remote maya-ds4 for exact remote-layer bias_vl routing\n");
        }
        return;
    }
    part::Writer w;
    w.put<int32_t>(img_tok);
    w.put<uint32_t>((uint32_t) imgs.size());
    for (const Image& im : imgs) {
        w.put<int64_t>(im.start);
        w.put<int64_t>(im.rows ? (int64_t) (im.rows->size() / (size_t) g.dim) : 0);
    }
    part_mirror(part::kImages, w);
}
void part_send_turbo() {
    if (!part_link() || (part_caps & kPoolCapTurbo) == 0) return;
    part::Writer w;
    w.put<float>(turbo_live.prior0);
    w.put<float>(turbo_live.prior1);
    w.put<float>(turbo_live.off_skip_w);
    w.put<float>(turbo_live.row_skip_w);
    part_mirror(part::kTurbo, w);
}
bool part_restore_check(int64_t limit, bool here, int64_t here_pos) {
    part::Writer w;
    w.put<int64_t>(limit);
    if (!part_send(part::kRestore, w)) return false;
    std::vector<uint8_t> rep;
    std::string err;
    if (!part_reply(rep, err)) return false;
    part::Reader r(rep);
    (void) r.get<int32_t>();
    const bool ok = r.get<int32_t>() != 0;
    const int64_t p = r.get<int64_t>();
    if (ok != here || (ok && p != here_pos)) {
        part_lost("the part restored to " + std::to_string(ok ? p : -1) + ", this PC to " +
                  std::to_string(here ? here_pos : -1));
        return false;
    }
    return true;
}
// the conversation's first keep tokens read again through every layer here (after the link failed); logits: the last
// row's, for a sample
bool part_recover(int64_t keep, bool logits, std::string& err) {
    if (front_only) {
        err = "two GPUs (--mixed-gpus): the other GPU's engine is gone, so this request cannot finish - the next one "
              "runs the model on one GPU";
        return false;
    }
    std::vector<int> t(toks.begin(), toks.begin() + std::min<int64_t>(keep, (int64_t) toks.size()));
    if (pc != nullptr) pc->close();
    part_hi = 1 << 30;
    part_pending = false;
    part_failed = false;
    reset();
    if (t.empty()) return true;
    const double t0 = now_ms();
    halted = false;
    fed_n = (int) t.size();
    const int n = (int) t.size();
    bool ok;
    if (chunk > 0 && n >= chunk_min) ok = forward_chunks(t.data(), n, logits ? 1 : 0, err);
    else ok = feed_windows(t.data(), n, logits ? 1 : 0, err);
    std::fprintf(stderr, "ds4 pool: %d tokens read again here in %.0f ms (%s)\n", n, now_ms() - t0,
                 ok ? "ok" : err.c_str());
    return ok;
}
// a front whose part runs on this PC: a block both map, pinned here (the GPU writes the rows into it), opened there
bool part_shm_setup(size_t cap, std::string& why) {
    static const bool on = [] {
        const char* e = std::getenv("MAYA_MIXED_SHM");
        return e == nullptr || std::atoi(e) != 0;
    }();
    if (!on || part_bf16() || (part_host != "127.0.0.1" && part_host != "localhost")) return false;
    if (!pshm.create(cap, why)) return false;
    if (cudaHostRegister(pshm.base(), pshm.bytes(), cudaHostRegisterPortable) != cudaSuccess) {
        cudaGetLastError();
        why = "the block could not be pinned";
        pshm.close();
        return false;
    }
    part::Writer w;
    w.put_str(pshm.name());
    w.put<uint64_t>((uint64_t) pshm.cap());
    std::vector<uint8_t> rep;
    std::string e;
    bool ok = part_send(part::kShm, w) && part_reply(rep, e);
    if (ok) {
        part::Reader r(rep);
        (void) r.get<int32_t>();
        ok = r.get<int32_t>() == 1;
        if (!ok) why = "the part could not open it";
    } else
        why = "the link failed";
    pshm.unlink();   // (both hold it, or it is not used: no name left behind)
    if (!ok) {
        cudaHostUnregister(pshm.base());
        pshm.close();
    }
    return ok;
}
// the front's run of chunks: the header (the plan, the call, the tokens) before the devices start
bool part_chunks_begin(const FeedPlan& fp, bool whole, int k0, int k1, const int* tk, int n, int logits_rows,
                       int snap_slot, int after, const std::vector<std::pair<int64_t, bool>>* inner, int per,
                       std::string& err) {
    part::Writer w;
    w.put<uint8_t>(whole ? 1 : 0);
    w.put<int64_t>(fp.at);
    w.put<int32_t>(fp.n);
    w.put<int32_t>(fp.logits_rows);
    w.put<int32_t>(fp.slot);
    w.put<int32_t>(fp.skip);
    w.put<int32_t>(fp.cut_k);
    w.put<int32_t>(fp.cut_r);
    w.put<uint32_t>((uint32_t) fp.ends.size());
    for (int e : fp.ends) w.put<int32_t>(e);
    w.put<uint32_t>((uint32_t) fp.cone.size());   // (DS4_YOCO_CONE: each skipped layer's first row - the part's layers too)
    for (int c : fp.cone) w.put<int32_t>(c);
    w.put<int32_t>(k0);
    w.put<int32_t>(k1);
    w.put<int32_t>(n);
    w.put<int32_t>(logits_rows);
    w.put<int32_t>(snap_slot);
    w.put<int32_t>(after);
    w.put<int32_t>(inner != nullptr ? (int) inner->size() : -1);
    if (inner != nullptr)
        for (const auto& m : *inner) {
            w.put<int64_t>(m.first);
            w.put<uint8_t>(m.second ? 1 : 0);
        }
    // the slots: a chunk's rows at most (its sources' rows and its hand-off) - before the run's header: the part
    // answers the shared block's frame from its main loop
    const int rows = std::max(per, chunk);
    size_t need = (size_t) rows * part_hand_row_max() +
                  (size_t) tap_cap * (size_t) part_tap_count() * (size_t) g.dim * 4;
    for (const PartSrc& ps : part_srcs) {
        (void) ps;
        need += (size_t) (rows + 2) * (ckv_rb() + ik_rb());
    }
    const int dl = L[(size_t) part_hi - 1].dev;
    cudaSetDevice(devs[(size_t) dl].id);
    if (ptx.cap < need) {
        if (ptx.shm) {
            cudaHostUnregister(pshm.base());
            pshm.close();
        }
        ptx.slot[0] = ptx.slot[1] = nullptr;   // (pinned slots of an earlier, smaller run: freed with the model)
        ptx.cap = 0;
        ptx.shm = false;
        std::string why;
        if (part_shm_setup(need, why)) {
            ptx.slot[0] = pshm.slot(0);
            ptx.slot[1] = pshm.slot(1);
            ptx.shm = true;
            std::fprintf(stderr, "ds4 pool: a prompt's rows go to the part through %zu MB of shared pinned memory "
                         "(MAYA_MIXED_SHM=0: through the link)\n", pshm.bytes() >> 20);
        } else {
            if (!why.empty()) std::fprintf(stderr, "ds4 pool: no shared memory with the part (%s) - rows through the link\n", why.c_str());
            if (!part_link()) {
                err = "pool: the link failed";
                return false;
            }
            if (!halloc(ptx.slot[0], need, err) || !halloc(ptx.slot[1], need, err)) return false;
        }
        ptx.cap = need;
    }
    w.put<int64_t>(pos);
    w.put_bytes(tk, (size_t) n * 4);
    if (!part_send(part::kChunks, w)) {
        err = "pool: the link failed";
        return false;
    }
    for (auto& e : ptx.ev)
        if (e == nullptr) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    ptx.busy[0].store(0);
    ptx.busy[1].store(0);
    ptx.bad.store(false);
    ptx.done = false;
    ptx.err.clear();
    ptx.q.clear();
    ptx.hdr.clear();
    ptx.hdr.reserve(fp.ends.size() + 1);
    ptx.send_ms = 0;
    ptx.dev_id = devs[(size_t) dl].id;
    ptx.th = std::thread([this] { part_tx_loop(); });
    return true;
}
void part_tx_loop() {
    cudaSetDevice(ptx.dev_id);
    for (;;) {
        PartTxJob j;
        {
            std::unique_lock<std::mutex> lk(ptx.mu);
            ptx.cv.wait(lk, [this] { return !ptx.q.empty() || ptx.done; });
            if (ptx.q.empty()) return;
            j = ptx.q.front();
            ptx.q.pop_front();
        }
        const int sl = j.sl;
        if (!ptx.bad.load()) {
            if (cudaEventSynchronize(ptx.ev[sl]) != cudaSuccess) {
                ptx.err = "pool: a chunk's rows could not be read back";
                ptx.bad.store(true);
            } else {
                std::vector<uint8_t> h;
                {   // (the sender's own copy: the devices' thread adds headers meanwhile)
                    std::lock_guard<std::mutex> lk(ptx.mu);
                    h = ptx.hdr[(size_t) j.hdr_idx];
                }
                if (j.bf16 && j.h_floats > 0) {
                    uint8_t* base = ptx.slot[sl];
                    pack_f32_to_bf16((uint16_t*) (base + j.h_off), (const float*) (base + j.h_off), j.h_floats);
                    if (j.tail_bytes > 0)
                        std::memmove(base + j.h_off + j.h_floats * 2, base + j.h_off + j.h_floats * 4, j.tail_bytes);
                }
                const double t0 = now_ms();
                if (ptx.shm) {   // (the rows wait in the block: the part copies them out and frees the slot)
                    pshm.set_full(sl, true);
                    part::Writer w;
                    w.put<int32_t>(sl);
                    w.put<uint64_t>((uint64_t) j.raw_wire);
                    if (!pc->send_frame(part::kChunkShm, w.b.data(), w.b.size(), h.data(), h.size())) {
                        ptx.err = "pool: sending a chunk: " + pc->last_error();
                        ptx.bad.store(true);
                    }
                    const double t_end = t0 + (double) part_timeout_ms * 6;
                    while (!ptx.bad.load() && pshm.full(sl)) {
                        if (now_ms() > t_end || !pc->ok()) {
                            ptx.err = "pool: the part did not take a chunk's rows";
                            ptx.bad.store(true);
                        }
                        std::this_thread::sleep_for(std::chrono::microseconds(100));
                    }
                } else if (!pc->send_frame(part::kChunk, h.data(), h.size(), ptx.slot[sl], j.raw_wire)) {
                    ptx.err = "pool: sending a chunk: " + pc->last_error();
                    ptx.bad.store(true);
                }
                ptx.send_ms += now_ms() - t0;
                part_tx_bytes += (int64_t) (h.size() + (ptx.shm ? 0 : j.raw_wire));
            }
        }
        ptx.busy[sl].store(0, std::memory_order_release);
    }
}
// run_dev_chunks on a front, after chunk k's layers here: its rows into slot k % 2 and on to the sender
bool part_chunk_out(Dev& d, int di, Chunk& c, const Run& run, int k, bool last_k, cudaStream_t s, std::string& err) {
    const int sl = k % 2;
    while (ptx.busy[sl].load(std::memory_order_acquire) != 0) {
        if (ptx.bad.load()) break;
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    if (ptx.bad.load()) {
        err = ptx.err;
        return false;
    }
    const int64_t p0 = run.p0[(size_t) k];
    const int T = run.T[(size_t) k];
    const bool hand = run.runs(k, part_hi);
    const int r0 = hand ? std::max(0, std::min(run.r0(k, part_hi), T - 1)) : 0;
    const int nt_front = part_tap_count();
    const int tap_nr = (last_k && nt_front > 0 && h_taps != nullptr) ? std::min(T, tap_cap) : 0;
    std::vector<uint8_t> h;
    uint8_t hmask = 0;
    size_t raw_wire = 0, raw_d2h = 0, h_off = 0, h_floats = 0;
    {
        part::Writer w;
        w.put<int32_t>(k);
        raw_wire = part_rows_hdr(w, p0, T, hand, di, r0, tap_nr, &hmask, &raw_d2h, &h_off, &h_floats);
        if (raw_d2h > ptx.cap) {
            err = "pool: a chunk larger than its slot";
            return false;
        }
        h = std::move(w.b);
    }
    const bool bf16 = (hmask & kHandBf16) != 0;
    const size_t tap_bytes = (size_t) tap_nr * (size_t) nt_front * (size_t) g.dim * (bf16 ? 2u : 4u);
    const Xfer x = chunk_xfer(nullptr, c, T, true);
    if (!part_rows_d2h(ptx.slot[sl], p0, T, hand ? &x : nullptr, di, s, err, r0, hmask)) return false;
    if (tap_nr > 0) {
        CK(cudaStreamSynchronize(s));
        if (!part_taps_pack(ptx.slot[sl] + (raw_d2h - tap_bytes), tap_nr, di, err, bf16)) return false;
    }
    CK(cudaEventRecord(ptx.ev[sl], s));
    ptx.busy[sl].store(1, std::memory_order_release);
    PartTxJob job;
    job.k = k;
    job.sl = sl;
    job.raw_wire = raw_wire;
    job.h_off = h_off;
    job.h_floats = h_floats;
    job.tail_bytes = (bf16 && h_floats > 0) ? (raw_d2h - (h_off + h_floats * 4)) : 0u;
    job.bf16 = bf16;
    {
        std::lock_guard<std::mutex> lk(ptx.mu);
        ptx.hdr.push_back(std::move(h));
        job.hdr_idx = (int) ptx.hdr.size() - 1;
        ptx.q.push_back(job);
    }
    ptx.cv.notify_one();
    (void) d;
    return true;
}
// the front's run over (any way): the sender drained, the end said (took: the tokens the run took), the part's answer
bool part_chunks_end(int took, bool ok_here, std::string& err) {
    {
        std::lock_guard<std::mutex> lk(ptx.mu);
        ptx.done = true;
    }
    ptx.cv.notify_one();
    if (ptx.th.joinable()) ptx.th.join();
    part_net_ms += ptx.send_ms;
    if (ptx.bad.load()) {
        err = ptx.err;
        part_lost(err);
        return false;
    }
    part::Writer w;
    w.put<int32_t>(-1);
    w.put<int32_t>(took);
    w.put<int32_t>(ok_here ? 1 : 0);
    if (!part_send(part::kChunk, w)) {
        err = "pool: the link failed";
        return false;
    }
    std::vector<uint8_t> rep;
    if (!part_reply(rep, err, part_timeout_ms * 6)) return false;
    part::Reader r(rep);
    (void) r.get<int32_t>();
    const int32_t their = r.get<int32_t>();   // 1: read, 0: stopped (as this side was)
    if (ok_here && their != 1) {
        err = "pool: the part did not finish the run";
        part_lost(err);
        return false;
    }
    return true;
}

// ---- the part server
// run_dev_chunks on a part: chunk k's frame (false: the front's run ended before it, or the link closed)
bool part_chunk_in(int k, std::string& err) {
    std::unique_lock<std::mutex> lk(prx_mu);
    const auto t_end = std::chrono::steady_clock::now() + std::chrono::milliseconds(part_timeout_ms * 6);
    const double tw = now_ms();
    while (prx_chunks.empty()) {
        if (prx_cv.wait_until(lk, t_end) == std::cv_status::timeout) {
            err = "pool: no chunk from the front in time";
            return false;
        }
    }
    prx_wait_ms += now_ms() - tw;
    if (prx_chunks.front()->k == -1) {   // (the front's run ended: left in the queue for the main thread)
        std::fprintf(stderr, "ds4 pool: the front's run ended before its chunk %d\n", k);
        err = kHalted;
        return false;
    }
    std::unique_ptr<PartRows> f = std::move(prx_chunks.front());
    prx_chunks.pop_front();
    if (f->k != k) {
        err = f->k == -2 ? "pool: the link closed" : "pool: chunk " + std::to_string(f->k) + " where " +
                                                         std::to_string(k) + " was due";
        return false;
    }
    prx_recycle(prx_hold[k % 2]);
    prx_hold[k % 2] = std::move(f);
    prx_cv.notify_all();   // (the reader: room for a chunk more)
    return true;
}
void part_reader_loop() {
    for (;;) {
        uint32_t op = 0;
        std::vector<uint8_t> b;
        pc->set_timeout(0);
        const bool ok = pc->recv_frame(op, b);
        if (ok && op == part::kChunkShm) {   // (a chunk's rows in the shared block: copied out, its slot freed)
            part::Reader r(b);
            const int sl = r.get<int32_t>();
            const uint64_t nraw = r.get<uint64_t>();
            auto f = std::make_unique<PartRows>();
            std::unique_lock<std::mutex> lk(prx_mu);
            // (two chunks waiting: the front's GPU holds the next in its slot until the part's layers took one)
            prx_cv.wait(lk, [this] { return prx_chunks.size() < 2 || !prx_run; });
            if (r.bad || !pshm.ok() || sl < 0 || sl > 1 || nraw > pshm.cap()) f->k = -3;
            else {
                if (!prx_pool.empty()) {
                    f->buf = std::move(prx_pool.back());
                    prx_pool.pop_back();
                }
                lk.unlock();
                const double t0 = now_ms();
                const size_t nh = b.size() - r.at;
                f->buf.resize(nh + (size_t) nraw);
                std::memcpy(f->buf.data(), b.data() + r.at, nh);
                std::memcpy(f->buf.data() + nh, pshm.slot(sl), (size_t) nraw);
                pshm.set_full(sl, false);
                prx_copy_ms += now_ms() - t0;
                part::Reader q(f->buf);
                f->k = q.get<int32_t>();
                if (f->k < 0 || !part_rows_parse(q, *f)) f->k = -3;
                lk.lock();
            }
            prx_chunks.push_back(std::move(f));
            prx_cv.notify_all();
            continue;
        }
        std::lock_guard<std::mutex> lk(prx_mu);
        if (!ok) {
            auto f = std::make_unique<PartRows>();
            f->k = -2;
            prx_chunks.push_back(std::move(f));
            prx_ops.push_back({part::kBye, {}});
            prx_run = false;
            prx_cv.notify_all();
            return;
        }
        if (op == part::kChunk) {
            auto f = std::make_unique<PartRows>();
            f->buf = std::move(b);
            part::Reader r(f->buf);
            f->k = r.get<int32_t>();
            if (f->k >= 0) {
                if (!part_rows_parse(r, *f)) f->k = -3;
            } else {   // (the run's end: the front's tokens taken, its own run done)
                f->T = r.get<int32_t>();
            }
            prx_chunks.push_back(std::move(f));
        } else {
            if (op == part::kChunks) prx_run = true;
            prx_ops.push_back({op, std::move(b)});
        }
        prx_cv.notify_all();
    }
}
bool part_reply_send(int32_t st, const std::string& msg, const part::Writer* w = nullptr) {
    part::Writer h;
    h.put<int32_t>(st);
    if (st != 0) h.put_str(msg);
    else {
        h.put<double>(part_busy_ms);
        part_busy_ms = 0;
        if (w != nullptr) h.put_bytes(w->b.data(), w->b.size());   // (one send: the answer in the header's packet)
    }
    return pc->send_frame(part::kReply, h.b.data(), h.b.size());
}
// the part server's loop: one front at a time; each connection starts from an empty conversation
bool part_serve(int port, std::string& err) {
    pc = std::make_unique<part::Conn>();
    if (!pc->listen(port, err)) return false;
    std::fprintf(stderr, "ds4 pool: part server on port %d, layers %d-%d, the head%s\n", port, part_lo, g.nl - 1,
                 g.n_mtp > 0 ? " and the drafter" : "");
    std::fflush(stderr);
    for (;;) {
        if (!pc->accept(err)) return false;
        std::fprintf(stderr, "ds4 pool: front %s connected\n", pc->peer().c_str());
        reset();
        part_caps = 0;
        part_idle_settled = 0;
        part_img_tok = -1;
        part_imgs.clear();
        part_dargs = DraftArgs();
        prx_chunks.clear();
        prx_ops.clear();
        std::thread rd([this] { part_reader_loop(); });
        const Stats s0 = st;
        const double tb0 = part_busy_total;
        pp_on = std::getenv("DS4_POOL_PROF") != nullptr;
        for (int i = 0; i < 16; ++i) pp_ms[i] = 0, pp_n[i] = 0;
        pp_t = now_ms();
        std::string why = part_session();
        if (pp_on) {
            static const char* nm[16] = {"idle", "win fwd", "verify fwd", "verify pick", "rollback", "seed",
                                         "draft blocks", "draft head", "draft picks", "reply", "sample", "draft rest",
                                         "fwd layers", "prompt runs", "", ""};
            for (int i = 0; i < 16; ++i)
                if (pp_n[i] > 0)
                    std::fprintf(stderr, "ds4 pool prof: %-12s n=%6lld %9.1f ms %7.3f ms each\n", nm[i],
                                 (long long) pp_n[i], pp_ms[i], pp_ms[i] / (double) pp_n[i]);
        }
        std::fprintf(stderr, "ds4 pool: the session: busy %.0f ms; layers %.0f ms (head wait %.0f), %lld tokens; drafting "
                     "%.0f ms in %lld drafts; verify windows %.0f ms%s\n", part_busy_total - tb0, st.layer_ms - s0.layer_ms,
                     st.head_ms - s0.head_ms, (long long) (st.tokens - s0.tokens), st.draft_ms - s0.draft_ms,
                     (long long) (st.drafts_rounds - s0.drafts_rounds), st.verify_ms - s0.verify_ms,
                     part_idle_settled > 0 ? (" (idle-settled " + std::to_string(part_idle_settled) + " fills)").c_str() : "");
        pc->close();
        if (rd.joinable()) rd.join();
        prx_chunks.clear();
        prx_ops.clear();
        prx_hold[0].reset();
        prx_hold[1].reset();
        std::fprintf(stderr, "ds4 pool: front gone (%s)\n", why.c_str());
        std::fflush(stderr);
    }
}
std::string part_session() {
    std::string fail;   // (the first failure: every answer after it says so)
    for (;;) {
        std::pair<uint32_t, std::vector<uint8_t>> m;
        {
            std::unique_lock<std::mutex> lk(prx_mu);
            prx_cv.wait(lk, [this] { return !prx_ops.empty(); });
            m = std::move(prx_ops.front());
            prx_ops.pop_front();
        }
        const uint32_t op = m.first;
        if (op == part::kBye) return "the link closed";
        pp_mark(0);
        const double t_op = now_ms();
        part::Reader r(m.second);
        std::string err;
        part::Writer w;
        bool reply = false, ok = true;
        switch (op) {
        case part::kHello: {
            reply = true;
            part_caps = 0;
            const uint32_t ver = r.get<uint32_t>();
            const int nl = r.get<int32_t>(), dim = r.get<int32_t>(), vocab = r.get<int32_t>();
            const int64_t ctx = r.get<int64_t>();
            const int ch = r.get<int32_t>();
            (void) r.get<int32_t>();
            const uint32_t req_caps = (ver >= 2 && r.at + 4 <= r.n) ? r.get<uint32_t>() : 0u;
            const uint32_t srv_caps = (part_trim_env() ? kPoolCapTrim : 0u) | (part_bf16_srv_ok() ? kPoolCapBf16 : 0u) |
                                      kPoolCapVision | kPoolCapTurbo;
            if (nl != g.nl || dim != g.dim || vocab != g.vocab) ok = false, err = "another model";
            else if (ctx > o.max_context) ok = false, err = "the front's context " + std::to_string(ctx) + " > " +
                                                         std::to_string(o.max_context);
            else if (ch > chunk) ok = false, err = "the front's prompt chunk " + std::to_string(ch) + " > " +
                                                      std::to_string(chunk);
            if (ok) {
                part_caps = req_caps & srv_caps;
                char b[160];
                std::snprintf(b, sizeof b, "layers %d-%d, chunk %d%s%s%s%s", part_lo, g.nl - 1, chunk,
                              part_trim() ? ", trim" : "", part_bf16() ? ", bf16" : "",
                              (part_caps & kPoolCapVision) ? ", vision" : "",
                              (part_caps & kPoolCapTurbo) ? ", turbo" : "");
                part::Writer h;
                h.put<int32_t>(0);
                h.put_str(b);
                h.put<int32_t>(part_lo);
                h.put<uint32_t>(part_caps);
                pc->send_frame(part::kReply, h.b.data(), h.b.size());
                reply = false;
            }
            break;
        }
        case part::kWin: {
            const int64_t p0 = r.get<int64_t>();
            const int T = r.get<int32_t>(), lr = r.get<int32_t>(), sr = r.get<int32_t>();
            const uint8_t* tk = r.bytes((size_t) std::max(0, T) * 4);
            PartRows pr;
            if (r.bad || tk == nullptr || !part_rows_parse(r, pr)) ok = false, err = "a bad window";
            else if (p0 != pos) ok = false, err = "a window at " + std::to_string(p0) + ", the part at " + std::to_string(pos);
            if (ok && fail.empty()) {
                if (part_idle_settle()) part_idle_settled += rc_settle_done();
                std::vector<int> t((size_t) T);
                std::memcpy(t.data(), tk, (size_t) T * 4);
                part_cur = &pr;
                ok = forward(t.data(), T, lr, err, sr);
                part_cur = nullptr;
                pp_mark(1);
            }
            break;
        }
        case part::kVerify: {
            reply = true;
            const float t = r.get<float>(), tp = r.get<float>();
            const int tk = r.get<int32_t>();
            const float mp = r.get<float>();
            const uint64_t seed = r.get<uint64_t>(), counter = r.get<uint64_t>();
            const int64_t p0 = r.get<int64_t>();
            const int T = r.get<int32_t>();
            (void) r.get<int32_t>();
            (void) r.get<int32_t>();
            const uint8_t* tq = r.bytes((size_t) std::max(0, T) * 4);
            PartRows pr;
            if (r.bad || tq == nullptr || T < 1 || !part_rows_parse(r, pr)) ok = false, err = "a bad verify";
            else if (p0 != pos) ok = false, err = "a verify at " + std::to_string(p0) + ", the part at " + std::to_string(pos);
            if (ok && fail.empty()) {
                if (part_idle_settle()) part_idle_settled += rc_settle_done();
                std::vector<int> ids((size_t) T);
                std::memcpy(ids.data(), tq, (size_t) T * 4);
                std::vector<int> d(ids.begin() + 1, ids.end());
                int acc = 0, next = 0;
                part_cur = &pr;
                ok = verify(ids[0], d, t, tp, tk, mp, seed, counter, acc, next, err);
                part_cur = nullptr;
                if (ok) {
                    w.put<int32_t>(acc);
                    w.put<int32_t>(next);
                    part_predraft(next, w, err);
                }
            }
            break;
        }
        case part::kSample: {
            reply = true;
            const float t = r.get<float>(), tp = r.get<float>();
            const int tk = r.get<int32_t>();
            const float mp = r.get<float>();
            const uint64_t seed = r.get<uint64_t>(), counter = r.get<uint64_t>();
            if (fail.empty()) {
                const int x = sample(t, tp, tk, mp, seed, counter);
                pp_mark(10);
                if (x < 0) ok = false, err = "the sample failed";
                w.put<int32_t>(x);
                part_predraft(x, w, err);
            }
            break;
        }
        case part::kDraft: {
            reply = true;
            const int y = r.get<int32_t>();
            DraftArgs a;
            a.set = true;
            a.t = r.get<float>();
            a.tp = r.get<float>();
            a.tk = r.get<int32_t>();
            a.mp = r.get<float>();
            a.seed = r.get<uint64_t>();
            a.counter = r.get<uint64_t>();
            a.max_n = r.get<int32_t>();
            a.conf_min = r.get<float>();
            a.cum_min = r.get<float>();
            a.min_n = r.get<int32_t>();
            part_dargs = a;
            if (fail.empty()) {
                std::vector<int> d;
                std::vector<float> c;
                ok = draft(y, d, c, err, a.t, a.tp, a.tk, a.mp, a.seed, a.counter, a.max_n, a.conf_min, a.cum_min,
                           a.min_n);
                if (ok) {
                    w.put<int32_t>((int32_t) d.size());
                    w.put<uint8_t>(drafts_q ? 1 : 0);
                    for (int x : d) w.put<int32_t>(x);
                    for (float x : c) w.put<float>(x);
                }
            }
            break;
        }
        case part::kChunks: {
            pp_redirect = 13;
            FeedPlan fp;
            const bool whole = r.get<uint8_t>() != 0;
            fp.at = r.get<int64_t>();
            fp.n = r.get<int32_t>();
            fp.logits_rows = r.get<int32_t>();
            fp.slot = r.get<int32_t>();
            fp.skip = r.get<int32_t>();
            fp.cut_k = r.get<int32_t>();
            fp.cut_r = r.get<int32_t>();
            const uint32_t ne = r.get<uint32_t>();
            for (uint32_t i = 0; i < ne && !r.bad; ++i) fp.ends.push_back(r.get<int32_t>());
            const uint32_t nc = r.get<uint32_t>();
            for (uint32_t i = 0; i < nc && !r.bad; ++i) fp.cone.push_back(r.get<int32_t>());
            const int k0 = r.get<int32_t>(), k1 = r.get<int32_t>(), n = r.get<int32_t>(), lr = r.get<int32_t>();
            const int snap = r.get<int32_t>(), after = r.get<int32_t>(), ni = r.get<int32_t>();
            std::vector<std::pair<int64_t, bool>> inner;
            for (int i = 0; i < ni && !r.bad; ++i) {
                const int64_t a = r.get<int64_t>();
                inner.push_back({a, r.get<uint8_t>() != 0});
            }
            const int64_t p0 = r.get<int64_t>();
            const uint8_t* tq = r.bytes((size_t) std::max(0, n) * 4);
            bool run_ok = false;
            if (r.bad || tq == nullptr) ok = false, err = "a bad run of chunks";
            else if (p0 != pos) ok = false, err = "a run at " + std::to_string(p0) + ", the part at " + std::to_string(pos);
            if (ok && fail.empty()) {
                std::vector<int> t((size_t) n);
                std::memcpy(t.data(), tq, (size_t) n * 4);
                halted = false;
                fed_n = n;
                if (whole) run_ok = forward_chunks(t.data(), n, lr, err, snap, &fp, k0, k1, after, nullptr);
                else {
                    part_plan_force = &fp;
                    run_ok = forward_chunks(t.data(), n, lr, err, snap, nullptr, 0, 0, after, ni >= 0 ? &inner : nullptr);
                    part_plan_force = nullptr;
                }
                if (!run_ok && !halted) ok = false;
            }
            {   // (the run over here: the reader takes what the front still sends without holding it back)
                std::lock_guard<std::mutex> lk(prx_mu);
                prx_run = false;
                prx_cv.notify_all();
            }
            if (part_trace())
                std::fprintf(stderr, "ds4 pool: a run of %d tokens in %zu chunk(s): %.0f ms here, %.0f ms of it waiting for "
                             "the front's rows (%.0f ms copying them out of the shared memory)\n", n, fp.ends.size(),
                             now_ms() - t_op, prx_wait_ms, prx_copy_ms);
            prx_wait_ms = prx_copy_ms = 0;
            // the front's end of the run: wait for it (its chunks this run did not take dropped)
            int took = -1, front_ok = 0;
            for (;;) {
                std::unique_lock<std::mutex> lk(prx_mu);
                const bool got = prx_cv.wait_for(lk, std::chrono::milliseconds(part_timeout_ms * 6),
                                                 [this] { return !prx_chunks.empty(); });
                if (!got) {
                    if (ok) ok = false, err = "pool: no end of the run from the front";
                    break;
                }
                std::unique_ptr<PartRows> f = std::move(prx_chunks.front());
                prx_chunks.pop_front();
                if (f->k == -1) {
                    took = f->T;
                    front_ok = 1;
                    break;
                }
                if (f->k == -2) return "the link closed";
            }
            (void) took;
            (void) front_ok;
            {
                std::lock_guard<std::mutex> lk(prx_mu);
                prx_recycle(prx_hold[0]);
                prx_recycle(prx_hold[1]);
            }
            if (!pc->ok()) return "the link closed";
            if (ok && fail.empty()) {
                w.put<int32_t>(run_ok ? 1 : 0);
            }
            reply = true;
            break;
        }
        case part::kReset:
            reset();
            fail.clear();
            break;
        case part::kCheckpoint:
            checkpoint(r.get<int32_t>());
            break;
        case part::kRestore: {
            reply = true;
            const bool b = restore(r.get<int64_t>());
            w.put<int32_t>(b ? 1 : 0);
            w.put<int64_t>(pos);
            break;
        }
        case part::kPin:
            pin();
            break;
        case part::kMark:
            mark(r.get<uint8_t>() != 0);
            break;
        case part::kBegin:
            begin_request();
            part_dargs = DraftArgs();   // (a request's first draft call says whether it drafts)
            break;
        case part::kPenalties: {
            const int n = r.get<int32_t>();
            const float a = r.get<float>(), b = r.get<float>(), c = r.get<float>();
            set_pen(n, a, b, c);
            break;
        }
        case part::kBias: {
            const uint32_t n = r.get<uint32_t>();
            std::vector<std::pair<int, float>> e;
            for (uint32_t i = 0; i < n && !r.bad; ++i) {
                const int id = r.get<int32_t>();
                e.push_back({id, r.get<float>()});
            }
            set_logit_bias(e);
            break;
        }
        case part::kLogprobs:
            break;   // (the front keeps none through the link)
        case part::kSync:
            reply = true;
            break;
        case part::kImages: {
            part_img_tok = r.get<int32_t>();
            const uint32_t n = r.get<uint32_t>();
            part_imgs.clear();
            for (uint32_t i = 0; i < n && !r.bad; ++i) {
                const int64_t s = r.get<int64_t>(), len = r.get<int64_t>();
                if (len > 0) part_imgs.push_back({s, s + len});
            }
            std::sort(part_imgs.begin(), part_imgs.end());
            break;
        }
        case part::kTurbo: {
            const float p0 = r.get<float>(), p1 = r.get<float>();
            const float ow = r.get<float>(), rw = r.get<float>();
            if (!r.bad) {
                turbo_live.prior0 = std::isfinite(p0) && p0 > 0.0f ? p0 : 0.0f;
                turbo_live.prior1 = std::isfinite(p1) && p1 >= 0.0f ? p1 : turbo_live.prior0;
                turbo_live.off_skip_w = std::isfinite(ow) ? std::max(0.0f, std::min(0.9f, ow)) : 0.0f;
                turbo_live.row_skip_w = std::isfinite(rw) ? std::max(0.0f, std::min(0.9f, rw)) : 0.0f;
            }
            break;
        }
        case part::kShm: {   // (a front on this PC: the block its chunks' rows come through)
            reply = true;
            const std::string name = r.str();
            const uint64_t cap = r.get<uint64_t>();
            std::string e;
            const bool got = !r.bad && pshm.open(name, (size_t) cap, e);
            if (!got) std::fprintf(stderr, "ds4 pool: the front's shared memory: %s\n", e.empty() ? "a bad frame" : e.c_str());
            w.put<int32_t>(got ? 1 : 0);
            break;
        }
        default:
            ok = false;
            err = "an unknown frame " + std::to_string(op);
            reply = true;
        }
        part_busy_ms += now_ms() - t_op;
        part_busy_total += now_ms() - t_op;
        if (!ok && fail.empty()) {
            fail = err.empty() ? "a call failed" : err;
            std::fprintf(stderr, "ds4 pool: %s\n", fail.c_str());
            std::fflush(stderr);
        }
        if (reply && !pc->ok()) return "the link closed";
        if (reply && !part_reply_send(fail.empty() ? 0 : 1, fail, fail.empty() ? &w : nullptr))
            return "the link closed while answering";
        if (reply) pp_mark(9);
        pp_redirect = -1;
    }
}
// the part: the next round's drafts after token y, with the last draft call's arguments, into an answer (n -1: none) -
// the front takes them when its draft() asks the same, a round trip fewer a round
void part_predraft(int y, part::Writer& w, std::string& err) {
    std::vector<int> nd;
    std::vector<float> nc;
    const DraftArgs& a = part_dargs;
    // (with the last call's cut: the lazy head makes only the rows that cut can keep - none at a cut first draft, the
    //  head's 5 rows a third of a round; MAYA_POOL_FULL_DRAFT=1: the whole block, cut by the front alone)
    static const bool full = [] {
        const char* e = std::getenv("MAYA_POOL_FULL_DRAFT");
        return e != nullptr && std::atoi(e) != 0;
    }();
    if (a.set && g.n_mtp > 0 && y >= 0 &&
        (full ? draft(y, nd, nc, err, a.t, a.tp, a.tk, a.mp, a.seed, a.counter, 0, 0.0f, 0.0f, 0)
              : draft(y, nd, nc, err, a.t, a.tp, a.tk, a.mp, a.seed, a.counter, a.max_n, a.conf_min, a.cum_min,
                      a.min_n))) {
        w.put<int32_t>((int32_t) nd.size());
        w.put<uint8_t>(drafts_q ? 1 : 0);
        for (int x : nd) w.put<int32_t>(x);
        for (float x : nc) w.put<float>(x);
    } else {
        err.clear();
        w.put<int32_t>(-1);
        w.put<uint8_t>(0);
    }
}
// the front: an answer's drafts for the round after token y
void part_take_pre(part::Reader& r, int y) {
    const int nd = r.get<int32_t>();
    part_pre.have = nd >= 0;
    part_pre.y = y;
    part_pre.q = r.get<uint8_t>() != 0;
    part_pre.d.assign((size_t) std::max(0, nd), 0);
    part_pre.c.assign((size_t) std::max(0, nd), 0.0f);
    for (int i = 0; i < nd; ++i) part_pre.d[(size_t) i] = r.get<int32_t>();
    for (int i = 0; i < nd; ++i) part_pre.c[(size_t) i] = r.get<float>();
    if (r.bad) part_pre.have = false;
}
void set_pen(int last_n, float repeat, float freq, float present) {
    const bool on = last_n > 0 && (repeat != 1.0f || freq != 0.0f || present != 0.0f);
    pen_n = on ? last_n : 0;
    pen_repeat = repeat;
    pen_freq = freq;
    pen_present = present;
}
// MAYA_MIXED_GUESS_STATS=1 (a front, measuring only): how often the next round's window could have been guessed
// before the part's verify ended - every draft kept, `next` the round's block's first token past its cut, the next
// round's drafts the block's tokens after it (MAYA_POOL_FULL_DRAFT=1 on the part: the whole block comes back)
struct GuessStats {
    bool on = std::getenv("MAYA_MIXED_GUESS_STATS") != nullptr;
    bool pending = false, all = false;
    std::vector<int> block;   // the last round's drafts as they came, before the cut
    int n = 0;                // ... of them the round offered
    int64_t rounds = 0, all_kept = 0, next_hit = 0, win_hit = 0;
} mg;
void mg_round(int m, int n) {   // (part_verify: the verdict)
    if (!mg.on) return;
    ++mg.rounds;
    mg.pending = true;
    mg.all = m == n;
}
void mg_draft(int y, const std::vector<int>& whole, const std::vector<int>& out) {   // (part_draft: the next drafts)
    if (!mg.on) return;
    if (mg.pending && mg.all) {
        ++mg.all_kept;
        const size_t c = (size_t) mg.n;
        if (mg.block.size() > c && mg.block[c] == y) {
            ++mg.next_hit;
            bool w = mg.block.size() >= c + 1 + out.size();
            for (size_t i = 0; w && i < out.size(); ++i) w = mg.block[c + 1 + i] == out[i];
            if (w) ++mg.win_hit;
        }
    }
    mg.pending = false;
    mg.block = whole;
    mg.n = (int) out.size();
}
std::string part_stats() const {
    char b[720];
    int k = std::snprintf(b, sizeof b, "pool: %lld verify rounds, %lld answers, %lld drafts from answers; own layers (verify) %.0f ms, sending %.0f ms, "
                  "waiting for answers %.0f ms (the part busy %.0f ms of it, the link the rest), %.1f MB sent",
                  (long long) part_rounds, (long long) part_waits, (long long) part_pre_hits, part_local_ms, part_net_ms, part_wait_ms,
                  part_remote_ms, part_tx_bytes / 1e6);
    if (pspec.launched > 0 && k > 0 && k < (int) sizeof b)
        k += std::snprintf(b + k, sizeof b - (size_t) k,
                           "; pipespec: %lld launched (%lld ngram, %lld draft), %lld full + %lld part hits, %lld aborts (%.0f ms tail), %lld discards, %.0f ms overlapped",
                           (long long) pspec.launched, (long long) pspec.src_ngram, (long long) pspec.src_draft,
                           (long long) pspec.hits_full, (long long) pspec.hits_part, (long long) pspec.aborts,
                           pspec.abort_ms, (long long) pspec.discards, pspec.overlap_ms);
    if (mg.on && k > 0 && k < (int) sizeof b)
        std::snprintf(b + k, sizeof b - (size_t) k, "; guess: %lld rounds, %lld all kept, %lld next = the block's, %lld "
                      "whole window guessed", (long long) mg.rounds, (long long) mg.all_kept, (long long) mg.next_hit,
                      (long long) mg.win_hit);
    return b;
}
