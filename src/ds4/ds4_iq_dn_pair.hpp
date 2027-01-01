// src/ds4/ds4_iq_dn_pair.hpp - Pure-C++ dispatch policy for down_kernel's PAIR (RW=4) form.
// Shared between src/ds4/ds4_iq.cu and unit tests (no CUDA/HIP dependency).
// Mode 2 (all 6 DeepSeek n_ff=2304 types: IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q2_K, NE=1..8)
// mirrors Delta 1.0 STRATA_DOWN72 / Basalt sub8 (MIT) while keeping RW=2's exact reduction order.
#pragma once

namespace maya::ds4::gguf::iq {

// Opt-in mode parser for MAYA_IQ_DN_PAIR:
//   0 = off (unset, empty, or '0')
//   1 = IQ3_XXS (NE=2..8) & IQ3_S (NE=8) — original conservative mode
//   2 = '2' or 'all'/'ALL': all 6 DeepSeek 256-value down types (IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/Q2_K, NE=1..8)
inline int parse_dn_pair_mode(const char* env) {
    if (env == nullptr || env[0] == '\0' || env[0] == '0') return 0;
    if (env[0] == '2' || env[0] == 'a' || env[0] == 'A') return 2;
    return 1;
}

// Backwards-compatible boolean helper.
inline bool parse_dn_pair_env(const char* env) {
    return parse_dn_pair_mode(env) != 0;
}

// Compile-time type/NE eligibility for down_kernel PAIR (RW=4, LPR=8), mode 1:
// IQ3_XXS NE=2..8 and IQ3_S NE=8 (IQ3_XXS NE=1 loses on small G wave granularity; IQ3_S NE=4..6 spills registers).
constexpr bool dn_pair_type_ok(int type, int ne, int iq3_xxs, int iq3_s) {
    return (type == iq3_xxs && ne > 1 && ne <= 8) || (type == iq3_s && ne == 8);
}

// Extended compile-time eligibility for mode 2 (Delta 1.0 STRATA_DOWN72 coverage on n_ff=2304):
// IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q2_K across NE=1..8 (8 lanes/row, 4 rows/warp, 9 full sub-block steps).
constexpr bool dn_pair_type_ok_ext(int type, int ne, int iq2_xxs, int iq2_xs, int iq2_s, int iq3_xxs, int iq3_s,
                                   int q2_k) {
    return ne >= 1 && ne <= 8 &&
           (type == iq2_xxs || type == iq2_xs || type == iq2_s || type == iq3_xxs || type == iq3_s || type == q2_k);
}

// Runtime shape guard: PAIR eliminates RW=2's 8-lane tail idle cycle only when n_ff's 32-value sub-blocks
// do not divide 16 evenly (e.g. DeepSeek-V4.1-Flash n_ff=2304 -> 72 = 4.5 * 16; Hy4 n_ff=1536 -> 48 = 3 * 16 skips).
constexpr bool dn_pair_shape_ok(unsigned grid_x, int n_ff) {
    return (grid_x % 2u) == 0u && n_ff >= 512 && (n_ff % 32) == 0 && (n_ff / 32) >= 16 && ((n_ff / 32) % 16) != 0;
}

}   // namespace maya::ds4::gguf::iq
