/*
DingusPPC - The Experimental PowerPC Macintosh emulator
Copyright (C) 2018-26 The DingusPPC Development Team
          (See CREDITS.MD for more details)

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
*/

/** @file AltiVec (Velocity Engine) instruction emulation for G4 CPUs.

    Register layout: see VecReg in ppcemu.h. Lane-independent operations loop
    over the raw arrays; anything that depends on element order goes through
    the VEC_* accessors that translate PowerPC element numbers.
*/

#include "ppcemu.h"
#include "ppcmmu.h"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__wasm_simd128__) && !defined(DPPC_NO_VSIMD)
#include <wasm_simd128.h>
#define DPPC_VSIMD 1
#endif

#ifdef DPPC_ALTIVEC

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "ppcaltivec.cpp assumes a little-endian host"
#endif

using namespace dppc_interpreter;

namespace {

// ---------------------------------------------------------------- decoding
inline int vD(uint32_t op) { return (op >> 21) & 0x1F; }
inline int vA(uint32_t op) { return (op >> 16) & 0x1F; }
inline int vB(uint32_t op) { return (op >> 11) & 0x1F; }
inline int vC(uint32_t op) { return (op >>  6) & 0x1F; }

inline VecReg& VR(int n) { return ppc_state.vr[n]; }

inline void vec_check() {
    if (!(ppc_state.msr & MSR::VEC)) [[unlikely]]
        ppc_exception_handler(Except_Type::EXC_VEC_UNAVAIL, 0);
}

inline void set_sat() { ppc_state.vscr |= VSCR::SAT; }

inline uint32_t vec_ea(uint32_t op) {
    int ra = (op >> 16) & 0x1F;
    int rb = (op >> 11) & 0x1F;
    return (ra ? ppc_state.gpr[ra] : 0) + ppc_state.gpr[rb];
}

// ------------------------------------------------------------- saturation
template <class T>
inline T sat(int64_t v) {
    if (v > (int64_t)std::numeric_limits<T>::max()) { set_sat(); return std::numeric_limits<T>::max(); }
    if (v < (int64_t)std::numeric_limits<T>::min()) { set_sat(); return std::numeric_limits<T>::min(); }
    return (T)v;
}

// --------------------------------------------------------- floating point
// AltiVec arithmetic always rounds to nearest, independent of FPSCR[RN],
// which the FPU code mirrors into the host rounding mode.
struct RoundNearest {
    int saved;
    bool changed;
    RoundNearest() : saved(0), changed((ppc_state.fpscr & 3) != 0) {
        if (changed) { saved = std::fegetround(); std::fesetround(FE_TONEAREST); }
    }
    ~RoundNearest() { if (changed) std::fesetround(saved); }
};

inline uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline float u2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

inline bool is_nan(float f) { return (f2u(f) & 0x7FFFFFFF) > 0x7F800000; }
inline float quiet(float f) { return u2f(f2u(f) | 0x00400000); }

// Non-Java mode flushes denormal inputs and results to zero (sign kept).
inline float nj_in(float f) {
    if ((ppc_state.vscr & VSCR::NJ) && (f2u(f) & 0x7F800000) == 0)
        return u2f(f2u(f) & 0x80000000);
    return f;
}
inline float nj_out(float f) { return nj_in(f); }

// Default NaN result handling: propagate the first NaN operand (quieted).
inline float nan_res(float r, float a, float b) {
    if (!is_nan(r)) return r;
    if (is_nan(a)) return quiet(a);
    if (is_nan(b)) return quiet(b);
    return u2f(0x7FC00000);
}
inline float nan_res3(float r, float a, float b, float c) {
    if (!is_nan(r)) return r;
    if (is_nan(a)) return quiet(a);
    if (is_nan(b)) return quiet(b);
    if (is_nan(c)) return quiet(c);
    return u2f(0x7FC00000);
}

template <class F>
inline void vfp_binop(uint32_t op, F f) {
    vec_check();
    RoundNearest rn;
    VecReg& d = VR(vD(op));
    const VecReg a = VR(vA(op)), b = VR(vB(op));
    for (int i = 0; i < 4; i++) {
        float x = nj_in(a.f32[i]), y = nj_in(b.f32[i]);
        d.f32[i] = nj_out(nan_res(f(x, y), x, y));
    }
}

template <class F>
inline void vfp_unop(uint32_t op, F f) {
    vec_check();
    RoundNearest rn;
    VecReg& d = VR(vD(op));
    const VecReg b = VR(vB(op));
    for (int i = 0; i < 4; i++) {
        float y = nj_in(b.f32[i]);
        float r = is_nan(y) ? quiet(y) : f(y);
        d.f32[i] = nj_out(r);
    }
}

// ----------------------------------------------------------- integer ops
template <class Arr, class F>
inline void vbin(uint32_t op, Arr VecReg::*arr, F f) {
    vec_check();
    VecReg& d = VR(vD(op));
    const VecReg a = VR(vA(op)), b = VR(vB(op));
    constexpr int n = sizeof(Arr) / sizeof((a.*arr)[0]);
    for (int i = 0; i < n; i++)
        (d.*arr)[i] = f((a.*arr)[i], (b.*arr)[i]);
}

inline void set_cr6(bool all_true, bool all_false) {
    ppc_state.cr = (ppc_state.cr & ~0x000000F0u) |
                   (all_true ? 0x80u : 0) | (all_false ? 0x20u : 0);
}

// Compare: lanes get all-ones/zero; Rc=1 also records CR6.
template <field_rc rec, class Arr, class F>
inline void vcmp(uint32_t op, Arr VecReg::*arr, F f) {
    vec_check();
    VecReg& d = VR(vD(op));
    const VecReg a = VR(vA(op)), b = VR(vB(op));
    using E = std::remove_reference_t<decltype((d.*arr)[0])>;
    constexpr int n = sizeof(Arr) / sizeof(E);
    bool all_t = true, all_f = true;
    for (int i = 0; i < n; i++) {
        bool r = f((a.*arr)[i], (b.*arr)[i]);
        (d.*arr)[i] = r ? (E)~(E)0 : (E)0;
        all_t &= r;
        all_f &= !r;
    }
    if (rec)
        set_cr6(all_t, all_f);
}

template <class T> inline T rotl(T v, unsigned s) {
    constexpr unsigned w = sizeof(T) * 8;
    s &= w - 1;
    return s ? (T)((v << s) | (v >> (w - s))) : v;
}

} // anonymous namespace

// ======================================================= loads / stores

void dppc_interpreter::altivec_lvx(uint32_t op) {
    vec_check();
    uint32_t ea = vec_ea(op) & ~15u;
    VecReg& d = VR(vD(op));
    uint64_t hi = mmu_read_vmem<uint64_t>(op, ea);
    uint64_t lo = mmu_read_vmem<uint64_t>(op, ea + 8);
    d.u64[1] = hi;
    d.u64[0] = lo;
}

void dppc_interpreter::altivec_lvxl(uint32_t op) { altivec_lvx(op); }

void dppc_interpreter::altivec_stvx(uint32_t op) {
    vec_check();
    uint32_t ea = vec_ea(op) & ~15u;
    const VecReg s = VR(vD(op));
    mmu_write_vmem<uint64_t>(op, ea, s.u64[1]);
    mmu_write_vmem<uint64_t>(op, ea + 8, s.u64[0]);
}

void dppc_interpreter::altivec_stvxl(uint32_t op) { altivec_stvx(op); }

void dppc_interpreter::altivec_lvebx(uint32_t op) {
    vec_check();
    uint32_t ea = vec_ea(op);
    VEC_B(VR(vD(op)), ea & 15) = mmu_read_vmem<uint8_t>(op, ea);
}

void dppc_interpreter::altivec_lvehx(uint32_t op) {
    vec_check();
    uint32_t ea = vec_ea(op) & ~1u;
    VEC_H(VR(vD(op)), (ea & 15) >> 1) = mmu_read_vmem<uint16_t>(op, ea);
}

void dppc_interpreter::altivec_lvewx(uint32_t op) {
    vec_check();
    uint32_t ea = vec_ea(op) & ~3u;
    VEC_W(VR(vD(op)), (ea & 15) >> 2) = mmu_read_vmem<uint32_t>(op, ea);
}

void dppc_interpreter::altivec_stvebx(uint32_t op) {
    vec_check();
    uint32_t ea = vec_ea(op);
    mmu_write_vmem<uint8_t>(op, ea, VEC_B(VR(vD(op)), ea & 15));
}

void dppc_interpreter::altivec_stvehx(uint32_t op) {
    vec_check();
    uint32_t ea = vec_ea(op) & ~1u;
    mmu_write_vmem<uint16_t>(op, ea, VEC_H(VR(vD(op)), (ea & 15) >> 1));
}

void dppc_interpreter::altivec_stvewx(uint32_t op) {
    vec_check();
    uint32_t ea = vec_ea(op) & ~3u;
    mmu_write_vmem<uint32_t>(op, ea, VEC_W(VR(vD(op)), (ea & 15) >> 2));
}

void dppc_interpreter::altivec_lvsl(uint32_t op) {
    vec_check();
    unsigned sh = vec_ea(op) & 15;
    VecReg& d = VR(vD(op));
    for (unsigned i = 0; i < 16; i++)
        VEC_B(d, i) = uint8_t(sh + i);
}

void dppc_interpreter::altivec_lvsr(uint32_t op) {
    vec_check();
    unsigned sh = vec_ea(op) & 15;
    VecReg& d = VR(vD(op));
    for (unsigned i = 0; i < 16; i++)
        VEC_B(d, i) = uint8_t(16 - sh + i);
}

// Data stream touch hints: no cache model, so these are no-ops. They do not
// raise the AltiVec unavailable exception.
void dppc_interpreter::altivec_dst(uint32_t) {}
void dppc_interpreter::altivec_dstst(uint32_t) {}
void dppc_interpreter::altivec_dss(uint32_t) {}

// ================================================================= VSCR

void dppc_interpreter::altivec_mfvscr(uint32_t op) {
    vec_check();
    VecReg& d = VR(vD(op));
    d.u64[0] = d.u64[1] = 0;
    VEC_W(d, 3) = ppc_state.vscr & (VSCR::NJ | VSCR::SAT);
}

void dppc_interpreter::altivec_mtvscr(uint32_t op) {
    vec_check();
    ppc_state.vscr = VEC_W(VR(vB(op)), 3) & (VSCR::NJ | VSCR::SAT);
}

// ======================================================= integer arithmetic

void dppc_interpreter::altivec_vaddubm(uint32_t op) { vbin(op, &VecReg::u8,  [](uint8_t a, uint8_t b)   { return uint8_t(a + b); }); }
void dppc_interpreter::altivec_vadduhm(uint32_t op) { vbin(op, &VecReg::u16, [](uint16_t a, uint16_t b) { return uint16_t(a + b); }); }
void dppc_interpreter::altivec_vadduwm(uint32_t op) { vbin(op, &VecReg::u32, [](uint32_t a, uint32_t b) { return a + b; }); }
void dppc_interpreter::altivec_vsububm(uint32_t op) { vbin(op, &VecReg::u8,  [](uint8_t a, uint8_t b)   { return uint8_t(a - b); }); }
void dppc_interpreter::altivec_vsubuhm(uint32_t op) { vbin(op, &VecReg::u16, [](uint16_t a, uint16_t b) { return uint16_t(a - b); }); }
void dppc_interpreter::altivec_vsubuwm(uint32_t op) { vbin(op, &VecReg::u32, [](uint32_t a, uint32_t b) { return a - b; }); }

void dppc_interpreter::altivec_vaddubs(uint32_t op) { vbin(op, &VecReg::u8,  [](uint8_t a, uint8_t b)   { return sat<uint8_t>(int64_t(a) + b); }); }
void dppc_interpreter::altivec_vadduhs(uint32_t op) { vbin(op, &VecReg::u16, [](uint16_t a, uint16_t b) { return sat<uint16_t>(int64_t(a) + b); }); }
void dppc_interpreter::altivec_vadduws(uint32_t op) { vbin(op, &VecReg::u32, [](uint32_t a, uint32_t b) { return sat<uint32_t>(int64_t(a) + b); }); }
void dppc_interpreter::altivec_vaddsbs(uint32_t op) { vbin(op, &VecReg::s8,  [](int8_t a, int8_t b)     { return sat<int8_t>(int64_t(a) + b); }); }
void dppc_interpreter::altivec_vaddshs(uint32_t op) { vbin(op, &VecReg::s16, [](int16_t a, int16_t b)   { return sat<int16_t>(int64_t(a) + b); }); }
void dppc_interpreter::altivec_vaddsws(uint32_t op) { vbin(op, &VecReg::s32, [](int32_t a, int32_t b)   { return sat<int32_t>(int64_t(a) + b); }); }
void dppc_interpreter::altivec_vsububs(uint32_t op) { vbin(op, &VecReg::u8,  [](uint8_t a, uint8_t b)   { return sat<uint8_t>(int64_t(a) - b); }); }
void dppc_interpreter::altivec_vsubuhs(uint32_t op) { vbin(op, &VecReg::u16, [](uint16_t a, uint16_t b) { return sat<uint16_t>(int64_t(a) - b); }); }
void dppc_interpreter::altivec_vsubuws(uint32_t op) { vbin(op, &VecReg::u32, [](uint32_t a, uint32_t b) { return sat<uint32_t>(int64_t(a) - b); }); }
void dppc_interpreter::altivec_vsubsbs(uint32_t op) { vbin(op, &VecReg::s8,  [](int8_t a, int8_t b)     { return sat<int8_t>(int64_t(a) - b); }); }
void dppc_interpreter::altivec_vsubshs(uint32_t op) { vbin(op, &VecReg::s16, [](int16_t a, int16_t b)   { return sat<int16_t>(int64_t(a) - b); }); }
void dppc_interpreter::altivec_vsubsws(uint32_t op) { vbin(op, &VecReg::s32, [](int32_t a, int32_t b)   { return sat<int32_t>(int64_t(a) - b); }); }

void dppc_interpreter::altivec_vaddcuw(uint32_t op) { vbin(op, &VecReg::u32, [](uint32_t a, uint32_t b) { return uint32_t((uint64_t(a) + b) >> 32); }); }
void dppc_interpreter::altivec_vsubcuw(uint32_t op) { vbin(op, &VecReg::u32, [](uint32_t a, uint32_t b) { return uint32_t(a >= b); }); }

void dppc_interpreter::altivec_vmaxub(uint32_t op) { vbin(op, &VecReg::u8,  [](uint8_t a, uint8_t b)   { return std::max(a, b); }); }
void dppc_interpreter::altivec_vmaxuh(uint32_t op) { vbin(op, &VecReg::u16, [](uint16_t a, uint16_t b) { return std::max(a, b); }); }
void dppc_interpreter::altivec_vmaxuw(uint32_t op) { vbin(op, &VecReg::u32, [](uint32_t a, uint32_t b) { return std::max(a, b); }); }
void dppc_interpreter::altivec_vmaxsb(uint32_t op) { vbin(op, &VecReg::s8,  [](int8_t a, int8_t b)     { return std::max(a, b); }); }
void dppc_interpreter::altivec_vmaxsh(uint32_t op) { vbin(op, &VecReg::s16, [](int16_t a, int16_t b)   { return std::max(a, b); }); }
void dppc_interpreter::altivec_vmaxsw(uint32_t op) { vbin(op, &VecReg::s32, [](int32_t a, int32_t b)   { return std::max(a, b); }); }
void dppc_interpreter::altivec_vminub(uint32_t op) { vbin(op, &VecReg::u8,  [](uint8_t a, uint8_t b)   { return std::min(a, b); }); }
void dppc_interpreter::altivec_vminuh(uint32_t op) { vbin(op, &VecReg::u16, [](uint16_t a, uint16_t b) { return std::min(a, b); }); }
void dppc_interpreter::altivec_vminuw(uint32_t op) { vbin(op, &VecReg::u32, [](uint32_t a, uint32_t b) { return std::min(a, b); }); }
void dppc_interpreter::altivec_vminsb(uint32_t op) { vbin(op, &VecReg::s8,  [](int8_t a, int8_t b)     { return std::min(a, b); }); }
void dppc_interpreter::altivec_vminsh(uint32_t op) { vbin(op, &VecReg::s16, [](int16_t a, int16_t b)   { return std::min(a, b); }); }
void dppc_interpreter::altivec_vminsw(uint32_t op) { vbin(op, &VecReg::s32, [](int32_t a, int32_t b)   { return std::min(a, b); }); }

void dppc_interpreter::altivec_vavgub(uint32_t op) { vbin(op, &VecReg::u8,  [](uint8_t a, uint8_t b)   { return uint8_t((uint32_t(a) + b + 1) >> 1); }); }
void dppc_interpreter::altivec_vavguh(uint32_t op) { vbin(op, &VecReg::u16, [](uint16_t a, uint16_t b) { return uint16_t((uint32_t(a) + b + 1) >> 1); }); }
void dppc_interpreter::altivec_vavguw(uint32_t op) { vbin(op, &VecReg::u32, [](uint32_t a, uint32_t b) { return uint32_t((uint64_t(a) + b + 1) >> 1); }); }
void dppc_interpreter::altivec_vavgsb(uint32_t op) { vbin(op, &VecReg::s8,  [](int8_t a, int8_t b)     { return int8_t((int32_t(a) + b + 1) >> 1); }); }
void dppc_interpreter::altivec_vavgsh(uint32_t op) { vbin(op, &VecReg::s16, [](int16_t a, int16_t b)   { return int16_t((int32_t(a) + b + 1) >> 1); }); }
void dppc_interpreter::altivec_vavgsw(uint32_t op) { vbin(op, &VecReg::s32, [](int32_t a, int32_t b)   { return int32_t((int64_t(a) + b + 1) >> 1); }); }

// ================================================================ logical

void dppc_interpreter::altivec_vand(uint32_t op)  { vbin(op, &VecReg::u64, [](uint64_t a, uint64_t b) { return a & b; }); }
void dppc_interpreter::altivec_vandc(uint32_t op) { vbin(op, &VecReg::u64, [](uint64_t a, uint64_t b) { return a & ~b; }); }
void dppc_interpreter::altivec_vor(uint32_t op)   { vbin(op, &VecReg::u64, [](uint64_t a, uint64_t b) { return a | b; }); }
void dppc_interpreter::altivec_vxor(uint32_t op)  { vbin(op, &VecReg::u64, [](uint64_t a, uint64_t b) { return a ^ b; }); }
void dppc_interpreter::altivec_vnor(uint32_t op)  { vbin(op, &VecReg::u64, [](uint64_t a, uint64_t b) { return ~(a | b); }); }

void dppc_interpreter::altivec_vsel(uint32_t op) {
    vec_check();
    VecReg& d = VR(vD(op));
    const VecReg a = VR(vA(op)), b = VR(vB(op)), c = VR(vC(op));
    for (int i = 0; i < 2; i++)
        d.u64[i] = (a.u64[i] & ~c.u64[i]) | (b.u64[i] & c.u64[i]);
}

// ======================================================== shifts / rotates

void dppc_interpreter::altivec_vrlb(uint32_t op) { vbin(op, &VecReg::u8,  [](uint8_t a, uint8_t b)   { return rotl<uint8_t>(a, b); }); }
void dppc_interpreter::altivec_vrlh(uint32_t op) { vbin(op, &VecReg::u16, [](uint16_t a, uint16_t b) { return rotl<uint16_t>(a, b); }); }
void dppc_interpreter::altivec_vrlw(uint32_t op) { vbin(op, &VecReg::u32, [](uint32_t a, uint32_t b) { return rotl<uint32_t>(a, b); }); }
void dppc_interpreter::altivec_vslb(uint32_t op) { vbin(op, &VecReg::u8,  [](uint8_t a, uint8_t b)   { return uint8_t(a << (b & 7)); }); }
void dppc_interpreter::altivec_vslh(uint32_t op) { vbin(op, &VecReg::u16, [](uint16_t a, uint16_t b) { return uint16_t(a << (b & 15)); }); }
void dppc_interpreter::altivec_vslw(uint32_t op) { vbin(op, &VecReg::u32, [](uint32_t a, uint32_t b) { return a << (b & 31); }); }
void dppc_interpreter::altivec_vsrb(uint32_t op) { vbin(op, &VecReg::u8,  [](uint8_t a, uint8_t b)   { return uint8_t(a >> (b & 7)); }); }
void dppc_interpreter::altivec_vsrh(uint32_t op) { vbin(op, &VecReg::u16, [](uint16_t a, uint16_t b) { return uint16_t(a >> (b & 15)); }); }
void dppc_interpreter::altivec_vsrw(uint32_t op) { vbin(op, &VecReg::u32, [](uint32_t a, uint32_t b) { return a >> (b & 31); }); }
void dppc_interpreter::altivec_vsrab(uint32_t op) { vbin(op, &VecReg::s8,  [](int8_t a, int8_t b)   { return int8_t(a >> (b & 7)); }); }
void dppc_interpreter::altivec_vsrah(uint32_t op) { vbin(op, &VecReg::s16, [](int16_t a, int16_t b) { return int16_t(a >> (b & 15)); }); }
void dppc_interpreter::altivec_vsraw(uint32_t op) { vbin(op, &VecReg::s32, [](int32_t a, int32_t b) { return int32_t(a >> (b & 31)); }); }

// Whole-register shifts by bits (vsl/vsr) use the low 3 bits of byte 15 of vB.
void dppc_interpreter::altivec_vsl(uint32_t op) {
    vec_check();
    const VecReg a = VR(vA(op));
    unsigned sh = VEC_B(VR(vB(op)), 15) & 7;
    VecReg& d = VR(vD(op));
    if (sh) {
        d.u64[1] = (a.u64[1] << sh) | (a.u64[0] >> (64 - sh));
        d.u64[0] = a.u64[0] << sh;
    } else {
        d = a;
    }
}

void dppc_interpreter::altivec_vsr(uint32_t op) {
    vec_check();
    const VecReg a = VR(vA(op));
    unsigned sh = VEC_B(VR(vB(op)), 15) & 7;
    VecReg& d = VR(vD(op));
    if (sh) {
        d.u64[0] = (a.u64[0] >> sh) | (a.u64[1] << (64 - sh));
        d.u64[1] = a.u64[1] >> sh;
    } else {
        d = a;
    }
}

// Whole-register shifts by octets use bits 1-4 of byte 15 of vB.
void dppc_interpreter::altivec_vslo(uint32_t op) {
    vec_check();
    const VecReg a = VR(vA(op));
    unsigned sh = (VEC_B(VR(vB(op)), 15) >> 3) & 15;
    VecReg r;
    for (unsigned i = 0; i < 16; i++)
        VEC_B(r, i) = (i + sh < 16) ? VEC_B(a, i + sh) : 0;
    VR(vD(op)) = r;
}

void dppc_interpreter::altivec_vsro(uint32_t op) {
    vec_check();
    const VecReg a = VR(vA(op));
    unsigned sh = (VEC_B(VR(vB(op)), 15) >> 3) & 15;
    VecReg r;
    for (unsigned i = 0; i < 16; i++)
        VEC_B(r, i) = (i >= sh) ? VEC_B(a, i - sh) : 0;
    VR(vD(op)) = r;
}

void dppc_interpreter::altivec_vsldoi(uint32_t op) {
    vec_check();
    const VecReg a = VR(vA(op)), b = VR(vB(op));
    unsigned sh = (op >> 6) & 15;
#ifdef DPPC_VSIMD
    // Host layout: r.u8[k] = k >= sh ? a.u8[k - sh] : b.u8[k + 16 - sh].
    // swizzle yields 0 for indices >= 16 (the negative ones wrap there too).
    const v128_t iota = wasm_i8x16_make(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    const v128_t ia = wasm_i8x16_sub(iota, wasm_i8x16_splat((int8_t)sh));
    const v128_t ib = wasm_i8x16_add(ia, wasm_i8x16_splat(16));
    wasm_v128_store(&VR(vD(op)), wasm_v128_or(
        wasm_i8x16_swizzle(wasm_v128_load(&a), ia),
        wasm_i8x16_swizzle(wasm_v128_load(&b), ib)));
    return;
#endif
    VecReg r;
    for (unsigned i = 0; i < 16; i++) {
        unsigned j = i + sh;
        VEC_B(r, i) = j < 16 ? VEC_B(a, j) : VEC_B(b, j - 16);
    }
    VR(vD(op)) = r;
}

void dppc_interpreter::altivec_vperm(uint32_t op) {
    vec_check();
    const VecReg a = VR(vA(op)), b = VR(vB(op)), c = VR(vC(op));
#ifdef DPPC_VSIMD
    // PowerPC selector j picks host byte (j & 15) ^ 15 of a (j < 16) or b.
    const v128_t vc = wasm_v128_load(&c);
    const v128_t h  = wasm_v128_xor(wasm_v128_and(vc, wasm_i8x16_splat(15)), wasm_i8x16_splat(15));
    const v128_t useb = wasm_i8x16_ne(wasm_v128_and(vc, wasm_i8x16_splat(16)), wasm_i8x16_splat(0));
    wasm_v128_store(&VR(vD(op)), wasm_v128_bitselect(
        wasm_i8x16_swizzle(wasm_v128_load(&b), h),
        wasm_i8x16_swizzle(wasm_v128_load(&a), h), useb));
    return;
#endif
    VecReg r;
    for (unsigned i = 0; i < 16; i++) {
        unsigned j = VEC_B(c, i) & 31;
        VEC_B(r, i) = j < 16 ? VEC_B(a, j) : VEC_B(b, j - 16);
    }
    VR(vD(op)) = r;
}

// ================================================================= merges

#define MERGE(name, ACC, N, base)                                    \
void dppc_interpreter::name(uint32_t op) {                           \
    vec_check();                                                     \
    const VecReg a = VR(vA(op)), b = VR(vB(op));                     \
    VecReg r;                                                        \
    for (unsigned i = 0; i < N / 2; i++) {                           \
        ACC(r, 2 * i)     = ACC(a, base + i);                        \
        ACC(r, 2 * i + 1) = ACC(b, base + i);                        \
    }                                                                \
    VR(vD(op)) = r;                                                  \
}
MERGE(altivec_vmrghb, VEC_B, 16, 0)
MERGE(altivec_vmrglb, VEC_B, 16, 8)
MERGE(altivec_vmrghh, VEC_H, 8, 0)
MERGE(altivec_vmrglh, VEC_H, 8, 4)
MERGE(altivec_vmrghw, VEC_W, 4, 0)
MERGE(altivec_vmrglw, VEC_W, 4, 2)
#undef MERGE

// ================================================================= splats

void dppc_interpreter::altivec_vspltb(uint32_t op) {
    vec_check();
    uint8_t v = VEC_B(VR(vB(op)), vA(op) & 15);
    std::memset(VR(vD(op)).u8, v, 16);
}

void dppc_interpreter::altivec_vsplth(uint32_t op) {
    vec_check();
    uint16_t v = VEC_H(VR(vB(op)), vA(op) & 7);
    VecReg& d = VR(vD(op));
    for (auto& e : d.u16) e = v;
}

void dppc_interpreter::altivec_vspltw(uint32_t op) {
    vec_check();
    uint32_t v = VEC_W(VR(vB(op)), vA(op) & 3);
    VecReg& d = VR(vD(op));
    for (auto& e : d.u32) e = v;
}

static inline int32_t simm5(uint32_t op) { return int32_t(vA(op) << 27) >> 27; }

void dppc_interpreter::altivec_vspltisb(uint32_t op) {
    vec_check();
    std::memset(VR(vD(op)).u8, uint8_t(simm5(op)), 16);
}

void dppc_interpreter::altivec_vspltish(uint32_t op) {
    vec_check();
    VecReg& d = VR(vD(op));
    for (auto& e : d.u16) e = uint16_t(simm5(op));
}

void dppc_interpreter::altivec_vspltisw(uint32_t op) {
    vec_check();
    VecReg& d = VR(vD(op));
    for (auto& e : d.u32) e = uint32_t(simm5(op));
}

// ================================================================== packs
// Source elements 0..N-1 come from vA, N..2N-1 from vB (PowerPC order).

#define PACK(name, SRC, DST, N, conv)                                \
void dppc_interpreter::name(uint32_t op) {                           \
    vec_check();                                                     \
    const VecReg a = VR(vA(op)), b = VR(vB(op));                     \
    VecReg r;                                                        \
    for (unsigned i = 0; i < N; i++) {                               \
        DST(r, i)     = conv(SRC(a, i));                             \
        DST(r, i + N) = conv(SRC(b, i));                             \
    }                                                                \
    VR(vD(op)) = r;                                                  \
}
#define TRUNC8(x)  uint8_t(x)
#define TRUNC16(x) uint16_t(x)
PACK(altivec_vpkuhum, VEC_H,  VEC_B,  8, TRUNC8)
PACK(altivec_vpkuwum, VEC_W,  VEC_H,  4, TRUNC16)
PACK(altivec_vpkuhus, VEC_H,  VEC_B,  8, sat<uint8_t>)
PACK(altivec_vpkuwus, VEC_W,  VEC_H,  4, sat<uint16_t>)
PACK(altivec_vpkswus, VEC_SW, VEC_H,  4, sat<uint16_t>)
PACK(altivec_vpkswss, VEC_SW, VEC_SH, 4, sat<int16_t>)
#ifdef DPPC_VSIMD
// Host layout: the low half of the result comes from vB, the high half from vA.
void dppc_interpreter::altivec_vpkshus(uint32_t op) {
    vec_check();
    const v128_t a = wasm_v128_load(&VR(vA(op))), b = wasm_v128_load(&VR(vB(op)));
    // as unsigned, any negative or > 255 halfword is > 255
    const v128_t lim = wasm_i16x8_splat(255);
    if (wasm_v128_any_true(wasm_v128_or(wasm_u16x8_gt(a, lim), wasm_u16x8_gt(b, lim))))
        set_sat();
    wasm_v128_store(&VR(vD(op)), wasm_u8x16_narrow_i16x8(b, a));
}
void dppc_interpreter::altivec_vpkshss(uint32_t op) {
    vec_check();
    const v128_t a = wasm_v128_load(&VR(vA(op))), b = wasm_v128_load(&VR(vB(op)));
    const v128_t r = wasm_i8x16_narrow_i16x8(b, a);
    // saturated iff re-extending the result differs from the input
    if (wasm_v128_any_true(wasm_v128_or(
            wasm_v128_xor(wasm_i16x8_extend_low_i8x16(r), b),
            wasm_v128_xor(wasm_i16x8_extend_high_i8x16(r), a))))
        set_sat();
    wasm_v128_store(&VR(vD(op)), r);
}
#else
PACK(altivec_vpkshus, VEC_SH, VEC_B,  8, sat<uint8_t>)
PACK(altivec_vpkshss, VEC_SH, VEC_SB, 8, sat<int8_t>)
#endif

static inline uint16_t pack_pixel(uint32_t w) {
    return uint16_t(((w >> 9) & 0xFC00) | ((w >> 6) & 0x03E0) | ((w >> 3) & 0x001F));
}
PACK(altivec_vpkpx, VEC_W, VEC_H, 4, pack_pixel)
#undef PACK
#undef TRUNC8
#undef TRUNC16

// ================================================================ unpacks
// Unpacks read vB. "High" takes elements 0..N-1, "low" takes N..2N-1.

#define UNPACK(name, SRC, DST, N, base, conv)                        \
void dppc_interpreter::name(uint32_t op) {                           \
    vec_check();                                                     \
    const VecReg b = VR(vB(op));                                     \
    VecReg r;                                                        \
    for (unsigned i = 0; i < N; i++)                                 \
        DST(r, i) = conv(SRC(b, base + i));                          \
    VR(vD(op)) = r;                                                  \
}
#define SEXT(x) (x)
static inline uint32_t unpack_pixel(uint16_t h) {
    return ((h & 0x8000) ? 0xFF000000u : 0) | (uint32_t((h >> 10) & 0x1F) << 16) |
           (uint32_t((h >> 5) & 0x1F) << 8) | (h & 0x1F);
}
UNPACK(altivec_vupkhsb, VEC_SB, VEC_SH, 8, 0, SEXT)
UNPACK(altivec_vupklsb, VEC_SB, VEC_SH, 8, 8, SEXT)
UNPACK(altivec_vupkhsh, VEC_SH, VEC_SW, 4, 0, SEXT)
UNPACK(altivec_vupklsh, VEC_SH, VEC_SW, 4, 4, SEXT)
UNPACK(altivec_vupkhpx, VEC_H,  VEC_W,  4, 0, unpack_pixel)
UNPACK(altivec_vupklpx, VEC_H,  VEC_W,  4, 4, unpack_pixel)
#undef UNPACK
#undef SEXT

// ======================================================= even/odd multiply

#define MULEO(name, SRC, DST, N, odd, T)                             \
void dppc_interpreter::name(uint32_t op) {                           \
    vec_check();                                                     \
    const VecReg a = VR(vA(op)), b = VR(vB(op));                     \
    VecReg r;                                                        \
    for (unsigned i = 0; i < N; i++)                                 \
        DST(r, i) = T(SRC(a, 2 * i + odd)) * T(SRC(b, 2 * i + odd)); \
    VR(vD(op)) = r;                                                  \
}
MULEO(altivec_vmuleub, VEC_B,  VEC_H,  8, 0, uint32_t)
MULEO(altivec_vmuloub, VEC_B,  VEC_H,  8, 1, uint32_t)
MULEO(altivec_vmulesb, VEC_SB, VEC_SH, 8, 0, int32_t)
MULEO(altivec_vmulosb, VEC_SB, VEC_SH, 8, 1, int32_t)
MULEO(altivec_vmuleuh, VEC_H,  VEC_W,  4, 0, uint32_t)
MULEO(altivec_vmulouh, VEC_H,  VEC_W,  4, 1, uint32_t)
MULEO(altivec_vmulesh, VEC_SH, VEC_SW, 4, 0, int32_t)
MULEO(altivec_vmulosh, VEC_SH, VEC_SW, 4, 1, int32_t)
#undef MULEO

// ======================================================= multiply-add / sum

void dppc_interpreter::altivec_vmhaddshs(uint32_t op) {
    vec_check();
    const VecReg a = VR(vA(op)), b = VR(vB(op)), c = VR(vC(op));
    VecReg& d = VR(vD(op));
#ifdef DPPC_VSIMD
    {
        const v128_t va = wasm_v128_load(&a), vb = wasm_v128_load(&b), vc = wasm_v128_load(&c);
        const v128_t lo = wasm_i32x4_add(wasm_i32x4_shr(wasm_i32x4_extmul_low_i16x8(va, vb), 15),
                                         wasm_i32x4_extend_low_i16x8(vc));
        const v128_t hi = wasm_i32x4_add(wasm_i32x4_shr(wasm_i32x4_extmul_high_i16x8(va, vb), 15),
                                         wasm_i32x4_extend_high_i16x8(vc));
        const v128_t r = wasm_i16x8_narrow_i32x4(lo, hi);
        if (wasm_v128_any_true(wasm_v128_or(
                wasm_v128_xor(wasm_i32x4_extend_low_i16x8(r), lo),
                wasm_v128_xor(wasm_i32x4_extend_high_i16x8(r), hi))))
            set_sat();
        wasm_v128_store(&d, r);
        return;
    }
#endif
    for (int i = 0; i < 8; i++) {
        int32_t p = int32_t(a.s16[i]) * b.s16[i];
        d.s16[i] = sat<int16_t>(int64_t(p >> 15) + c.s16[i]);
    }
}

void dppc_interpreter::altivec_vmhraddshs(uint32_t op) {
    vec_check();
    const VecReg a = VR(vA(op)), b = VR(vB(op)), c = VR(vC(op));
    VecReg& d = VR(vD(op));
    for (int i = 0; i < 8; i++) {
        int32_t p = int32_t(a.s16[i]) * b.s16[i] + 0x4000;
        d.s16[i] = sat<int16_t>(int64_t(p >> 15) + c.s16[i]);
    }
}

void dppc_interpreter::altivec_vmladduhm(uint32_t op) {
    vec_check();
    const VecReg a = VR(vA(op)), b = VR(vB(op)), c = VR(vC(op));
    VecReg& d = VR(vD(op));
    for (int i = 0; i < 8; i++)
        d.u16[i] = uint16_t(uint32_t(a.u16[i]) * b.u16[i] + c.u16[i]);
}

// The word sums below are lane-local: each word gathers the bytes/halfwords
// that lie inside it, so iterating the raw arrays is order-independent.
void dppc_interpreter::altivec_vmsumubm(uint32_t op) {
    vec_check();
    const VecReg a = VR(vA(op)), b = VR(vB(op)), c = VR(vC(op));
    VecReg& d = VR(vD(op));
    for (int i = 0; i < 4; i++) {
        uint32_t s = c.u32[i];
        for (int j = 0; j < 4; j++)
            s += uint32_t(a.u8[4 * i + j]) * b.u8[4 * i + j];
        d.u32[i] = s;
    }
}

void dppc_interpreter::altivec_vmsummbm(uint32_t op) {
    vec_check();
    const VecReg a = VR(vA(op)), b = VR(vB(op)), c = VR(vC(op));
    VecReg& d = VR(vD(op));
    for (int i = 0; i < 4; i++) {
        int32_t s = c.s32[i];
        for (int j = 0; j < 4; j++)
            s += int32_t(a.s8[4 * i + j]) * int32_t(b.u8[4 * i + j]);
        d.s32[i] = s;
    }
}

void dppc_interpreter::altivec_vmsumuhm(uint32_t op) {
    vec_check();
    const VecReg a = VR(vA(op)), b = VR(vB(op)), c = VR(vC(op));
    VecReg& d = VR(vD(op));
    for (int i = 0; i < 4; i++)
        d.u32[i] = c.u32[i] + uint32_t(a.u16[2 * i]) * b.u16[2 * i] +
                   uint32_t(a.u16[2 * i + 1]) * b.u16[2 * i + 1];
}

void dppc_interpreter::altivec_vmsumuhs(uint32_t op) {
    vec_check();
    const VecReg a = VR(vA(op)), b = VR(vB(op)), c = VR(vC(op));
    VecReg& d = VR(vD(op));
    for (int i = 0; i < 4; i++) {
        int64_t s = int64_t(c.u32[i]) + int64_t(uint32_t(a.u16[2 * i]) * b.u16[2 * i]) +
                    int64_t(uint32_t(a.u16[2 * i + 1]) * b.u16[2 * i + 1]);
        d.u32[i] = sat<uint32_t>(s);
    }
}

void dppc_interpreter::altivec_vmsumshm(uint32_t op) {
    vec_check();
    const VecReg a = VR(vA(op)), b = VR(vB(op)), c = VR(vC(op));
    VecReg& d = VR(vD(op));
    for (int i = 0; i < 4; i++)
        d.u32[i] = uint32_t(c.s32[i] + int32_t(a.s16[2 * i]) * b.s16[2 * i] +
                            int32_t(a.s16[2 * i + 1]) * b.s16[2 * i + 1]);
}

void dppc_interpreter::altivec_vmsumshs(uint32_t op) {
    vec_check();
    const VecReg a = VR(vA(op)), b = VR(vB(op)), c = VR(vC(op));
    VecReg& d = VR(vD(op));
    for (int i = 0; i < 4; i++) {
        int64_t s = int64_t(c.s32[i]) + int64_t(int32_t(a.s16[2 * i]) * b.s16[2 * i]) +
                    int64_t(int32_t(a.s16[2 * i + 1]) * b.s16[2 * i + 1]);
        d.s32[i] = sat<int32_t>(s);
    }
}

void dppc_interpreter::altivec_vsum4ubs(uint32_t op) {
    vec_check();
    const VecReg a = VR(vA(op)), b = VR(vB(op));
    VecReg& d = VR(vD(op));
    for (int i = 0; i < 4; i++) {
        int64_t s = b.u32[i];
        for (int j = 0; j < 4; j++) s += a.u8[4 * i + j];
        d.u32[i] = sat<uint32_t>(s);
    }
}

void dppc_interpreter::altivec_vsum4sbs(uint32_t op) {
    vec_check();
    const VecReg a = VR(vA(op)), b = VR(vB(op));
    VecReg& d = VR(vD(op));
    for (int i = 0; i < 4; i++) {
        int64_t s = b.s32[i];
        for (int j = 0; j < 4; j++) s += a.s8[4 * i + j];
        d.s32[i] = sat<int32_t>(s);
    }
}

void dppc_interpreter::altivec_vsum4shs(uint32_t op) {
    vec_check();
    const VecReg a = VR(vA(op)), b = VR(vB(op));
    VecReg& d = VR(vD(op));
    for (int i = 0; i < 4; i++)
        d.s32[i] = sat<int32_t>(int64_t(b.s32[i]) + a.s16[2 * i] + a.s16[2 * i + 1]);
}

void dppc_interpreter::altivec_vsum2sws(uint32_t op) {
    vec_check();
    const VecReg a = VR(vA(op)), b = VR(vB(op));
    VecReg r;
    for (unsigned i = 0; i < 4; i += 2) {
        VEC_SW(r, i) = 0;
        VEC_SW(r, i + 1) = sat<int32_t>(int64_t(VEC_SW(a, i)) + VEC_SW(a, i + 1) + VEC_SW(b, i + 1));
    }
    VR(vD(op)) = r;
}

void dppc_interpreter::altivec_vsumsws(uint32_t op) {
    vec_check();
    const VecReg a = VR(vA(op)), b = VR(vB(op));
    int64_t s = int64_t(VEC_SW(b, 3));
    for (unsigned i = 0; i < 4; i++) s += VEC_SW(a, i);
    VecReg r;
    r.u64[0] = r.u64[1] = 0;
    VEC_SW(r, 3) = sat<int32_t>(s);
    VR(vD(op)) = r;
}

// ================================================================ compares

template <field_rc rec> void dppc_interpreter::altivec_vcmpequbx(uint32_t op) { vcmp<rec>(op, &VecReg::u8,  [](uint8_t a, uint8_t b)   { return a == b; }); }
template <field_rc rec> void dppc_interpreter::altivec_vcmpequhx(uint32_t op) { vcmp<rec>(op, &VecReg::u16, [](uint16_t a, uint16_t b) { return a == b; }); }
template <field_rc rec> void dppc_interpreter::altivec_vcmpequwx(uint32_t op) { vcmp<rec>(op, &VecReg::u32, [](uint32_t a, uint32_t b) { return a == b; }); }
template <field_rc rec> void dppc_interpreter::altivec_vcmpgtubx(uint32_t op) { vcmp<rec>(op, &VecReg::u8,  [](uint8_t a, uint8_t b)   { return a > b; }); }
template <field_rc rec> void dppc_interpreter::altivec_vcmpgtuhx(uint32_t op) { vcmp<rec>(op, &VecReg::u16, [](uint16_t a, uint16_t b) { return a > b; }); }
template <field_rc rec> void dppc_interpreter::altivec_vcmpgtuwx(uint32_t op) { vcmp<rec>(op, &VecReg::u32, [](uint32_t a, uint32_t b) { return a > b; }); }
template <field_rc rec> void dppc_interpreter::altivec_vcmpgtsbx(uint32_t op) { vcmp<rec>(op, &VecReg::s8,  [](int8_t a, int8_t b)     { return a > b; }); }
template <field_rc rec> void dppc_interpreter::altivec_vcmpgtshx(uint32_t op) { vcmp<rec>(op, &VecReg::s16, [](int16_t a, int16_t b)   { return a > b; }); }
template <field_rc rec> void dppc_interpreter::altivec_vcmpgtswx(uint32_t op) { vcmp<rec>(op, &VecReg::s32, [](int32_t a, int32_t b)   { return a > b; }); }

// Float compares write all-ones/zero masks into the u32 view.
template <field_rc rec, class F>
static inline void vcmpfp(uint32_t op, F f) {
    vec_check();
    VecReg& d = VR(vD(op));
    const VecReg a = VR(vA(op)), b = VR(vB(op));
    bool all_t = true, all_f = true;
    for (int i = 0; i < 4; i++) {
        bool r = f(nj_in(a.f32[i]), nj_in(b.f32[i]));
        d.u32[i] = r ? 0xFFFFFFFFu : 0;
        all_t &= r;
        all_f &= !r;
    }
    if (rec)
        set_cr6(all_t, all_f);
}

template <field_rc rec> void dppc_interpreter::altivec_vcmpeqfpx(uint32_t op) { vcmpfp<rec>(op, [](float a, float b) { return a == b; }); }
template <field_rc rec> void dppc_interpreter::altivec_vcmpgefpx(uint32_t op) { vcmpfp<rec>(op, [](float a, float b) { return a >= b; }); }
template <field_rc rec> void dppc_interpreter::altivec_vcmpgtfpx(uint32_t op) { vcmpfp<rec>(op, [](float a, float b) { return a > b; }); }

// Bounds compare: bit 0 = !(a <= b), bit 1 = !(a >= -b). CR6[2] = all in bounds.
template <field_rc rec> void dppc_interpreter::altivec_vcmpbfpx(uint32_t op) {
    vec_check();
    VecReg& d = VR(vD(op));
    const VecReg a = VR(vA(op)), b = VR(vB(op));
    bool all_in = true;
    for (int i = 0; i < 4; i++) {
        float x = nj_in(a.f32[i]), y = nj_in(b.f32[i]);
        uint32_t r = 0;
        if (!(x <= y))  r |= 0x80000000u;
        if (!(x >= -y)) r |= 0x40000000u;
        d.u32[i] = r;
        all_in &= (r == 0);
    }
    if (rec)
        set_cr6(false, all_in);
}

#define INST_RC(fn) \
    template void dppc_interpreter::fn<RC0>(uint32_t); \
    template void dppc_interpreter::fn<RC1>(uint32_t);
INST_RC(altivec_vcmpequbx) INST_RC(altivec_vcmpequhx) INST_RC(altivec_vcmpequwx)
INST_RC(altivec_vcmpgtubx) INST_RC(altivec_vcmpgtuhx) INST_RC(altivec_vcmpgtuwx)
INST_RC(altivec_vcmpgtsbx) INST_RC(altivec_vcmpgtshx) INST_RC(altivec_vcmpgtswx)
INST_RC(altivec_vcmpeqfpx) INST_RC(altivec_vcmpgefpx) INST_RC(altivec_vcmpgtfpx)
INST_RC(altivec_vcmpbfpx)
#undef INST_RC

// ========================================================== floating point

void dppc_interpreter::altivec_vaddfp(uint32_t op) { vfp_binop(op, [](float a, float b) { return a + b; }); }
void dppc_interpreter::altivec_vsubfp(uint32_t op) { vfp_binop(op, [](float a, float b) { return a - b; }); }

void dppc_interpreter::altivec_vmaxfp(uint32_t op) {
    vfp_binop(op, [](float a, float b) {
        if (is_nan(a) || is_nan(b)) return u2f(0x7FC00000); // fixed up by nan_res
        if (a == b) return std::signbit(a) ? b : a;         // max(+0,-0) = +0
        return a > b ? a : b;
    });
}

void dppc_interpreter::altivec_vminfp(uint32_t op) {
    vfp_binop(op, [](float a, float b) {
        if (is_nan(a) || is_nan(b)) return u2f(0x7FC00000);
        if (a == b) return std::signbit(a) ? a : b;         // min(+0,-0) = -0
        return a < b ? a : b;
    });
}

void dppc_interpreter::altivec_vmaddfp(uint32_t op) {
    vec_check();
    RoundNearest rn;
    VecReg& d = VR(vD(op));
    const VecReg a = VR(vA(op)), b = VR(vB(op)), c = VR(vC(op));
    for (int i = 0; i < 4; i++) {
        float x = nj_in(a.f32[i]), y = nj_in(b.f32[i]), z = nj_in(c.f32[i]);
        // vD = vA * vC + vB
        d.f32[i] = nj_out(nan_res3(std::fmaf(x, z, y), x, y, z));
    }
}

void dppc_interpreter::altivec_vnmsubfp(uint32_t op) {
    vec_check();
    RoundNearest rn;
    VecReg& d = VR(vD(op));
    const VecReg a = VR(vA(op)), b = VR(vB(op)), c = VR(vC(op));
    for (int i = 0; i < 4; i++) {
        float x = nj_in(a.f32[i]), y = nj_in(b.f32[i]), z = nj_in(c.f32[i]);
        // vD = -(vA * vC - vB)
        float r = std::fmaf(x, z, -y);
        r = is_nan(r) ? nan_res3(r, x, y, z) : -r;
        d.f32[i] = nj_out(r);
    }
}

void dppc_interpreter::altivec_vrefp(uint32_t op)     { vfp_unop(op, [](float b) { return 1.0f / b; }); }
void dppc_interpreter::altivec_vrsqrtefp(uint32_t op) { vfp_unop(op, [](float b) { return 1.0f / std::sqrt(b); }); }
void dppc_interpreter::altivec_vexptefp(uint32_t op)  { vfp_unop(op, [](float b) { return std::exp2(b); }); }
void dppc_interpreter::altivec_vlogefp(uint32_t op)   { vfp_unop(op, [](float b) { return std::log2(b); }); }
void dppc_interpreter::altivec_vrfin(uint32_t op)     { vfp_unop(op, [](float b) { return std::nearbyint(b); }); }
void dppc_interpreter::altivec_vrfiz(uint32_t op)     { vfp_unop(op, [](float b) { return std::trunc(b); }); }
void dppc_interpreter::altivec_vrfip(uint32_t op)     { vfp_unop(op, [](float b) { return std::ceil(b); }); }
void dppc_interpreter::altivec_vrfim(uint32_t op)     { vfp_unop(op, [](float b) { return std::floor(b); }); }

// Fixed-point conversions; the UIMM field (vA) is the binary scale.
void dppc_interpreter::altivec_vcfux(uint32_t op) {
    vec_check();
    RoundNearest rn;
    int sc = vA(op);
    VecReg& d = VR(vD(op));
    const VecReg b = VR(vB(op));
    for (int i = 0; i < 4; i++)
        d.f32[i] = std::ldexp(float(b.u32[i]), -sc);
}

void dppc_interpreter::altivec_vcfsx(uint32_t op) {
    vec_check();
    RoundNearest rn;
    int sc = vA(op);
    VecReg& d = VR(vD(op));
    const VecReg b = VR(vB(op));
    for (int i = 0; i < 4; i++)
        d.f32[i] = std::ldexp(float(b.s32[i]), -sc);
}

void dppc_interpreter::altivec_vctuxs(uint32_t op) {
    vec_check();
    int sc = vA(op);
    VecReg& d = VR(vD(op));
    const VecReg b = VR(vB(op));
    for (int i = 0; i < 4; i++) {
        float x = b.f32[i];
        if (is_nan(x)) { d.u32[i] = 0; set_sat(); continue; }
        double v = std::trunc(std::ldexp(double(x), sc));
        if (v > 4294967295.0) { d.u32[i] = 0xFFFFFFFFu; set_sat(); }
        else if (v < 0.0)     { d.u32[i] = 0; set_sat(); }
        else                  d.u32[i] = uint32_t(v);
    }
}

void dppc_interpreter::altivec_vctsxs(uint32_t op) {
    vec_check();
    int sc = vA(op);
    VecReg& d = VR(vD(op));
    const VecReg b = VR(vB(op));
    for (int i = 0; i < 4; i++) {
        float x = b.f32[i];
        if (is_nan(x)) { d.s32[i] = 0; set_sat(); continue; }
        double v = std::trunc(std::ldexp(double(x), sc));
        if (v > 2147483647.0)       { d.s32[i] = INT32_MAX; set_sat(); }
        else if (v < -2147483648.0) { d.s32[i] = INT32_MIN; set_sat(); }
        else                        d.s32[i] = int32_t(v);
    }
}

#endif // DPPC_ALTIVEC
