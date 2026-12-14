// WebAssembly JIT for hot pre-decoded blocks (Emscripten builds only).
// Included by ppcexec.cpp after the Blk/BlkEntry definitions.
//
// Each hot block becomes a tiny wasm module importing the emulator's memory
// and function table. Its single function f(pc0) -> i executes the block and
// returns the index of the instruction that stopped it with exec_flags set,
// or n when the block ran to completion -- the same contract as the
// interpreter loop in ppc_exec_blocks. GPRs, CR and CTR are cached in wasm
// locals and written back before any call that may observe them.
//
// On by default; --env DPPC_NO_JIT=1 falls back to the block interpreter.
// A module holds a region: the hot block plus blocks reachable from it in
// the same page (loop + br_table, internal transitions do the dispatcher's
// time/validity work inline). Most integer, branch, SPR/CR, FP load/store
// and common AltiVec instructions are emitted inline (AltiVec via wasm SIMD).
// Measured (Chrome, M4 Pro, Mac OS X 10.1.5): Dock magnification 41-43 fps
// vs 27-29 interpreted; deterministic boot to guest 100 s 28.0 s vs 34.1 s.
// Exits to other regions are linked through per-exit cells and a jump cache
// for indirect branches (link_core, needs wasm tail calls); DPPC_JIT_LINK=0
// disables. A region can be entered at any member block (third parameter),
// so a hot loop is compiled once however the dispatcher re-enters it.

#include <emscripten.h>
#include <unordered_map>
#include <vector>

extern TLBEntry* pCurITLB1;   // ppcmmu.cpp

namespace {

// block executions before compiling / live compiled blocks (V8 code space);
// DPPC_JIT_HOT and DPPC_JIT_SLOTS override for tuning
// JIT_HOT: compiling costs ~100 us per region all-in, so only code that keeps running is
// worth it (boot to guest 100 s: 25.9 s at 1000, 23.8 s at 6000, 23.5 s at 12000).
uint32_t JIT_HOT = 8000, JIT_MAX_SLOTS = 8192;
// Calls from compiled code back into the emulator cross a module boundary,
// which costs more than the interpreter's own dispatch; only blocks with at
// most this many non-inlined instructions are worth compiling.
uint32_t JIT_MAX_CALLS = 64;
// Region limits: member blocks per module (0 = one block per module, no
// internal transitions) and total instructions. DPPC_JIT_REGION /
// DPPC_JIT_REGION_INSNS.
uint32_t JIT_REGION_MAX = 16, JIT_REGION_INSNS = 400;
bool g_jit_real = false;       // time flavour compiled code was generated for
// DPPC_JIT_XSTATS: dispatcher entry / exit counters (jit_stats_dump)
bool g_jit_xs = false;
uint64_t g_jx_jit, g_jx_int, g_jx_same, g_jx_cross, g_jx_fall, g_jx_other, g_jx_inth[4], g_jx_inti;
double g_jx_tgen, g_jx_tinst;
uint64_t g_jx_dec_coll, g_jx_dec_new, g_jx_dec_pgen, g_jx_dec_raw;   // block decodes by cause
// Set by compiled code that tail-called into another region (link_core):
// the dispatcher's page state (pc_real, eb_end) no longer matches ppc_state.pc.
uint32_t g_jit_xpage;
bool g_jit_nolink = false;
// Link cells, 8 words: {target pc, host address of the region's first block,
// table slot, epoch, guest address of the region's first block, member index
// of the target}; see g_jit_link_epoch in ppcexec.cpp. Allocated in chunks that never move
// (compiled code holds their addresses), recycled with the region.
struct JitCells {
    static constexpr unsigned CHUNK = 4096;
    std::vector<uint32_t*> chunks;
    std::vector<uint32_t*> free;
    uint32_t* get() {
        if (free.empty()) {
            uint32_t* c = static_cast<uint32_t*>(calloc(CHUNK, 32));
            chunks.push_back(c);
            for (unsigned i = CHUNK; i--;) free.push_back(c + 8 * i);
        }
        uint32_t* c = free.back(); free.pop_back();
        return c;
    }
    void put(std::vector<uint32_t*>& v) {
        for (uint32_t* c : v) { std::memset(c, 0, 32); free.push_back(c); }
        v.clear();
    }
    void clear_all() { for (uint32_t* c : chunks) std::memset(c, 0, CHUNK * 32); }
};
JitCells g_jit_cells;
// Jump cache for indirect exits: cells indexed by (target pc >> 2).
constexpr uint32_t JIT_JC_SIZE = 8192;
uint32_t g_jit_jc[JIT_JC_SIZE * 8];
uint64_t g_jit_link_fills;
EM_JS(int, jit_js_tailcalls, (), {
    // (func (result i32) return_call 0)
    try {
        return WebAssembly.validate(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 127, 3, 2, 1, 0,
            10, 6, 1, 4, 0, 18, 0, 11])) ? 1 : 0;
    } catch (e) { return 0; }
});
// Same-page calls stay inside the region: bl to a member block, blr back to
// the block after a member bl. DPPC_JIT_NO_CALLRET disables.
bool g_jit_callret = true;
// DPPC_JIT_NO_MULTI=1: regions are only entered at their first block (every
// hot block then gets a region of its own, most of them copies).
bool g_jit_multi = true;

EM_JS(int, jit_js_install, (const uint8_t* p, int len, int slot), {
    try {
        var m = new WebAssembly.Module(HEAPU8.slice(p, p + len));
        var inst = new WebAssembly.Instance(m, {e: {m: wasmMemory, t: wasmTable}});
        wasmTable.set(slot, inst.exports.f);
        return 1;
    } catch (e) {
        if (!globalThis.__dppcJitErr) { globalThis.__dppcJitErr = 1; console.error("dppc jit:", e); }
        return 0;
    }
});
EM_JS(int, jit_js_grow, (int n), { return wasmTable.grow(n); });

// Compiled code depends only on a block's decoded contents (opcodes and
// handlers; the block address is a parameter), so it is cached by a hash of
// those and survives the block table's constant re-decoding (direct-mapped
// collisions, icbi generation bumps). Identical code at different addresses
// shares one module.
// A region is the hot (entry) block plus blocks reachable from it through
// static successors in the same guest page. Its code is position
// independent (entry pc and host address are parameters), so the cache is
// keyed by the entry block's contents hash; a candidate is attached to a
// (re)decoded block only after the raw words of every other member have
// been compared with guest memory at the new location (jit_region_fits).
struct JitMember { int32_t off; uint32_t n; uint32_t raw_at; bool open_end; uint64_t jh; };
struct JitRegion {
    std::vector<JitMember> m;      // member blocks; m[0] is the first (entry) block
    std::vector<uint32_t>  raw;    // their instruction words as stored in memory
    PPCOpcode*             grabber = nullptr;
    bool                   fp_sens = false;  // some member has FP instructions: valid for `grabber` only
    std::vector<uint32_t*> cells;            // link cells of its exits
};
struct JitState {
    std::vector<uint32_t> slots;   // table indices we own
    std::vector<uint64_t> key;     // key[k] = entry contents hash compiled into slots[k]
    std::vector<uint8_t>  used;
    std::vector<JitRegion> reg;    // reg[k] = what slots[k] contains
    std::vector<uint32_t> free;    // free positions in slots[]
    std::unordered_multimap<uint64_t, uint32_t> map;  // entry contents hash -> k
    unsigned              evict = 0;
    uint64_t              compiled = 0, failed = 0, evicted = 0, reused = 0;
    uint64_t              blocks = 0, insns = 0, bytes = 0, misfit = 0;
};
JitState g_jit;

bool jit_enabled() {
    static const bool on = [] {
        if (const char* e = getenv("DPPC_JIT_HOT")) JIT_HOT = strtoul(e, nullptr, 0);
        if (const char* e = getenv("DPPC_JIT_MAXCALLS")) JIT_MAX_CALLS = strtoul(e, nullptr, 0);
        if (const char* e = getenv("DPPC_JIT_REGION")) JIT_REGION_MAX = std::min<uint32_t>(strtoul(e, nullptr, 0), 64);
        if (const char* e = getenv("DPPC_JIT_REGION_INSNS")) JIT_REGION_INSNS = strtoul(e, nullptr, 0);
        // verification and tracing compare one dispatcher step at a time
        if (getenv("DPPC_JIT_VERIFY") || getenv("DPPC_JIT_TRACE")) JIT_REGION_MAX = 0;
        g_jit_xs = getenv("DPPC_JIT_XSTATS") != nullptr;
        g_jit_callret = getenv("DPPC_JIT_NO_CALLRET") == nullptr;
        g_jit_multi = getenv("DPPC_JIT_NO_MULTI") == nullptr;
        // Region linking needs wasm tail calls. (An earlier version did the
        // whole dispatcher lookup inline at every exit: no gain, modules
        // 45 -> 75 MB. The cells keep an exit to two compares.)
        const char* lk = getenv("DPPC_JIT_LINK");
        g_jit_nolink = (lk && *lk == '0') || JIT_REGION_MAX == 0 || !jit_js_tailcalls();
        g_jit_link_wrap = [] { g_jit_cells.clear_all(); std::memset(g_jit_jc, 0, sizeof g_jit_jc); };
        if (const char* e = getenv("DPPC_JIT_SLOTS")) JIT_MAX_SLOTS = strtoul(e, nullptr, 0) & ~255u;
        // On by default (regions + wide inline coverage beat the interpreter);
        // --env DPPC_NO_JIT=1 disables it.
        return getenv("DPPC_NO_JIT") == nullptr;
    }();
    return on;
}

// ---- wasm byte emitter ----
struct WasmBuf {
    std::vector<uint8_t> v;
    void b(uint8_t x) { v.push_back(x); }
    void u(uint32_t x) { do { uint8_t c = x & 0x7F; x >>= 7; if (x) c |= 0x80; b(c); } while (x); }
    void s(int32_t x) {
        for (;;) {
            uint8_t c = x & 0x7F; x >>= 7;
            if ((x == 0 && !(c & 0x40)) || (x == -1 && (c & 0x40))) { b(c); return; }
            b(c | 0x80);
        }
    }
    void s64(int64_t x) {
        for (;;) {
            uint8_t c = x & 0x7F; x >>= 7;
            if ((x == 0 && !(c & 0x40)) || (x == -1 && (c & 0x40))) { b(c); return; }
            b(c | 0x80);
        }
    }
    void str(const char* t) { size_t n = strlen(t); u(n); v.insert(v.end(), t, t + n); }
    void append_section(uint8_t id, const WasmBuf& body) { b(id); u(body.v.size()); v.insert(v.end(), body.v.begin(), body.v.end()); }
};

enum : uint8_t {
    W_BLOCK = 0x02, W_IF = 0x04, W_ELSE = 0x05, W_END = 0x0B, W_RETURN = 0x0F,
    W_CALL_IND = 0x11, W_SELECT = 0x1B,
    W_LGET = 0x20, W_LSET = 0x21, W_LTEE = 0x22,
    W_I32_LOAD = 0x28, W_I64_LOAD = 0x29, W_I32_LOAD8U = 0x2D, W_I32_LOAD16U = 0x2F,
    W_I32_STORE = 0x36, W_I64_STORE = 0x37, W_I32_STORE8 = 0x3A, W_I32_STORE16 = 0x3B,
    W_I32_CONST = 0x41,
    W_I32_EQZ = 0x45, W_I32_EQ = 0x46, W_I32_NE = 0x47, W_I32_LTS = 0x48, W_I32_LTU = 0x49,
    W_I32_GTS = 0x4A, W_I32_GTU = 0x4B,
    W_I32_ADD = 0x6A, W_I32_SUB = 0x6B, W_I32_AND = 0x71, W_I32_OR = 0x72,
    W_I32_SHL = 0x74, W_I32_SHRU = 0x76, W_I32_ROTL = 0x77, W_I32_ROTR = 0x78,
    W_I64_SUB = 0x7D,
    W_VOID = 0x40, W_T_I32 = 0x7F,
};
// type indices
enum : uint8_t { T_JIT = 0, T_OP = 1, T_RD = 2, T_WR = 3, T_LINK = 4, T_ENT = 5 };

constexpr unsigned C_CR = 32, C_CTR = 33, C_NUM = 34;  // cache slots: gpr0-31, cr, ctr
// params: L_PC0 = guest address of the region's first block, L_HOST = host
// address of the same instruction, L_ENT = member block to start at
// (function type T_ENT). Then i32 locals,
// then one i64 (L_VT).
constexpr unsigned L_PC0 = 0, L_HOST = 1, L_ENT = 2, L_CACHE = 3, L_EA = L_CACHE + C_NUM, L_TE = L_EA + 1,
                   L_T = L_TE + 1, L_T2 = L_T + 1, L_NEXT = L_T2 + 1,
                   L_LT = L_NEXT + 1, L_LH = L_LT + 1, L_LB = L_LH + 1, L_LG = L_LB + 1,  // link_core
                   L_I32_END = L_LG + 1, L_VT = L_I32_END, L_PARAMS = 3,
                   L_V0 = L_VT + 1, L_VX = L_V0 + 32, L_V_END = L_VX + 3;   // v128: VR cache, temporaries

inline uint32_t A(const void* p) { return uint32_t(uintptr_t(p)); }

// ---- wider inline coverage (agent B) ----
enum : uint8_t {
    W_UNREACHABLE = 0x00, W_LOOP = 0x03, W_BR_TABLE = 0x0E,
    W_I32_LES = 0x4C, W_I64_EQZ = 0x50, W_I64_GEU = 0x5A, W_T_I64 = 0x7E, W_RET_CALL_IND = 0x13, W_RET_CALL = 0x12, W_I64_EXTEND_I32_U = 0xAD,
    W_BR = 0x0C, W_BR_IF = 0x0D,
    W_F64_LOAD = 0x2B, W_F64_STORE = 0x39, W_I64_CONST = 0x42,
    W_I32_LEU = 0x4D,
    W_I32_CLZ = 0x67, W_I32_MUL = 0x6C, W_I32_DIVS = 0x6D, W_I32_DIVU = 0x6E, W_I32_XOR = 0x73, W_I32_SHRS = 0x75,
    W_I64_ADD = 0x7C, W_I64_MUL = 0x7E, W_I64_SHRU = 0x88,
    W_I32_WRAP_I64 = 0xA7, W_I64_EXT_I32S = 0xAC, W_I64_EXT_I32U = 0xAD,
    W_F32_DEMOTE = 0xB6, W_F64_PROMOTE = 0xBB, W_I32_REINT_F32 = 0xBC, W_F32_REINT_I32 = 0xBE,
    W_I32_EXT8S = 0xC0, W_I32_EXT16S = 0xC1,
    W_I32_LOAD8S = 0x2C, W_I32_LOAD16S = 0x2E, W_I64_AND = 0x83, W_I64_OR = 0x84, W_I64_XOR = 0x85,
};
// 0xFD-prefixed SIMD opcodes used by the AltiVec emitters
enum : uint32_t {
    V_LOAD = 0x00, V_STORE = 0x0B, V_CONST = 0x0C, V_SHUFFLE = 0x0D, V_SWIZZLE = 0x0E,
    V_SPLAT8 = 0x0F, V_SPLAT16 = 0x10, V_SPLAT32 = 0x11, V_NE8 = 0x24, V_GTU16 = 0x32,
    V_NOT = 0x4D, V_AND = 0x4E, V_OR = 0x50, V_XOR = 0x51, V_BITSELECT = 0x52, V_ANY_TRUE = 0x53,
    V_NARROW16U = 0x66, V_ADD8 = 0x6E, V_SUB8 = 0x71, V_NARROW32S = 0x85, V_ADD16 = 0x8E, V_MUL16 = 0x95,
    V_EXTLO16S = 0xA7, V_EXTHI16S = 0xA8, V_SHRS32 = 0xAC, V_ADD32 = 0xAE, V_EXTMULLO16S = 0xBC, V_EXTMULHI16S = 0xBD,
};

// coverage statistics
uint64_t g_jit_cbhist[4];    // compiled modules with 0 / 1 / 2 / 3+ callbacks
uint64_t g_jit_hothist[4];   // blocks reaching JIT_HOT, by K_CALL count (before the MAXCALLS filter)
uint64_t g_jit_prof[2];      // DPPC_JIT_PROF: [0] instructions run in JIT code, [1] of those via callback
uint64_t g_jit_vstat[4];     // DPPC_JIT_VERIFY: compared, static skip, dynamic abort, mismatches
uint32_t g_jit_cbop[1 << 16];   // DPPC_JIT_PROF: executed callbacks by (primary << 10 | extended opcode)
bool jit_prof_on() { static const bool on = getenv("DPPC_JIT_PROF") != nullptr; return on; }

// slow path of hle_call() (ppcemu.h) for inlined bl / bcctr
uint32_t jit_hle_slow(uint32_t target) { return g_hle_enabled && hle_try_call(target); }

// Decoded form of the memory instructions the JIT inlines.
struct JMem { uint8_t size = 0; bool store = false, indexed = false, update = false, sext = false,
              brx = false, multi = false, fp = false; uint32_t amask = ~0u; };
bool jit_mem_decode(const BlkEntry& x, JMem& m) {
    const uint32_t o = x.op;
    switch (x.k) {
    case K_LWZ: m.size = 4; return true;
    case K_LBZ: m.size = 1; return true;
    case K_LHZ: m.size = 2; return true;
    case K_STW: m.size = 4; m.store = true; return true;
    case K_STB: m.size = 1; m.store = true; return true;
    case K_STH: m.size = 2; m.store = true; return true;
    case K_JLOAD: case K_JSTORE: case K_JFP: break;
    case K_JVEC:
        if ((o >> 26) != 31) return false;
        m.indexed = true;
        switch ((o >> 1) & 0x3FF) {
        case 103: case 359: m.size = 16; m.amask = ~15u; return true;                  // lvx
        case 231: case 487: m.size = 16; m.amask = ~15u; m.store = true; return true;  // stvx
        case 71:  m.size = 4; m.amask = ~3u; return true;                              // lvewx
        case 199: m.size = 4; m.amask = ~3u; m.store = true; return true;              // stvewx
        }
        return false;
    default: return false;
    }
    switch (o >> 26) {
    case 33: m.size = 4; m.update = true; break;
    case 35: m.size = 1; m.update = true; break;
    case 41: m.size = 2; m.update = true; break;
    case 42: m.size = 2; m.sext = true; break;
    case 43: m.size = 2; m.sext = m.update = true; break;
    case 37: m.size = 4; m.store = m.update = true; break;
    case 39: m.size = 1; m.store = m.update = true; break;
    case 45: m.size = 2; m.store = m.update = true; break;
    case 46: m.size = 4; m.multi = true; break;
    case 47: m.size = 4; m.multi = m.store = true; break;
    case 48: m.size = 4; m.fp = true; break;
    case 50: m.size = 8; m.fp = true; break;
    case 52: m.size = 4; m.fp = m.store = true; break;
    case 54: m.size = 8; m.fp = m.store = true; break;
    case 31:
        m.indexed = true;
        switch ((o >> 1) & 0x3FF) {
        case 23:  m.size = 4; break;
        case 87:  m.size = 1; break;
        case 279: m.size = 2; break;
        case 343: m.size = 2; m.sext = true; break;
        case 534: m.size = 4; m.brx = true; break;
        case 790: m.size = 2; m.brx = true; break;
        case 55:  m.size = 4; m.update = true; break;
        case 119: m.size = 1; m.update = true; break;
        case 311: m.size = 2; m.update = true; break;
        case 375: m.size = 2; m.sext = m.update = true; break;
        case 151: m.size = 4; m.store = true; break;
        case 215: m.size = 1; m.store = true; break;
        case 407: m.size = 2; m.store = true; break;
        case 662: m.size = 4; m.store = m.brx = true; break;
        case 918: m.size = 2; m.store = m.brx = true; break;
        case 183: m.size = 4; m.store = m.update = true; break;
        case 247: m.size = 1; m.store = m.update = true; break;
        case 439: m.size = 2; m.store = m.update = true; break;
        case 535: m.size = 4; m.fp = true; break;
        case 599: m.size = 8; m.fp = true; break;
        case 663: m.size = 4; m.fp = m.store = true; break;
        case 727: m.size = 8; m.fp = m.store = true; break;
        }
        break;
    }
    return m.size != 0;
}

// Member block of the region being compiled.
struct JitBlkInfo {
    const Blk* b;
    int32_t    off;       // byte offset of the block from the region's entry block
    uint32_t   raw0;      // first instruction word as stored in memory
    uint64_t   in;        // cache slots that hold valid values when the block is entered
    bool       open_end;  // last instruction is not a terminator: falls through to off + 4n
    bool       ret = false;   // follows a member bl: a blr in the region may return here
};

struct JitGen {
    WasmBuf c;                // function body
    uint32_t name_pc = 0;     // guest address for the module's name section
    uint8_t st[C_NUM] = {};   // 0 = not loaded, 1 = clean, 2 = dirty
    unsigned idx = 0;         // current instruction index (within the current block)
    int pc_at = 0;            // instruction whose address ppc_state.pc is known to hold (-1 = unknown)

    // ---- region context ----
    const JitBlkInfo* rb = nullptr;   // member blocks; rb[0] is the entry
    unsigned nblk = 1, cur = 0;       // number of members, member being emitted
    int32_t  boff = 0;                // rb[cur].off
    bool looped = false;      // block 0 can be re-entered from inside the region
    bool no_chain = false;    // never emit internal transitions (scan pass, DPPC_JIT_REGION=0)
    std::vector<uint32_t*>* cells = nullptr;   // link cells allocated for this module (null: scan pass)
    bool has_call = false;    // a callback into the emulator was emitted earlier in this block
    bool dead = false;        // this block's code ended with an unconditional exit
    bool vec_ok = false;      // MSR[VEC] already tested in this block (gen_vec)
    uint8_t vst[32] = {};     // VR cache state, as st[]
    bool uses_vec = false;    // v128 locals are needed
    bool inv_seen = false;    // scan pass: an invalidate() has been emitted
    uint64_t ld_mask = 0;     // scan pass: slots loaded from memory before the first invalidate()

    static uint32_t slot_addr(unsigned r) {
        if (r < 32) return A(&ppc_state.gpr[r]);
        if (r == C_CR) return A(&ppc_state.cr);
        return A(&ppc_state.spr[SPR::CTR]);
    }
    void i32c(int32_t x) { c.b(W_I32_CONST); c.s(x); }
    void op(uint8_t o) { c.b(o); }
    void lget(unsigned l) { c.b(W_LGET); c.u(l); }
    void lset(unsigned l) { c.b(W_LSET); c.u(l); }
    void ltee(unsigned l) { c.b(W_LTEE); c.u(l); }
    void mem(uint8_t o, uint32_t align, uint32_t off) { c.b(o); c.u(align); c.u(off); }
    void load_abs(uint32_t addr) { i32c(0); mem(W_I32_LOAD, 2, addr); }

    // push cached register value
    void use(unsigned r) {
        prep(r);
        lget(L_CACHE + r);
    }
    // must be called at top level (not inside a conditional) before use()
    void prep(unsigned r) {
        if (st[r]) return;
        load_abs(slot_addr(r)); lset(L_CACHE + r); st[r] = 1;
        if (!inv_seen) ld_mask |= 1ull << r;
    }
    // pop value into register
    void def(unsigned r) { lset(L_CACHE + r); st[r] = 2; }
    // emit stores of dirty registers without changing tracked state
    void writeback() {
        for (unsigned r = 0; r < C_NUM; r++)
            if (st[r] == 2) { i32c(0); lget(L_CACHE + r); mem(W_I32_STORE, 2, slot_addr(r)); }
        vwriteback();
    }
    void flush_clean() { writeback(); for (auto& s : st) if (s == 2) s = 1; for (auto& s : vst) if (s == 2) s = 1; }
    // Called after every callback that may have changed guest registers.
    void invalidate() { for (auto& s : st) s = 0; for (auto& s : vst) s = 0; inv_seen = has_call = true; vec_ok = false; }
    // ppc_state.pc = address of the current instruction
    void store_pc() {
        if (!idx && !cur && !looped) return;  // dispatcher already set pc = pc0
        const int32_t d = boff + int32_t(idx << 2);
        i32c(0); lget(L_PC0); if (d) { i32c(d); op(W_I32_ADD); } mem(W_I32_STORE, 2, A(&ppc_state.pc));
    }
    int find_block(int32_t off) const {
        if (no_chain || !rb) return -1;
        for (unsigned j = looped ? 0 : 1; j < nblk; j++) if (rb[j].off == off) return int(j);
        return -1;
    }
    // Internal transition (from agent A's design). The current block has
    // executed `done` instructions and continues at byte offset `toff` from
    // the region entry. If that is a member block, emit everything the
    // dispatcher would do between the two blocks and jump there without
    // leaving the function:
    //   - guest time for `done` instructions (minus one when `fold`: taken
    //     bc with nonzero displacement, see branch_folding()) / realtime
    //     poll countdown; if a timer is due or exec_timer is set, fall out;
    //   - block validity: first word of the target unchanged; page
    //     generation unchanged if this block called into the emulator;
    //   - load cache slots the target expects (rb[t].in) and lacks here.
    // When any check fails nothing has been changed and control falls
    // through to the code the caller emits next, which must be the complete
    // exit to the dispatcher (store_pc, NIA/exec_flags if a branch, ret_idx).
    // Preconditions: the caller emitted writeback() (ppc_state registers are
    // current), exec_flags is 0, and `depth` = number of wasm blocks/ifs the
    // caller has open at this point inside the instruction's own code.
    bool goto_block(int32_t toff, unsigned done, bool fold, unsigned depth) {
        const int t = find_block(toff);
        if (t < 0) return false;
        c.b(W_BLOCK); c.b(W_VOID);
        unsigned k = done;
        if (!g_jit_real) {
            if (fold && !disable_branch_folding) k--;
            i32c(0); mem(W_I64_LOAD, 3, A(&g_virt_time));
            if (k) {
                i32c(0); mem(W_I64_LOAD, 3, A(&g_blk_instr_period));
                if (k > 1) { c.b(W_I64_CONST); c.s64(k); op(W_I64_MUL); }
                op(W_I64_ADD);
            }
            ltee(L_VT);
            i32c(0); mem(W_I64_LOAD, 3, A(&g_blk_event_deadline)); op(W_I64_GEU);
            c.b(W_BR_IF); c.u(0);
            i32c(0); mem(W_I32_LOAD8U, 0, A(&exec_timer)); c.b(W_BR_IF); c.u(0);
        } else {
            i32c(0); mem(W_I32_LOAD8U, 0, A(&exec_timer)); c.b(W_BR_IF); c.u(0);
            i32c(0); mem(W_I64_LOAD, 3, A(&g_rt_near_deadline)); op(W_I64_EQZ); op(W_I32_EQZ);
            c.b(W_IF); c.b(W_VOID);
            load_abs(A(&g_blk_rt_countdown)); i32c(int32_t(done)); op(W_I32_SUB); ltee(L_T2);
            i32c(0); op(W_I32_LES); c.b(W_BR_IF); c.u(1);
            i32c(0); lget(L_T2); mem(W_I32_STORE, 2, A(&g_blk_rt_countdown));
            c.b(W_END);
        }
        lget(L_HOST); if (toff) { i32c(toff); op(W_I32_ADD); } mem(W_I32_LOAD, 0, 0);
        i32c(int32_t(rb[t].raw0)); op(W_I32_NE); c.b(W_BR_IF); c.u(0);
        if (has_call) { load_abs(A(&g_jit_stale)); c.b(W_BR_IF); c.u(0); }
        if (!g_jit_real && k) { i32c(0); lget(L_VT); mem(W_I64_STORE, 3, A(&g_virt_time)); }
        for (unsigned r = 0; r < C_NUM; r++)
            if ((rb[t].in >> r & 1) && !st[r]) { load_abs(slot_addr(r)); lset(L_CACHE + r); }
        if (nblk > 1) { i32c(t); lset(L_NEXT); }
        c.b(W_BR); c.u(depth + 1 + (nblk - 1 - cur));
        c.b(W_END);
        return true;
    }
    // Region linking: leave this region by tail-calling the compiled region
    // of the block at guest address L_LT (any page). Inline: guest time /
    // poll countdown for `done` instructions as the dispatcher would do,
    // then this exit's link cell (target pc and epoch, see g_jit_link_epoch).
    // On a miss nothing is changed, the cell is left for the dispatcher to
    // fill and control falls through to the caller's normal exit.
    // Registers must have been written back.
    // `indirect` (blr, bctr): the target varies, so instead of a cell of its
    // own the exit uses the shared jump cache, indexed by the target.
    void link_core(unsigned done, unsigned ret, bool indirect = false) {
        if (g_jit_nolink) return;
        lget(L_LT);
        if (indirect) {
            lget(L_LT); i32c(3); op(W_I32_SHL); i32c(int32_t((JIT_JC_SIZE - 1) << 5)); op(W_I32_AND);
            i32c(int32_t(A(g_jit_jc))); op(W_I32_ADD);
        } else {
            uint32_t* const cell = cells ? g_jit_cells.get() : nullptr;
            if (cells) cells->push_back(cell);
            i32c(int32_t(A(cell)));
        }
        i32c(int32_t(done)); i32c(int32_t(ret));
        c.b(W_RET_CALL); c.u(1);   // jit_link_helper: returns `ret` on a miss
    }
    // at a taken-branch exit (NIA and exec_flags = EXEF_BRANCH stored);
    // the caller's exit code that follows must return idx
    void link_exit(unsigned done, bool indirect = false) {
        if (g_jit_nolink) return;
        c.b(W_BLOCK); c.b(W_VOID);
        load_abs(A(&exec_flags)); i32c(EXEF_BRANCH); op(W_I32_NE); c.b(W_BR_IF); c.u(0);
        load_abs(A(&ppc_next_instruction_address)); lset(L_LT);
        link_core(done, idx, indirect);
        c.b(W_END);
    }
    // The module's second function, shared by all its exits:
    // (target pc, cell, done, ret) -> i32. Hit: account `done` instructions
    // as the dispatcher would and tail-call the linked region. Miss (other
    // target, stale epoch or an event is due): leave the cell for the
    // dispatcher to fill and return `ret`.
    void gen_link_helper() {
        enum { P_T = 0, P_CELL = 1, P_DONE = 2, P_RET = 3, P_TMP = 4, P_VT = 5 };
        c.b(W_BLOCK); c.b(W_VOID);
        lget(P_CELL); mem(W_I32_LOAD, 2, 0); lget(P_T); op(W_I32_NE); c.b(W_BR_IF); c.u(0);
        lget(P_CELL); mem(W_I32_LOAD, 2, 12); load_abs(A(&g_jit_link_epoch)); op(W_I32_NE); c.b(W_BR_IF); c.u(0);
        // guest time / poll countdown; leave if an event is due
        if (!g_jit_real) {
            i32c(0); mem(W_I64_LOAD, 3, A(&g_virt_time));
            i32c(0); mem(W_I64_LOAD, 3, A(&g_blk_instr_period));
            lget(P_DONE); op(W_I64_EXTEND_I32_U); op(W_I64_MUL);
            op(W_I64_ADD); ltee(P_VT);
            i32c(0); mem(W_I64_LOAD, 3, A(&g_blk_event_deadline)); op(W_I64_GEU);
            c.b(W_BR_IF); c.u(0);
            i32c(0); mem(W_I32_LOAD8U, 0, A(&exec_timer)); c.b(W_BR_IF); c.u(0);
        } else {
            i32c(0); mem(W_I32_LOAD8U, 0, A(&exec_timer)); c.b(W_BR_IF); c.u(0);
            i32c(0); mem(W_I64_LOAD, 3, A(&g_rt_near_deadline)); op(W_I64_EQZ); op(W_I32_EQZ);
            c.b(W_IF); c.b(W_VOID);
            load_abs(A(&g_blk_rt_countdown)); lget(P_DONE); op(W_I32_SUB); ltee(P_TMP);
            i32c(0); op(W_I32_LES); c.b(W_BR_IF); c.u(1);
            i32c(0); lget(P_TMP); mem(W_I32_STORE, 2, A(&g_blk_rt_countdown));
            c.b(W_END);
        }
        // commit
        if (!g_jit_real) { i32c(0); lget(P_VT); mem(W_I64_STORE, 3, A(&g_virt_time)); }
        i32c(0); i32c(0); mem(W_I32_STORE, 2, A(&exec_flags));
        i32c(0); lget(P_T); mem(W_I32_STORE, 2, A(&ppc_state.pc));
        i32c(0); i32c(0); mem(W_I32_STORE, 2, A(&g_jit_stale));
        i32c(0); i32c(1); mem(W_I32_STORE, 2, A(&g_jit_xpage));
        lget(P_CELL); mem(W_I32_LOAD, 2, 16); lget(P_CELL); mem(W_I32_LOAD, 2, 4);
        lget(P_CELL); mem(W_I32_LOAD, 2, 20); lget(P_CELL); mem(W_I32_LOAD, 2, 8);
        c.b(W_RET_CALL_IND); c.u(T_ENT); c.u(0);
        c.b(W_END);
        i32c(0); lget(P_CELL); mem(W_I32_STORE, 2, A(&g_jit_link_cell));
        lget(P_RET);
        c.b(W_END);
    }
    void ret_idx() { i32c(int32_t(idx)); op(W_RETURN); }
    void exec_flags_val() { load_abs(A(&exec_flags)); }

    void ea_dform(const BlkEntry& x) {
        if (x.a) { use(x.a); i32c(int32_t(int16_t(x.op))); op(W_I32_ADD); }
        else i32c(int32_t(int16_t(x.op)));
        lset(L_EA);
        // te = pCurDTLB1 + ((ea >> 12) & (TLB1_SIZE - 1)) * sizeof(TLBEntry)
        load_abs(A(&pCurDTLB1));
        lget(L_EA); i32c(PPC_PAGE_SIZE_BITS); op(W_I32_SHRU); i32c(PPC_TLB1_SIZE - 1); op(W_I32_AND);
        i32c(5); op(W_I32_SHL); op(W_I32_ADD); lset(L_TE);
    }
    // tag == page of the access's last byte, as one compare: an access that
    // crosses into the next page compares against that page's tag, which
    // cannot be stored in this page's (direct-mapped) entry, and the invalid
    // tag 0xFFFFFFFF never matches. Unaligned accesses inside a page hit
    // (wasm loads and stores have no alignment requirement).
    void tlb_hit_cond(unsigned size, bool write) {
        lget(L_TE); mem(W_I32_LOAD, 2, offsetof(TLBEntry, tag));
        lget(L_EA); if (size > 1) { i32c(int32_t(size - 1)); op(W_I32_ADD); }
        i32c(int32_t(PPC_PAGE_MASK)); op(W_I32_AND); op(W_I32_EQ);
        if (write) {
            constexpr int ok = TLBFlags::PAGE_WRITABLE | TLBFlags::PTE_SET_C;
            lget(L_TE); mem(W_I32_LOAD16U, 1, offsetof(TLBEntry, flags)); i32c(ok); op(W_I32_AND);
            i32c(ok); op(W_I32_EQ); op(W_I32_AND);
        }
    }
    void host_addr(bool write) {
        lget(L_TE); mem(W_I32_LOAD, 2, write ? offsetof(TLBEntry, host_va_offs_w) : offsetof(TLBEntry, host_va_offs_r));
        lget(L_EA); op(W_I32_ADD);
    }
    // byte-swap the i32 on the stack
    void bswap32() {
        ltee(L_T2); i32c(int32_t(0xFF00FF00)); op(W_I32_AND); i32c(8); op(W_I32_ROTL);
        lget(L_T2); i32c(0x00FF00FF); op(W_I32_AND); i32c(8); op(W_I32_ROTR); op(W_I32_OR);
    }
    void bswap16() {  // input zero-extended 16-bit
        ltee(L_T2); i32c(8); op(W_I32_SHL); lget(L_T2); i32c(8); op(W_I32_SHRU); op(W_I32_OR);
        i32c(0xFFFF); op(W_I32_AND);
    }

    void gen_load(const BlkEntry& x, unsigned size, uint32_t slowfn) {
        ea_dform(x);
        tlb_hit_cond(size, false);
        c.b(W_IF); c.b(W_T_I32);
        host_addr(false);
        if (size == 4) { mem(W_I32_LOAD, 0, 0); bswap32(); }
        else if (size == 2) { mem(W_I32_LOAD16U, 0, 0); bswap16(); }
        else mem(W_I32_LOAD8U, 0, 0);
        c.b(W_ELSE);
        writeback(); store_pc();
        i32c(int32_t(x.op)); lget(L_EA); i32c(int32_t(slowfn)); c.b(W_CALL_IND); c.u(T_RD); c.u(0);
        if (size < 4) { i32c(size == 2 ? 0xFFFF : 0xFF); op(W_I32_AND); }
        lset(L_T);
        exec_flags_val(); c.b(W_IF); c.b(W_VOID);
        i32c(0); lget(L_T); mem(W_I32_STORE, 2, slot_addr(x.d)); ret_idx();
        c.b(W_END);
        lget(L_T);
        c.b(W_END);
        def(x.d);
    }
    void gen_store(const BlkEntry& x, unsigned size, uint32_t slowfn) {
        use(x.d);
        if (size < 4) { i32c(size == 2 ? 0xFFFF : 0xFF); op(W_I32_AND); }
        lset(L_T);
        ea_dform(x);
        tlb_hit_cond(size, true);
        c.b(W_IF); c.b(W_VOID);
        host_addr(true);
        lget(L_T);
        if (size == 4) { bswap32(); mem(W_I32_STORE, 0, 0); }
        else if (size == 2) { bswap16(); mem(W_I32_STORE16, 0, 0); }
        else mem(W_I32_STORE8, 0, 0);
        c.b(W_ELSE);
        writeback(); store_pc();
        i32c(int32_t(x.op)); lget(L_EA); lget(L_T); i32c(int32_t(slowfn)); c.b(W_CALL_IND); c.u(T_WR); c.u(0);
        exec_flags_val(); c.b(W_IF); c.b(W_VOID); ret_idx(); c.b(W_END);
        c.b(W_END);
    }
    // CR field update for compares; lt/gt conditions pushed by emitters
    template <class F> void gen_cmp(const BlkEntry& x, F push_lt_gt_inputs, uint8_t lt_op, uint8_t gt_op) {
        prep(C_CR);
        i32c(int32_t(0x80000000)); i32c(0x40000000); i32c(0x20000000);
        push_lt_gt_inputs(); op(gt_op);
        c.b(W_SELECT);
        push_lt_gt_inputs(); op(lt_op);
        c.b(W_SELECT);
        load_abs(A(&ppc_state.spr[SPR::XER])); i32c(int32_t(XER::SO)); op(W_I32_AND); i32c(3); op(W_I32_SHRU);
        op(W_I32_ADD);
        if (x.d) { i32c(x.d); op(W_I32_SHRU); }
        use(C_CR); i32c(int32_t(~(0xF0000000UL >> x.d))); op(W_I32_AND); op(W_I32_OR);
        def(C_CR);
    }
    void gen_bc(const BlkEntry& x) {
        const uint32_t bo = x.d, bi = x.a;
        const bool use_ctr = !(bo & 0x04), use_cnd = !(bo & 0x10);
        if (use_ctr) { use(C_CTR); i32c(1); op(W_I32_SUB); def(C_CTR); }
        if (use_cnd) prep(C_CR);
        // push taken condition
        bool have = false;
        if (use_ctr) {
            use(C_CTR);
            if (bo & 0x02) op(W_I32_EQZ); else { i32c(0); op(W_I32_NE); }
            have = true;
        }
        if (use_cnd) {
            use(C_CR); i32c(int32_t(0x80000000UL >> bi)); op(W_I32_AND);
            if (bo & 0x08) { i32c(0); op(W_I32_NE); } else op(W_I32_EQZ);
            if (have) op(W_I32_AND);
            have = true;
        }
        if (have) { c.b(W_IF); c.b(W_VOID); }
        const int32_t bd = int32_t(int16_t(x.op & ~3U));
        const int32_t toff = boff + int32_t(idx << 2) + bd;
        writeback();
        goto_block(toff, idx + 1, bd != 0, have ? 1 : 0);
        store_pc();
        i32c(0); lget(L_PC0); i32c(toff); op(W_I32_ADD);
        mem(W_I32_STORE, 2, A(&ppc_next_instruction_address));
        if (bd) {  // branch_folding(): virtual time only
            i32c(0); mem(W_I32_LOAD8U, 0, A(&disable_branch_folding));
            i32c(0); mem(W_I32_LOAD8U, 0, A(&g_realtime)); op(W_I32_OR); op(W_I32_EQZ);
            c.b(W_IF); c.b(W_VOID);
            i32c(0); i32c(0); mem(W_I64_LOAD, 3, A(&g_virt_time));
            i32c(0); mem(W_I64_LOAD, 3, A(&g_instruction_period)); op(W_I64_SUB);
            mem(W_I64_STORE, 3, A(&g_virt_time));
            c.b(W_END);
        }
        i32c(0); i32c(EXEF_BRANCH); mem(W_I32_STORE, 2, A(&exec_flags));
        link_exit(idx + 1);
        ret_idx();
        if (have) c.b(W_END);
    }
    void gen_call(const BlkEntry& x) {
        ncalls++; prof(1);
        if (jit_prof_on()) {
            const uint32_t at = A(&g_jit_cbop[((x.op >> 26) << 10) | ((x.op >> 1) & 0x3FF)]);
            i32c(0); load_abs(at); i32c(1); op(W_I32_ADD); mem(W_I32_STORE, 2, at);
        }
        flush_clean(); store_pc(); pc_at = int(idx);
        i32c(int32_t(x.op)); i32c(int32_t(uintptr_t(x.fn))); c.b(W_CALL_IND); c.u(T_OP); c.u(0);
        invalidate();
        exec_flags_val(); c.b(W_IF); c.b(W_VOID); ret_idx(); c.b(W_END);
    }

    // ======== wider inline coverage (agent B) ========
    // All emitters decode the unmodified opcode in x.op. LR and XER are not
    // cached in locals: they are read and written in ppc_state directly.
    unsigned ncalls = 0;      // callbacks emitted for this block (statistics)
    void prof(unsigned which) {
        if (!jit_prof_on()) return;
        i32c(0); i32c(0); mem(W_I64_LOAD, 3, A(&g_jit_prof[which]));
        c.b(W_I64_CONST); c.s64(1); op(W_I64_ADD); mem(W_I64_STORE, 3, A(&g_jit_prof[which]));
    }
    void xer_val() { load_abs(A(&ppc_state.spr[SPR::XER])); }
    // push pc of the current instruction + off
    void push_pc(int32_t off) {
        lget(L_PC0);
        if (const int32_t v = boff + int32_t(idx << 2) + off) { i32c(v); op(W_I32_ADD); }
    }
    void set_lr_next() { i32c(0); push_pc(4); mem(W_I32_STORE, 2, A(&ppc_state.spr[SPR::LR])); }
    void set_branch_flag() { i32c(0); i32c(EXEF_BRANCH); mem(W_I32_STORE, 2, A(&exec_flags)); }
    // CR0 from the result in local l (ppc_changecrf0)
    void gen_rc0(unsigned l) {
        prep(C_CR);
        i32c(0x20000000);
        i32c(int32_t(0x80000000)); i32c(0x40000000); lget(l); i32c(0); op(W_I32_LTS); c.b(W_SELECT);
        lget(l); op(W_I32_EQZ); c.b(W_SELECT);
        xer_val(); i32c(int32_t(XER::SO)); op(W_I32_AND); i32c(3); op(W_I32_SHRU); op(W_I32_OR);
        use(C_CR); i32c(0x0FFFFFFF); op(W_I32_AND); op(W_I32_OR);
        def(C_CR);
    }
    // XER[CA] = local l (0 or 1) (ppc_carry)
    void gen_set_ca(unsigned l) {
        i32c(0); xer_val(); i32c(int32_t(~uint32_t(XER::CA))); op(W_I32_AND);
        lget(l); i32c(29); op(W_I32_SHL); op(W_I32_OR);
        mem(W_I32_STORE, 2, A(&ppc_state.spr[SPR::XER]));
    }
    // L_T = x + y + cin, L_TE = carry out; cin: 0, 1, or 2 = XER[CA]
    template <class FX, class FY> void gen_add3(FX px, FY py, int cin) {
        px(); lset(L_EA);
        lget(L_EA); py(); op(W_I32_ADD); lset(L_T);
        lget(L_T); lget(L_EA); op(W_I32_LTU); lset(L_TE);
        if (cin) {
            lget(L_T);
            if (cin == 1) i32c(1);
            else { xer_val(); i32c(29); op(W_I32_SHRU); i32c(1); op(W_I32_AND); }
            op(W_I32_ADD); lset(L_T2);
            lget(L_T2); lget(L_T); op(W_I32_LTU); lget(L_TE); op(W_I32_OR); lset(L_TE);
            lget(L_T2); lset(L_T);
        }
    }
    // Register ALU instructions (K_JALU). Result is computed into L_T,
    // then stored; CA (from L_TE) and CR0 follow.
    bool gen_alu(const BlkEntry& x) {
        const uint32_t o = x.op, prim = o >> 26, xo = (o >> 1) & 0x3FF;
        const unsigned rs = (o >> 21) & 31, ra = (o >> 16) & 31, rb = (o >> 11) & 31;
        const int32_t simm = int32_t(int16_t(o));
        const int32_t uimm = int32_t(o & 0xFFFF);
        const int32_t mask = int32_t(blk_rot_mask((o >> 6) & 31, (o >> 1) & 31));
        bool rc = false, ca = false;
        unsigned dst = ra;   // logical/shift/rotate forms write rA; arithmetic forms rD (= rs field)
        auto A_ = [&] { use(ra); };
        auto B_ = [&] { use(rb); };
        auto NA = [&] { use(ra); i32c(-1); op(W_I32_XOR); };
        auto I_ = [&] { i32c(simm); };
        auto Z_ = [&] { i32c(0); };
        auto M_ = [&] { i32c(-1); };
        switch (prim) {
        case 7:  use(ra); i32c(simm); op(W_I32_MUL); lset(L_T); dst = rs; break;          // mulli
        case 8:  gen_add3(NA, I_, 1); ca = true; dst = rs; break;                          // subfic
        case 12: gen_add3(A_, I_, 0); ca = true; dst = rs; break;                          // addic
        case 13: gen_add3(A_, I_, 0); ca = true; rc = true; dst = rs; break;               // addic.
        case 20:                                                                           // rlwimi
            use(ra); i32c(~mask); op(W_I32_AND);
            use(rs); if (rb) { i32c(rb); op(W_I32_ROTL); } i32c(mask); op(W_I32_AND);
            op(W_I32_OR); lset(L_T); rc = o & 1; break;
        case 21:                                                                           // rlwinm
            use(rs); if (rb) { i32c(rb); op(W_I32_ROTL); } i32c(mask); op(W_I32_AND);
            lset(L_T); rc = o & 1; break;
        case 23:                                                                           // rlwnm
            use(rs); use(rb); op(W_I32_ROTL); i32c(mask); op(W_I32_AND);
            lset(L_T); rc = o & 1; break;
        case 26: use(rs); i32c(uimm); op(W_I32_XOR); lset(L_T); break;                     // xori
        case 27: use(rs); i32c(int32_t(o << 16)); op(W_I32_XOR); lset(L_T); break;         // xoris
        case 28: use(rs); i32c(uimm); op(W_I32_AND); lset(L_T); rc = true; break;          // andi.
        case 29: use(rs); i32c(int32_t(o << 16)); op(W_I32_AND); lset(L_T); rc = true; break; // andis.
        case 31:
            rc = o & 1;
            switch (xo) {
            case 8:   gen_add3(NA, B_, 1); ca = true; dst = rs; break;                     // subfc
            case 40:  use(rb); use(ra); op(W_I32_SUB); lset(L_T); dst = rs; break;         // subf
            case 104: i32c(0); use(ra); op(W_I32_SUB); lset(L_T); dst = rs; break;         // neg
            case 136: gen_add3(NA, B_, 2); ca = true; dst = rs; break;                     // subfe
            case 200: gen_add3(NA, Z_, 2); ca = true; dst = rs; break;                     // subfze
            case 232: gen_add3(NA, M_, 2); ca = true; dst = rs; break;                     // subfme
            case 10:  gen_add3(A_, B_, 0); ca = true; dst = rs; break;                     // addc
            case 138: gen_add3(A_, B_, 2); ca = true; dst = rs; break;                     // adde
            case 202: gen_add3(A_, Z_, 2); ca = true; dst = rs; break;                     // addze
            case 234: gen_add3(A_, M_, 2); ca = true; dst = rs; break;                     // addme
            case 266: use(ra); use(rb); op(W_I32_ADD); lset(L_T); dst = rs; break;         // add.
            case 11:                                                                       // mulhwu
                use(ra); op(W_I64_EXT_I32U); use(rb); op(W_I64_EXT_I32U); op(W_I64_MUL);
                c.b(W_I64_CONST); c.s64(32); op(W_I64_SHRU); op(W_I32_WRAP_I64); lset(L_T); dst = rs; break;
            case 75:                                                                       // mulhw
                use(ra); op(W_I64_EXT_I32S); use(rb); op(W_I64_EXT_I32S); op(W_I64_MUL);
                c.b(W_I64_CONST); c.s64(32); op(W_I64_SHRU); op(W_I32_WRAP_I64); lset(L_T); dst = rs; break;
            case 235: use(ra); use(rb); op(W_I32_MUL); lset(L_T); dst = rs; break;         // mullw
            case 459:                                                                      // divwu (x/0 = 0)
                use(ra); use(rb); i32c(1); use(rb); c.b(W_SELECT); op(W_I32_DIVU);
                i32c(0); use(rb); c.b(W_SELECT); lset(L_T); dst = rs; break;
            case 491:                                                                      // divw (x/0, INT_MIN/-1 = 0)
                use(rb); op(W_I32_EQZ);
                use(ra); i32c(int32_t(0x80000000)); op(W_I32_EQ); use(rb); i32c(-1); op(W_I32_EQ); op(W_I32_AND);
                op(W_I32_OR); lset(L_TE);
                use(ra); i32c(1); use(rb); lget(L_TE); c.b(W_SELECT); op(W_I32_DIVS);
                i32c(0); lget(L_TE); op(W_I32_EQZ); c.b(W_SELECT); lset(L_T); dst = rs; break;
            case 24:                                                                       // slw
                i32c(0); use(rs); use(rb); op(W_I32_SHL); use(rb); i32c(0x20); op(W_I32_AND); c.b(W_SELECT);
                lset(L_T); break;
            case 536:                                                                      // srw
                i32c(0); use(rs); use(rb); op(W_I32_SHRU); use(rb); i32c(0x20); op(W_I32_AND); c.b(W_SELECT);
                lset(L_T); break;
            case 28:  use(rs); use(rb); op(W_I32_AND); lset(L_T); break;                                      // and
            case 60:  use(rs); use(rb); i32c(-1); op(W_I32_XOR); op(W_I32_AND); lset(L_T); break;             // andc
            case 124: use(rs); use(rb); op(W_I32_OR); i32c(-1); op(W_I32_XOR); lset(L_T); break;              // nor
            case 284: use(rs); use(rb); op(W_I32_XOR); i32c(-1); op(W_I32_XOR); lset(L_T); break;             // eqv
            case 316: use(rs); use(rb); op(W_I32_XOR); lset(L_T); break;                                      // xor
            case 412: use(rs); use(rb); i32c(-1); op(W_I32_XOR); op(W_I32_OR); lset(L_T); break;              // orc
            case 444: use(rs); use(rb); op(W_I32_OR); lset(L_T); break;                                       // or.
            case 476: use(rs); use(rb); op(W_I32_AND); i32c(-1); op(W_I32_XOR); lset(L_T); break;             // nand
            case 792:                                                                      // sraw
                use(rs); i32c(31); op(W_I32_SHRS); use(rs); use(rb); op(W_I32_SHRS);
                use(rb); i32c(0x20); op(W_I32_AND); c.b(W_SELECT); lset(L_T);
                i32c(1);
                use(rs); i32c(1); use(rb); op(W_I32_SHL); i32c(1); op(W_I32_SUB); op(W_I32_AND); i32c(0); op(W_I32_NE);
                use(rb); i32c(0x20); op(W_I32_AND); c.b(W_SELECT);
                use(rs); i32c(0); op(W_I32_LTS); op(W_I32_AND); lset(L_TE);
                ca = true; break;
            case 824:                                                                      // srawi
                use(rs); i32c(rb); op(W_I32_SHRS); lset(L_T);
                use(rs); i32c(int32_t((1u << rb) - 1)); op(W_I32_AND); i32c(0); op(W_I32_NE);
                use(rs); i32c(0); op(W_I32_LTS); op(W_I32_AND); lset(L_TE);
                ca = true; break;
            case 922: use(rs); op(W_I32_EXT16S); lset(L_T); break;                         // extsh
            case 954: use(rs); op(W_I32_EXT8S); lset(L_T); break;                          // extsb
            case 26:  use(rs); op(W_I32_CLZ); lset(L_T); break;                            // cntlzw
            default: return false;
            }
            break;
        default: return false;
        }
        lget(L_T); def(dst);
        if (ca) gen_set_ca(L_TE);
        if (rc) gen_rc0(L_T);
        return true;
    }
    // mfspr/mtspr (LR, CTR, XER), mfcr, mtcrf (K_JSPR)
    bool gen_spr(const BlkEntry& x) {
        const uint32_t o = x.op, xo = (o >> 1) & 0x3FF;
        const unsigned rs = (o >> 21) & 31;
        const uint32_t spr = ((o >> 6) & 0x3E0) | ((o >> 16) & 31);
        switch (xo) {
        case 19: use(C_CR); def(rs); return true;                                          // mfcr
        case 144: {                                                                        // mtcrf
            const uint32_t crm = (o >> 12) & 0xFF;
            uint32_t m = 0;
            for (unsigned j = 0; j < 8; j++) if (crm & (0x80u >> j)) m |= 0xF0000000u >> (4 * j);
            if (m == 0xFFFFFFFFu) { use(rs); def(C_CR); return true; }
            use(C_CR); i32c(int32_t(~m)); op(W_I32_AND); use(rs); i32c(int32_t(m)); op(W_I32_AND); op(W_I32_OR);
            def(C_CR); return true;
        }
        case 512: {                                                                        // mcrxr
            const unsigned crf = (o >> 21) & 0x1C;
            use(C_CR); i32c(int32_t(~(0xF0000000u >> crf))); op(W_I32_AND);
            xer_val(); i32c(int32_t(0xF0000000)); op(W_I32_AND); if (crf) { i32c(crf); op(W_I32_SHRU); }
            op(W_I32_OR); def(C_CR);
            i32c(0); xer_val(); i32c(0x0FFFFFFF); op(W_I32_AND); mem(W_I32_STORE, 2, A(&ppc_state.spr[SPR::XER]));
            return true;
        }
        case 83:                                                                           // mfmsr (supervisor)
            priv_check(x);
            load_abs(A(&ppc_state.msr)); def(rs); return true;
        case 339:                                                                          // mfspr
            if (spr == SPR::LR) { load_abs(A(&ppc_state.spr[SPR::LR])); def(rs); return true; }
            if (spr == SPR::CTR) { use(C_CTR); def(rs); return true; }
            if (spr == SPR::XER) { xer_val(); def(rs); return true; }
            if (spr_plain(spr)) {
                if (spr & 0x10) priv_check(x);
                load_abs(A(&ppc_state.spr[spr])); def(rs); return true;
            }
            return false;
        case 467:                                                                          // mtspr
            if (spr == SPR::LR) { i32c(0); use(rs); mem(W_I32_STORE, 2, A(&ppc_state.spr[SPR::LR])); return true; }
            if (spr == SPR::CTR) { use(rs); def(C_CTR); return true; }
            if (spr == SPR::XER) {
                i32c(0); use(rs); i32c(int32_t(0xe000ff7f)); op(W_I32_AND);
                mem(W_I32_STORE, 2, A(&ppc_state.spr[SPR::XER])); return true;
            }
            if (spr_plain(spr)) {
                prep(rs);
                if (spr & 0x10) priv_check(x);
                i32c(0); use(rs); mem(W_I32_STORE, 2, A(&ppc_state.spr[spr])); return true;
            }
            return false;
        }
        return false;
    }
    static bool spr_plain(uint32_t spr) {   // keep in sync with blk_classify_ext
        return spr == SPR::VRSAVE || (spr >= SPR::SPRG0 && spr <= SPR::SPRG3) || spr == SPR::SRR0 ||
               spr == SPR::SRR1 || spr == SPR::DSISR || spr == SPR::DAR;
    }
    // supervisor-only instruction: in user mode the handler raises the program exception (and never returns here)
    void priv_check(const BlkEntry& x) {
        load_abs(A(&ppc_state.msr)); i32c(int32_t(MSR::PR)); op(W_I32_AND);
        c.b(W_IF); c.b(W_VOID); slow_handler(x); ret_idx(); c.b(W_END);
    }
    // K_JLIGHT: call a handler that reads and writes no cached state except
    // CR (FP compares, record forms) or one GPR it only writes (mftb), cannot
    // raise an exception and cannot change control flow. No register flush,
    // no pc store, no exec_flags test.
    void gen_light(const BlkEntry& x) {
        const uint32_t o = x.op, prim = o >> 26;
        const bool fp = prim == 59 || prim == 63;
        const bool cr = fp && ((o & 1) || (prim == 63 && ((o >> 1) & 31) == 0));   // Rc, fcmpu/fcmpo/mcrfs
        if (cr && st[C_CR] == 2) { i32c(0); lget(L_CACHE + C_CR); mem(W_I32_STORE, 2, slot_addr(C_CR)); st[C_CR] = 1; }
        i32c(int32_t(o)); i32c(int32_t(uintptr_t(x.fn))); c.b(W_CALL_IND); c.u(T_OP); c.u(0);
        if (cr) st[C_CR] = 0;
        if (!fp) st[(o >> 21) & 31] = 0;   // mftb: rD is reloaded on its next use
    }
    // lwarx / stwcx. (K_JATOM); mirror ppc_lwarx / ppc_stwcx
    void gen_atom(const BlkEntry& x) {
        const unsigned rs = (x.op >> 21) & 31;
        static_assert(sizeof(ppc_state.reserve) == 1, "reserve is a byte");
        if (((x.op >> 1) & 0x3FF) == 20) {   // lwarx: reserve = true, then the load
            i32c(0); i32c(1); mem(W_I32_STORE8, 0, A(&ppc_state.reserve));
            JMem m; m.size = 4; m.indexed = true;
            gen_xload(x, m);
            return;
        }
        // stwcx.: CR0 = SO; if (reserve) { store; reserve = false; CR0 |= EQ }
        prep(rs); prep(C_CR);
        ea_tlb(x, true);
        i32c(0); mem(W_I32_LOAD8U, 0, A(&ppc_state.reserve)); op(W_I32_EQZ);
        c.b(W_IF); c.b(W_VOID);    // no reservation: nothing is stored
        use(C_CR); i32c(0x0FFFFFFF); op(W_I32_AND);
        xer_val(); i32c(int32_t(XER::SO)); op(W_I32_AND); i32c(3); op(W_I32_SHRU); op(W_I32_OR); lset(L_CACHE + C_CR);
        c.b(W_ELSE);
        tlb_hit_cond(4, true);
        c.b(W_IF); c.b(W_VOID);
        host_addr(true); use(rs); bswap32(); mem(W_I32_STORE, 0, 0);
        i32c(0); i32c(0); mem(W_I32_STORE8, 0, A(&ppc_state.reserve));
        use(C_CR); i32c(0x0FFFFFFF); op(W_I32_AND);
        xer_val(); i32c(int32_t(XER::SO)); op(W_I32_AND); i32c(3); op(W_I32_SHRU); op(W_I32_OR);
        i32c(0x20000000); op(W_I32_OR); lset(L_CACHE + C_CR);
        c.b(W_ELSE);
        slow_handler(x);
        load_abs(slot_addr(C_CR)); lset(L_CACHE + C_CR);
        c.b(W_END);
        c.b(W_END);
        st[C_CR] = 2;
    }
    // mcrf and the CR logical instructions (K_JCR)
    bool gen_cr(const BlkEntry& x) {
        const uint32_t o = x.op, xo = (o >> 1) & 0x3FF;
        const unsigned bd = (o >> 21) & 31, ba = (o >> 16) & 31, bb = (o >> 11) & 31;
        if (xo == 0) {                                                                     // mcrf
            const unsigned d = bd & 0x1C, s = ba & 0x1C;
            use(C_CR); i32c(int32_t(~(0xF0000000u >> d))); op(W_I32_AND);
            use(C_CR); i32c(28 - s); op(W_I32_SHRU); i32c(0xF); op(W_I32_AND); i32c(28 - d); op(W_I32_SHL);
            op(W_I32_OR); def(C_CR);
            return true;
        }
        const bool inv_b = xo == 129 || xo == 417;                      // crandc, crorc
        const bool inv_r = xo == 33 || xo == 225 || xo == 289;         // crnor, crnand, creqv
        uint8_t f;
        switch (xo) {
        case 257: case 129: case 225: f = W_I32_AND; break;
        case 449: case 417: case 33:  f = W_I32_OR; break;
        case 193: case 289:           f = W_I32_XOR; break;
        default: return false;
        }
        use(C_CR); i32c(int32_t(~(0x80000000u >> bd))); op(W_I32_AND);
        use(C_CR); i32c(31 - ba); op(W_I32_SHRU);
        use(C_CR); i32c(31 - bb); op(W_I32_SHRU);
        if (inv_b) { i32c(-1); op(W_I32_XOR); }
        op(f);
        if (inv_r) { i32c(-1); op(W_I32_XOR); }
        i32c(1); op(W_I32_AND); i32c(31 - bd); op(W_I32_SHL);
        op(W_I32_OR); def(C_CR);
        return true;
    }
    // Inline hle_call(target in L_T) for bl / bcctr; on_hle emits the code
    // run when the call was executed natively. Registers must be written back.
    template <class F> void gen_hle(F on_hle) {
        static_assert(sizeof(HleCacheEntry) == 8 && offsetof(HleCacheEntry, kind) == 4 &&
                      offsetof(HleCacheEntry, recheck) == 5, "jit assumes HleCacheEntry layout");
        i32c(int32_t(A(hle_cache))); lget(L_T); i32c(2); op(W_I32_SHRU); i32c(HLE_CACHE_SIZE - 1); op(W_I32_AND);
        i32c(3); op(W_I32_SHL); op(W_I32_ADD); lset(L_TE);
        c.b(W_BLOCK); c.b(W_VOID);
        lget(L_TE); mem(W_I32_LOAD, 2, 0); lget(L_T); op(W_I32_EQ);
        lget(L_TE); mem(W_I32_LOAD8U, 0, 4); i32c(1); op(W_I32_EQ); op(W_I32_AND);
        c.b(W_IF); c.b(W_VOID);
        lget(L_TE); lget(L_TE); mem(W_I32_LOAD8U, 0, 5); i32c(1); op(W_I32_SUB); ltee(L_T2); mem(W_I32_STORE8, 0, 5);
        lget(L_T2); i32c(0xFF); op(W_I32_AND); c.b(W_BR_IF); c.u(1);
        c.b(W_END);
        lget(L_T); i32c(int32_t(uintptr_t(&jit_hle_slow))); c.b(W_CALL_IND); c.u(T_JIT); c.u(0);
        c.b(W_IF); c.b(W_VOID); on_hle(); c.b(W_END);
        c.b(W_END);
    }
    // b / bl (AA=0); mirrors ppc_b
    void gen_b(const BlkEntry& x) {
        const int32_t li = int32_t((x.op & ~3u) << 6) >> 6;
        writeback();
        if (!(x.op & 1)) {   // plain b: chain inside the region
            goto_block(boff + int32_t(idx << 2) + li, idx + 1, false, 0);
            dead = true;
        }
        store_pc();
        push_pc(li); lset(L_T);
        if ((x.op & 1) && g_jit_callret && find_block(boff + int32_t(idx << 2) + li) >= 0) {
            // bl to a member block: stay in the region unless the callee is
            // run natively (HLE), which continues after the call
            set_lr_next();
            has_call = true;
            gen_hle([&] {
                i32c(0); push_pc(4); mem(W_I32_STORE, 2, A(&ppc_next_instruction_address));
                set_branch_flag(); ret_idx();
            });
            goto_block(boff + int32_t(idx << 2) + li, idx + 1, false, 0);
            i32c(0); lget(L_T); mem(W_I32_STORE, 2, A(&ppc_next_instruction_address));
            set_branch_flag();
            link_exit(idx + 1);
            ret_idx();
            return;
        }
        i32c(0); lget(L_T); mem(W_I32_STORE, 2, A(&ppc_next_instruction_address));
        if (x.op & 1) {
            set_lr_next();
            gen_hle([&] { i32c(0); push_pc(4); mem(W_I32_STORE, 2, A(&ppc_next_instruction_address)); });
        }
        set_branch_flag();
        link_exit(idx + 1);
        ret_idx();
    }
    // pushes the taken condition of a bc-family instruction (after the CTR
    // decrement); returns false when the branch is unconditional
    bool gen_bcond(uint32_t bo, uint32_t bi, bool ctr_forms) {
        const bool use_ctr = ctr_forms && !(bo & 0x04), use_cnd = !(bo & 0x10);
        if (use_ctr) { use(C_CTR); i32c(1); op(W_I32_SUB); def(C_CTR); }
        if (use_cnd) prep(C_CR);
        bool have = false;
        if (use_ctr) {
            use(C_CTR);
            if (bo & 0x02) op(W_I32_EQZ); else { i32c(0); op(W_I32_NE); }
            have = true;
        }
        if (use_cnd) {
            use(C_CR); i32c(int32_t(0x80000000UL >> bi)); op(W_I32_AND);
            if (bo & 0x08) { i32c(0); op(W_I32_NE); } else op(W_I32_EQZ);
            if (have) op(W_I32_AND);
            have = true;
        }
        return have;
    }
    // bcl (LK=1, AA=0); mirrors ppc_bc
    void gen_bcl(const BlkEntry& x) {
        const bool have = gen_bcond((x.op >> 21) & 31, (x.op >> 16) & 31, true);
        if (have) { c.b(W_IF); c.b(W_VOID); }
        writeback();
        const int32_t bd = int32_t(int16_t(x.op & ~3U));
        // chain (e.g. the bcl 20,31,$+4 PIC idiom): LR first, as ppc_bc does
        set_lr_next();
        goto_block(boff + int32_t(idx << 2) + bd, idx + 1, bd != 0, have ? 1 : 0);
        store_pc();
        i32c(0); push_pc(bd); mem(W_I32_STORE, 2, A(&ppc_next_instruction_address));
        if (bd) {  // branch_folding(): virtual time only
            i32c(0); mem(W_I32_LOAD8U, 0, A(&disable_branch_folding));
            i32c(0); mem(W_I32_LOAD8U, 0, A(&g_realtime)); op(W_I32_OR); op(W_I32_EQZ);
            c.b(W_IF); c.b(W_VOID);
            i32c(0); i32c(0); mem(W_I64_LOAD, 3, A(&g_virt_time));
            i32c(0); mem(W_I64_LOAD, 3, A(&g_instruction_period)); op(W_I64_SUB);
            mem(W_I64_STORE, 3, A(&g_virt_time));
            c.b(W_END);
        }
        set_branch_flag();
        set_lr_next();
        link_exit(idx + 1);
        ret_idx();
        if (have) { c.b(W_END); set_lr_next(); }
    }
    // bclr / bclrl; mirrors ppc_bclr
    void gen_bclr(const BlkEntry& x) {
        const bool lk = x.op & 1;
        const bool have = gen_bcond((x.op >> 21) & 31, (x.op >> 16) & 31, true);
        if (have) { c.b(W_IF); c.b(W_VOID); }
        writeback(); store_pc();
        if (!lk && g_jit_callret && rb) {
            // return to a call site inside the region (the block after a
            // member bl): compare LR with up to 4 of them
            unsigned tried = 0;
            for (unsigned j = 1; j < nblk && tried < 4; j++) {
                if (!rb[j].ret) continue;
                if (!tried++) { load_abs(A(&ppc_state.spr[SPR::LR])); i32c(~3); op(W_I32_AND); lset(L_T); }
                c.b(W_BLOCK); c.b(W_VOID);
                lget(L_T); lget(L_PC0); if (rb[j].off) { i32c(rb[j].off); op(W_I32_ADD); } op(W_I32_NE);
                c.b(W_BR_IF); c.u(0);
                goto_block(rb[j].off, idx + 1, false, (have ? 1 : 0) + 1);
                c.b(W_END);
            }
        }
        i32c(0); load_abs(A(&ppc_state.spr[SPR::LR])); i32c(~3); op(W_I32_AND);
        mem(W_I32_STORE, 2, A(&ppc_next_instruction_address));
        set_branch_flag();
        if (lk) set_lr_next();
        link_exit(idx + 1, true);
        ret_idx();
        if (have) { c.b(W_END); if (lk) set_lr_next(); }
    }
    // bcctr / bcctrl, forms that do not test CTR; mirrors ppc_bcctr<_, NOT601>
    void gen_bcctr(const BlkEntry& x) {
        const bool lk = x.op & 1;
        prep(C_CTR);
        if (lk) set_lr_next();
        const bool have = gen_bcond((x.op >> 21) & 31, (x.op >> 16) & 31, false);
        if (have) { c.b(W_IF); c.b(W_VOID); }
        writeback(); store_pc();
        use(C_CTR); i32c(~3); op(W_I32_AND); lset(L_T);
        i32c(0); lget(L_T); mem(W_I32_STORE, 2, A(&ppc_next_instruction_address));
        set_branch_flag();
        gen_hle([&] { i32c(0); load_abs(A(&ppc_state.spr[SPR::LR])); mem(W_I32_STORE, 2, A(&ppc_next_instruction_address)); });
        link_exit(idx + 1, true);
        ret_idx();
        if (have) c.b(W_END);
    }
    // EA (D-form or indexed) into L_EA and its DTLB1 entry into L_TE
    void ea_tlb(const BlkEntry& x, bool indexed, uint32_t amask = ~0u) {
        const unsigned ra = (x.op >> 16) & 31, rb = (x.op >> 11) & 31;
        if (indexed) { if (ra) { use(ra); use(rb); op(W_I32_ADD); } else use(rb); }
        else if (ra) { use(ra); i32c(int32_t(int16_t(x.op))); op(W_I32_ADD); }
        else i32c(int32_t(int16_t(x.op)));
        if (amask != ~0u) { i32c(int32_t(amask)); op(W_I32_AND); }
        lset(L_EA);
        load_abs(A(&pCurDTLB1));
        lget(L_EA); i32c(PPC_PAGE_SIZE_BITS); op(W_I32_SHRU); i32c(PPC_TLB1_SIZE - 1); op(W_I32_AND);
        i32c(5); op(W_I32_SHL); op(W_I32_ADD); lset(L_TE);
    }
    // Slow path of an inline memory op (inside a conditional): run the whole
    // interpreter handler. The caller reloads whatever registers it changed.
    void slow_handler(const BlkEntry& x) {
        has_call = true;   // the handler may have changed page generations
        writeback(); store_pc();
        i32c(int32_t(x.op)); i32c(int32_t(uintptr_t(x.fn))); c.b(W_CALL_IND); c.u(T_OP); c.u(0);
        exec_flags_val(); c.b(W_IF); c.b(W_VOID); ret_idx(); c.b(W_END);
    }
    // integer loads: indexed, update, algebraic and byte-reversed forms
    void gen_xload(const BlkEntry& x, const JMem& m) {
        const unsigned rd = (x.op >> 21) & 31, ra = (x.op >> 16) & 31;
        ea_tlb(x, m.indexed);
        tlb_hit_cond(m.size, false);
        c.b(W_IF); c.b(W_T_I32);
        host_addr(false);
        if (m.size == 4) { mem(W_I32_LOAD, 0, 0); if (!m.brx) bswap32(); }
        else if (m.size == 2) { mem(W_I32_LOAD16U, 0, 0); if (!m.brx) bswap16(); if (m.sext) op(W_I32_EXT16S); }
        else mem(W_I32_LOAD8U, 0, 0);
        c.b(W_ELSE);
        slow_handler(x);
        load_abs(slot_addr(rd));
        c.b(W_END);
        def(rd);
        if (m.update) { lget(L_EA); def(ra); }
    }
    void gen_xstore(const BlkEntry& x, const JMem& m) {
        const unsigned rs = (x.op >> 21) & 31, ra = (x.op >> 16) & 31;
        prep(rs);
        ea_tlb(x, m.indexed);
        tlb_hit_cond(m.size, true);
        c.b(W_IF); c.b(W_VOID);
        host_addr(true);
        use(rs);
        if (m.size == 4) { if (!m.brx) bswap32(); mem(W_I32_STORE, 0, 0); }
        else if (m.size == 2) {   // bswap16 needs a zero-extended input
            if (!m.brx) { i32c(0xFFFF); op(W_I32_AND); bswap16(); }
            mem(W_I32_STORE16, 0, 0);
        }
        else mem(W_I32_STORE8, 0, 0);
        c.b(W_ELSE);
        slow_handler(x);
        c.b(W_END);
        if (m.update) { lget(L_EA); def(ra); }
    }
    // lmw / stmw: inline when the whole run is aligned and inside one mapped page
    void gen_multi(const BlkEntry& x, const JMem& m) {
        const unsigned r0 = (x.op >> 21) & 31, cnt = 32 - r0;
        if (m.store) for (unsigned r = r0; r < 32; r++) prep(r);
        ea_tlb(x, false);
        tlb_hit_cond(4, m.store);
        lget(L_EA); i32c(int32_t(~PPC_PAGE_MASK)); op(W_I32_AND); i32c(int32_t(PPC_PAGE_SIZE - 4 * cnt)); op(W_I32_LEU);
        op(W_I32_AND);
        c.b(W_IF); c.b(W_VOID);
        host_addr(m.store); lset(L_T);
        for (unsigned j = 0; j < cnt; j++) {
            if (m.store) { lget(L_T); lget(L_CACHE + r0 + j); bswap32(); mem(W_I32_STORE, 0, 4 * j); }
            else { lget(L_T); mem(W_I32_LOAD, 0, 4 * j); bswap32(); lset(L_CACHE + r0 + j); }
        }
        c.b(W_ELSE);
        slow_handler(x);
        if (!m.store) for (unsigned r = r0; r < 32; r++) { load_abs(slot_addr(r)); lset(L_CACHE + r); }
        c.b(W_END);
        if (!m.store) for (unsigned r = r0; r < 32; r++) st[r] = 2;
    }
    // lfs/lfd/stfs/stfd and their indexed forms (no update forms)
    void gen_fp(const BlkEntry& x, const JMem& m) {
        const uint32_t F = A(&ppc_state.fpr[(x.op >> 21) & 31]);
        ea_tlb(x, m.indexed);
        tlb_hit_cond(m.size, m.store);
        c.b(W_IF); c.b(W_VOID);
        host_addr(m.store); lset(L_T);
        if (!m.store && m.size == 8) {
            i32c(0); lget(L_T); mem(W_I32_LOAD, 0, 4); bswap32(); mem(W_I32_STORE, 2, F);
            i32c(0); lget(L_T); mem(W_I32_LOAD, 0, 0); bswap32(); mem(W_I32_STORE, 2, F + 4);
        } else if (!m.store) {
            i32c(0); lget(L_T); mem(W_I32_LOAD, 0, 0); bswap32(); op(W_F32_REINT_I32); op(W_F64_PROMOTE);
            mem(W_F64_STORE, 3, F);
        } else if (m.size == 8) {
            lget(L_T); load_abs(F + 4); bswap32(); mem(W_I32_STORE, 0, 0);
            lget(L_T); load_abs(F); bswap32(); mem(W_I32_STORE, 0, 4);
        } else {
            lget(L_T); i32c(0); mem(W_F64_LOAD, 3, F); op(W_F32_DEMOTE); op(W_I32_REINT_F32); bswap32();
            mem(W_I32_STORE, 0, 0);
        }
        c.b(W_ELSE);
        slow_handler(x);
        c.b(W_END);
    }
    // fmr / fabs / fneg / fnabs (Rc=0): 64-bit moves
    bool gen_fpmove(const BlkEntry& x) {
        const uint32_t FD = A(&ppc_state.fpr[(x.op >> 21) & 31]), FB = A(&ppc_state.fpr[(x.op >> 11) & 31]);
        const uint32_t xo = (x.op >> 1) & 0x3FF;
        if (xo != 72 && xo != 264 && xo != 40 && xo != 136) return false;
        i32c(0); i32c(0); mem(W_I64_LOAD, 3, FB);
        if (xo == 264) { c.b(W_I64_CONST); c.s64(0x7FFFFFFFFFFFFFFFll); op(W_I64_AND); }
        else if (xo == 136) { c.b(W_I64_CONST); c.s64(int64_t(0x8000000000000000ull)); op(W_I64_OR); }
        else if (xo == 40) { c.b(W_I64_CONST); c.s64(int64_t(0x8000000000000000ull)); op(W_I64_XOR); }
        mem(W_I64_STORE, 3, FD);
        return true;
    }
    // ---- AltiVec (K_JVEC) with wasm SIMD ----
    // VRs are cached in v128 locals L_V0 + r like the GPRs (vst: 0 = not
    // loaded, 1 = clean, 2 = dirty), loaded on first use in a block and
    // written back wherever the GPRs are (writeback / flush_clean). Every
    // block starts with none loaded. Code inside a conditional may only use
    // VRs prepared before it (vprep), except inside gen_vec's MSR[VEC] test,
    // whose other arm always exits.
    void vx(uint32_t o) { c.b(0xFD); c.u(o); }
    void vmem(uint32_t addr) { i32c(0); c.b(0xFD); c.u(V_LOAD); c.u(4); c.u(addr); }
    void vstore(uint32_t addr) { c.b(0xFD); c.u(V_STORE); c.u(4); c.u(addr); }   // address 0 pushed before the value
    void vconst(const uint8_t* l) { c.b(0xFD); c.u(V_CONST); for (int j = 0; j < 16; j++) c.b(l[j]); }
    void vshuffle(const uint8_t* l) { c.b(0xFD); c.u(V_SHUFFLE); for (int j = 0; j < 16; j++) c.b(l[j]); }
    static uint32_t vaddr(unsigned r) { return A(&ppc_state.vr[r]); }
    void vprep(unsigned r) { uses_vec = true; if (vst[r]) return; vmem(vaddr(r)); lset(L_V0 + r); vst[r] = 1; }
    void vuse(unsigned r) { vprep(r); lget(L_V0 + r); }
    void vdef(unsigned r) { uses_vec = true; lset(L_V0 + r); vst[r] = 2; }
    // make ppc_state.vr[r] current (top level only)
    void vsync(unsigned r) { if (vst[r] == 2) { i32c(0); lget(L_V0 + r); vstore(vaddr(r)); vst[r] = 1; } }
    void vwriteback() { for (unsigned r = 0; r < 32; r++) if (vst[r] == 2) { i32c(0); lget(L_V0 + r); vstore(vaddr(r)); } }
    void vset_sat() {   // consumes an i32 condition
        c.b(W_IF); c.b(W_VOID);
        i32c(0); load_abs(A(&ppc_state.vscr)); i32c(int32_t(VSCR::SAT)); op(W_I32_OR); mem(W_I32_STORE, 2, A(&ppc_state.vscr));
        c.b(W_END);
    }
    // body of an AltiVec instruction with MSR[VEC] known set; false = not supported (nothing emitted)
    bool gen_vec_body(const BlkEntry& x) {
        const uint32_t o = x.op;
        const unsigned vd = (o >> 21) & 31, va = (o >> 16) & 31, vb = (o >> 11) & 31, vc = (o >> 6) & 31;
        const uint32_t D = vaddr(vd);
        static const uint8_t rev[16] = {15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0};
        if ((o >> 26) == 31) {
            const unsigned ra = va, rb = vb;
            const uint32_t xo = (o >> 1) & 0x3FF;
            switch (xo) {
            case 6: case 38: {   // lvsl / lvsr: u8[k] = sh + 15 - k  /  31 - k - sh
                uint8_t k[16];
                for (int j = 0; j < 16; j++) k[j] = uint8_t((xo == 6 ? 15 : 31) - j);
                if (xo == 38) vconst(k);
                if (ra) { use(ra); use(rb); op(W_I32_ADD); } else use(rb);
                i32c(15); op(W_I32_AND); vx(V_SPLAT8);
                if (xo == 6) { vconst(k); vx(V_ADD8); } else vx(V_SUB8);
                vdef(vd);
                return true;
            }
            case 103: case 359:   // lvx: the 16 bytes, reversed
                ea_tlb(x, true, ~15u); tlb_hit_cond(1, false);
                c.b(W_IF); c.b(W_VOID);
                host_addr(false); c.b(0xFD); c.u(V_LOAD); c.u(0); c.u(0); vconst(rev); vx(V_SWIZZLE); lset(L_V0 + vd);
                c.b(W_ELSE); slow_handler(x); vmem(D); lset(L_V0 + vd); c.b(W_END);
                vst[vd] = 2; uses_vec = true;
                return true;
            case 231: case 487:   // stvx
                vprep(vd);
                ea_tlb(x, true, ~15u); tlb_hit_cond(1, true);
                c.b(W_IF); c.b(W_VOID);
                host_addr(true); lget(L_V0 + vd); vconst(rev); vx(V_SWIZZLE); c.b(0xFD); c.u(V_STORE); c.u(0); c.u(0);
                c.b(W_ELSE); slow_handler(x); c.b(W_END);
                return true;
            case 71:              // lvewx: word element (ea & 15) >> 2 = u32[3 - that], in memory
                vsync(vd);
                ea_tlb(x, true, ~3u); tlb_hit_cond(1, false);
                c.b(W_IF); c.b(W_VOID);
                i32c(int32_t(D + 12)); lget(L_EA); i32c(12); op(W_I32_AND); op(W_I32_SUB);
                host_addr(false); mem(W_I32_LOAD, 0, 0); bswap32(); mem(W_I32_STORE, 0, 0);
                c.b(W_ELSE); slow_handler(x); c.b(W_END);
                vst[vd] = 0;
                return true;
            case 199:             // stvewx
                vsync(vd);
                ea_tlb(x, true, ~3u); tlb_hit_cond(1, true);
                c.b(W_IF); c.b(W_VOID);
                host_addr(true);
                i32c(int32_t(D + 12)); lget(L_EA); i32c(12); op(W_I32_AND); op(W_I32_SUB); mem(W_I32_LOAD, 0, 0);
                bswap32(); mem(W_I32_STORE, 0, 0);
                c.b(W_ELSE); slow_handler(x); c.b(W_END);
                return true;
            }
            return false;
        }
        if (o & 0x20) {
            switch (o & 0x3F) {
            case 32: {   // vmhaddshs: sat16(((a * b) >> 15) + c)
                const unsigned T0 = L_VX, T1 = L_VX + 1, T2 = L_VX + 2;
                vuse(va); vuse(vb); vx(V_EXTMULLO16S); i32c(15); vx(V_SHRS32); vuse(vc); vx(V_EXTLO16S); vx(V_ADD32); lset(T0);
                vuse(va); vuse(vb); vx(V_EXTMULHI16S); i32c(15); vx(V_SHRS32); vuse(vc); vx(V_EXTHI16S); vx(V_ADD32); lset(T1);
                lget(T0); lget(T1); vx(V_NARROW32S); lset(T2);
                lget(T2); vx(V_EXTLO16S); lget(T0); vx(V_XOR);
                lget(T2); vx(V_EXTHI16S); lget(T1); vx(V_XOR); vx(V_OR); vx(V_ANY_TRUE);
                vset_sat();
                lget(T2); vdef(vd);
                return true;
            }
            case 34: vuse(va); vuse(vb); vx(V_MUL16); vuse(vc); vx(V_ADD16); vdef(vd); return true;   // vmladduhm
            case 42: vuse(vb); vuse(va); vuse(vc); vx(V_BITSELECT); vdef(vd); return true;             // vsel
            case 43: {   // vperm
                auto h = [&] { vuse(vc); i32c(15); vx(V_SPLAT8); vx(V_AND); i32c(15); vx(V_SPLAT8); vx(V_XOR); };
                vuse(vb); h(); vx(V_SWIZZLE);
                vuse(va); h(); vx(V_SWIZZLE);
                vuse(vc); i32c(16); vx(V_SPLAT8); vx(V_AND); i32c(0); vx(V_SPLAT8); vx(V_NE8);
                vx(V_BITSELECT); vdef(vd);
                return true;
            }
            case 44: {   // vsldoi: r.u8[k] = k >= sh ? a.u8[k - sh] : b.u8[k + 16 - sh]
                const unsigned sh = (o >> 6) & 15;
                uint8_t l[16];
                for (unsigned k = 0; k < 16; k++) l[k] = uint8_t(k >= sh ? k - sh : 32 + k - sh);
                vuse(va); vuse(vb); vshuffle(l); vdef(vd);
                return true;
            }
            }
            return false;
        }
        const uint32_t sub = o & 0x7FF;
        uint32_t bin = 0;   // lane-wise binary op: d = a op b
        switch (sub) {
        case 0: bin = 0x6E; break;    case 64: bin = 0x8E; break;   case 128: bin = 0xAE; break;    // vaddu[bhw]m
        case 1024: bin = 0x71; break; case 1088: bin = 0x91; break; case 1152: bin = 0xB1; break;   // vsubu[bhw]m
        case 2: bin = 0x79; break;    case 66: bin = 0x99; break;   case 130: bin = 0xB9; break;    // vmaxu
        case 258: bin = 0x78; break;  case 322: bin = 0x98; break;  case 386: bin = 0xB8; break;    // vmaxs
        case 514: bin = 0x77; break;  case 578: bin = 0x97; break;  case 642: bin = 0xB7; break;    // vminu
        case 770: bin = 0x76; break;  case 834: bin = 0x96; break;  case 898: bin = 0xB6; break;    // vmins
        case 1026: bin = 0x7B; break; case 1090: bin = 0x9B; break;                                 // vavgu[bh]
        case 1028: bin = 0x4E; break; case 1092: bin = 0x4F; break; case 1156: bin = 0x50; break;   // vand vandc vor
        case 1220: bin = 0x51; break; case 1284: bin = 0x50; break;                                 // vxor vnor
        case 6: bin = 0x23; break;    case 70: bin = 0x2D; break;   case 134: bin = 0x37; break;    // vcmpequ
        case 518: bin = 0x28; break;  case 582: bin = 0x32; break;  case 646: bin = 0x3C; break;    // vcmpgtu
        case 774: bin = 0x27; break;  case 838: bin = 0x31; break;  case 902: bin = 0x3B; break;    // vcmpgts
        }
        if (bin) {
            vuse(va); vuse(vb); vx(bin); if (sub == 1284) vx(V_NOT); vdef(vd);
            return true;
        }
        switch (sub) {
        case 260: case 324: case 388: case 516: case 580: case 644: case 772: case 836: case 900: {
            // per-lane variable shifts. Usually every lane shifts by the same
            // count (a splatted vB): one SIMD shift; otherwise scalar, lane by
            // lane in ppc_state (lanes are independent, so d may alias a/b).
            const unsigned es = 1u << ((sub >> 6) & 3);          // 1, 2, 4
            const unsigned kind = sub >> 8;                      // 1 = shl, 2 = shr_u, 3 = shr_s
            const uint8_t ldu = es == 1 ? W_I32_LOAD8U : es == 2 ? W_I32_LOAD16U : W_I32_LOAD;
            const uint8_t lds = es == 1 ? W_I32_LOAD8S : es == 2 ? W_I32_LOAD16S : W_I32_LOAD;
            const uint8_t sto = es == 1 ? W_I32_STORE8 : es == 2 ? W_I32_STORE16 : W_I32_STORE;
            const unsigned lg = es == 1 ? 0 : es == 2 ? 1 : 2;
            const uint32_t splat = V_SPLAT8 + lg, eq = 0x23 + 10 * lg, all_true = 0x63 + 0x20 * lg;
            const uint32_t lane0 = es == 1 ? 0x16 : es == 2 ? 0x19 : 0x1B;   // extract_lane(_u)
            const uint32_t sh_op = 0x6B + 0x20 * lg + (kind == 1 ? 0 : kind == 3 ? 1 : 2);
            vprep(va); vprep(vb); vsync(va); vsync(vb);
            vuse(vb); vx(lane0); c.b(0); i32c(int32_t(es * 8 - 1)); op(W_I32_AND); lset(L_T);
            vuse(vb); i32c(int32_t(es * 8 - 1)); vx(splat); vx(V_AND); lget(L_T); vx(splat); vx(eq); vx(all_true);
            c.b(W_IF); c.b(W_VOID);
            lget(L_V0 + va); lget(L_T); vx(sh_op); lset(L_V0 + vd);
            c.b(W_ELSE);
            const uint32_t VA = vaddr(va), VB = vaddr(vb);
            for (unsigned j = 0; j < 16; j += es) {
                i32c(0);
                i32c(0); mem(kind == 3 ? lds : ldu, 0, VA + j);
                i32c(0); mem(ldu, 0, VB + j); i32c(int32_t(es * 8 - 1)); op(W_I32_AND);
                op(kind == 1 ? W_I32_SHL : kind == 2 ? W_I32_SHRU : W_I32_SHRS);
                mem(sto, 0, D + j);
            }
            vmem(D); lset(L_V0 + vd);
            c.b(W_END);
            vst[vd] = 2;
            return true;
        }
        case 524: vuse(vb); vx(0x16); c.b(uint8_t(15 - (va & 15))); vx(V_SPLAT8); vdef(vd); return true;   // vspltb
        case 588: vuse(vb); vx(0x19); c.b(uint8_t(7 - (va & 7))); vx(V_SPLAT16); vdef(vd); return true;    // vsplth
        case 652: vuse(vb); vx(0x1B); c.b(uint8_t(3 - (va & 3))); vx(V_SPLAT32); vdef(vd); return true;    // vspltw
        case 780: case 844: case 908:                                                                       // vspltis[bhw]
            i32c(int32_t(va << 27) >> 27); vx(sub == 780 ? V_SPLAT8 : sub == 844 ? V_SPLAT16 : V_SPLAT32); vdef(vd);
            return true;
        case 270:   // vpkshus: low half from vB, high half from vA; SAT when any halfword is outside 0..255
            vuse(va); i32c(255); vx(V_SPLAT16); vx(V_GTU16); vuse(vb); i32c(255); vx(V_SPLAT16); vx(V_GTU16);
            vx(V_OR); vx(V_ANY_TRUE);
            vset_sat();
            vuse(vb); vuse(va); vx(V_NARROW16U); vdef(vd);
            return true;
        case 12: case 76: case 140: case 268: case 332: case 396: {   // vmrg[hl][bhw]
            const unsigned es = 1u << ((sub >> 6) & 3), n = 16 / es, base = sub >= 256 ? n / 2 : 0;
            uint8_t l[16];
            for (unsigned i = 0; i < n / 2; i++)
                for (unsigned j = 0; j < es; j++) {
                    l[(n - 1 - 2 * i) * es + j] = uint8_t((n - 1 - (base + i)) * es + j);
                    l[(n - 1 - (2 * i + 1)) * es + j] = uint8_t(16 + (n - 1 - (base + i)) * es + j);
                }
            vuse(va); vuse(vb); vshuffle(l); vdef(vd);
            return true;
        }
        }
        return false;
    }
    bool gen_vec(const BlkEntry& x) {
        if ((x.op >> 26) == 31) {   // GPRs used inside the conditional
            if (const unsigned ra = (x.op >> 16) & 31) prep(ra);
            prep((x.op >> 11) & 31);
        }
        const size_t mark = c.v.size();
        uint8_t vst0[32]; std::memcpy(vst0, vst, sizeof vst);
        const bool uv0 = uses_vec;
        auto fail = [&] { c.v.resize(mark); std::memcpy(vst, vst0, sizeof vst); uses_vec = uv0; return false; };
        // MSR[VEC] is tested once per block: when it is clear the handler
        // raises the AltiVec unavailable exception and the code exits, and
        // only a callback (gen_call) can change MSR afterwards.
        if (vec_ok) return gen_vec_body(x) || fail();
        load_abs(A(&ppc_state.msr)); i32c(int32_t(MSR::VEC)); op(W_I32_AND);
        c.b(W_IF); c.b(W_VOID);
        if (!gen_vec_body(x)) return fail();
        c.b(W_ELSE);
        slow_handler(x);   // raises the AltiVec unavailable exception
        ret_idx();         // (it always does; never continue unchecked)
        c.b(W_END);
        vec_ok = true;
        return true;
    }
    // Dispatch for the K_J* kinds. Returns false to fall back to gen_call.
    // DPPC_JIT_MASK2 (debug): 1 b/bl/bcl, 2 bclr, 4 bcctr, 8 spr/cr, 16 alu,
    // 32 loads, 64 stores, 128 fp, 256 lmw/stmw, 512 no-ops, 1024 AltiVec,
    // 2048 light calls (FP arithmetic, mftb), 4096 lwarx/stwcx.
    bool gen_ext(const BlkEntry& x, uint8_t k) {
        static const unsigned mask2 = getenv("DPPC_JIT_MASK2") ? strtoul(getenv("DPPC_JIT_MASK2"), nullptr, 0) : ~0u;
        JMem m;
        switch (k) {
        case K_JB:     if (!(mask2 & 1)) return false; gen_b(x); return true;
        case K_JBCL:   if (!(mask2 & 1)) return false; gen_bcl(x); return true;
        case K_JBCLR:  if (!(mask2 & 2)) return false; gen_bclr(x); return true;
        case K_JBCCTR: if (!(mask2 & 4)) return false; gen_bcctr(x); return true;
        case K_JSPR:   if (!(mask2 & 8)) return false; return gen_spr(x);
        case K_JCR:    if (!(mask2 & 8)) return false; return gen_cr(x);
        case K_JALU:   if (!(mask2 & 16)) return false; return gen_alu(x);
        case K_JNOP:   return (mask2 & 512) != 0;
        case K_JVEC:   if (!(mask2 & 1024)) return false; return gen_vec(x);
        case K_JLIGHT: if (!(mask2 & 2048)) return false; gen_light(x); return true;
        case K_JATOM:  if (!(mask2 & 4096)) return false; gen_atom(x); return true;
        case K_JLOAD: case K_JSTORE: case K_JFP:
            if ((x.op >> 26) == 63) { if (!(mask2 & 128)) return false; return gen_fpmove(x); }
            if (!jit_mem_decode(x, m)) return false;
            if (m.multi) { if (!(mask2 & 256)) return false; gen_multi(x, m); return true; }
            if (m.fp) { if (!(mask2 & 128)) return false; gen_fp(x, m); return true; }
            if (m.store) { if (!(mask2 & 64)) return false; gen_xstore(x, m); return true; }
            if (!(mask2 & 32)) return false;
            gen_xload(x, m); return true;
        }
        return false;
    }

    void gen(const Blk& b) {
        // DPPC_JIT_MASK (debug): 1 ALU, 2 compares, 4 loads, 8 stores, 16 bc;
        // groups whose bit is clear call the interpreter handler instead.
        static const unsigned mask = getenv("DPPC_JIT_MASK") ? strtoul(getenv("DPPC_JIT_MASK"), nullptr, 0) : ~0u;
        for (idx = 0; idx < b.n; idx++) {
            const BlkEntry& x = b.e[idx];
            const int32_t simm = int32_t(int16_t(x.op));
            uint8_t k = x.k;
            if (k == K_LI || k == K_LIS) { if (!(mask & 1)) k = K_CALL; }
            else if (k == K_ADDI || k == K_ADDIS) { if (!(mask & 32)) k = K_CALL; }
            else if (k == K_ORI || k == K_ORIS) { if (!(mask & 64)) k = K_CALL; }
            else if (k == K_OR) { if (!(mask & 128)) k = K_CALL; }
            else if (k == K_ADD) { if (!(mask & 256)) k = K_CALL; }
            else if (k >= K_CMPI && k <= K_CMPL) { if (!(mask & 2)) k = K_CALL; }
            else if (k >= K_LWZ && k <= K_LHZ) { if (!(mask & 4)) k = K_CALL; }
            else if (k >= K_STW && k <= K_STH) { if (!(mask & 8)) k = K_CALL; }
            else if (k == K_BC) { if (!(mask & 16)) k = K_CALL; }
            prof(0);
            switch (k) {
            case K_LI:    i32c(simm); def(x.d); break;
            case K_ADDI:  use(x.a); i32c(simm); op(W_I32_ADD); def(x.d); break;
            case K_LIS:   i32c(int32_t(x.op << 16)); def(x.d); break;
            case K_ADDIS: use(x.a); i32c(int32_t(x.op << 16)); op(W_I32_ADD); def(x.d); break;
            case K_ORI:   use(x.d); i32c(int32_t(x.op & 0xFFFF)); op(W_I32_OR); def(x.a); break;
            case K_ORIS:  use(x.d); i32c(int32_t(x.op << 16)); op(W_I32_OR); def(x.a); break;
            case K_RLWINM:
                use(x.d); if (x.b) { i32c(x.b); op(W_I32_ROTL); }
                i32c(int32_t(x.op)); op(W_I32_AND); def(x.a); break;
            case K_OR:    use(x.d); use(x.b); op(W_I32_OR); def(x.a); break;
            case K_ADD:   use(x.a); use(x.b); op(W_I32_ADD); def(x.d); break;
            case K_CMPI:  prep(x.a); gen_cmp(x, [&] { use(x.a); i32c(simm); }, W_I32_LTS, W_I32_GTS); break;
            case K_CMPLI: prep(x.a); gen_cmp(x, [&] { use(x.a); i32c(int32_t(x.op & 0xFFFF)); }, W_I32_LTU, W_I32_GTU); break;
            case K_CMP:   prep(x.a); prep(x.b); gen_cmp(x, [&] { use(x.a); use(x.b); }, W_I32_LTS, W_I32_GTS); break;
            case K_CMPL:  prep(x.a); prep(x.b); gen_cmp(x, [&] { use(x.a); use(x.b); }, W_I32_LTU, W_I32_GTU); break;
            case K_LWZ:   gen_load(x, 4, A((void*)&mmu_read_vmem_slow<uint32_t>)); break;
            case K_LHZ:   gen_load(x, 2, A((void*)&mmu_read_vmem_slow<uint16_t>)); break;
            case K_LBZ:   gen_load(x, 1, A((void*)&mmu_read_vmem_slow<uint8_t>)); break;
            case K_STW:   gen_store(x, 4, A((void*)&mmu_write_vmem_slow<uint32_t>)); break;
            case K_STH:   gen_store(x, 2, A((void*)&mmu_write_vmem_slow<uint16_t>)); break;
            case K_STB:   gen_store(x, 1, A((void*)&mmu_write_vmem_slow<uint8_t>)); break;
            case K_BC:    gen_bc(x); break;
            default:      if (!gen_ext(x, k)) gen_call(x); break;
            }
        }
        gen_block_end(b);
        if (!no_chain) g_jit_cbhist[ncalls < 3 ? ncalls : 3]++;
    }
    // Code after the last instruction of a block: continue with the
    // fall-through block inside the region, or return n to the dispatcher.
    void gen_block_end(const Blk& b) {
        if (dead) return;
        writeback();
        if (rb && rb[cur].open_end) goto_block(boff + int32_t(b.n << 2), b.n, false, 0);
        // Leave pc at the last instruction, as the interpreter does: an
        // interrupt raised by a timer right after the block takes
        // SRR0 = pc + 4 (ppc_exception_handler, exec_flags == 0).
        idx = b.n - 1;
        if (pc_at != int(idx)) store_pc();
        if (!g_jit_nolink) {   // fall through into the next block's region
            lget(L_PC0); i32c(boff + int32_t(b.n << 2)); op(W_I32_ADD); lset(L_LT);
            link_core(b.n, b.n);
        }
        i32c(int32_t(b.n)); op(W_RETURN);
    }
    void begin_block(unsigned j) {
        cur = j; boff = rb[j].off; idx = 0;
        for (unsigned r = 0; r < C_NUM; r++) st[r] = (rb[j].in >> r) & 1;
        pc_at = (!j && !looped) ? 0 : -1;
        has_call = dead = vec_ok = false;
        for (auto& s : vst) s = 0;
    }
    // Whole region: loop { br_table(L_NEXT) -> member block code }. Every
    // block's code ends by returning to the dispatcher or by branching back
    // to the loop head with L_NEXT set (goto_block).
    void gen_region(const JitBlkInfo* blks, unsigned n, bool loop) {
        rb = blks; nblk = n; looped = loop;
        const bool structured = loop || n > 1;
        // Entered at member L_ENT (0 = the first block). A later member
        // expects the cache slots in its `in` set; loading every member's
        // is harmless (clean values) and keeps the prologue small.
        uint64_t in_any = 0;
        for (unsigned j = 1; j < n; j++) in_any |= blks[j].in;
        if (n > 1) {
            lget(L_ENT); c.b(W_IF); c.b(W_VOID);
            lget(L_ENT); lset(L_NEXT);
            for (unsigned r = 0; r < C_NUM; r++)
                if (in_any >> r & 1) { load_abs(slot_addr(r)); lset(L_CACHE + r); }
            c.b(W_ELSE);
        }
        for (unsigned r = 0; r < C_NUM; r++)
            if (blks[0].in >> r & 1) { load_abs(slot_addr(r)); lset(L_CACHE + r); }
        if (n > 1) c.b(W_END);
        if (structured) { c.b(W_LOOP); c.b(W_VOID); }
        if (n > 1) {
            for (unsigned j = 0; j < n; j++) { c.b(W_BLOCK); c.b(W_VOID); }
            lget(L_NEXT); c.b(W_BR_TABLE); c.u(n - 1);
            for (unsigned j = 0; j < n; j++) c.u(j);   // last one is the default
        }
        for (unsigned j = 0; j < n; j++) {
            if (n > 1) c.b(W_END);
            begin_block(j);
            gen(*blks[j].b);
        }
        if (structured) c.b(W_END);
        c.b(W_UNREACHABLE);
        c.b(W_END);
    }
};

// ---- region planning ----
struct JitPlan { JitBlkInfo blk[64]; unsigned n = 0, insns = 0; bool looped = false; };

inline unsigned jit_calls(const Blk& b) {
    unsigned calls = 0;
    for (unsigned j = 0; j < b.n; j++) calls += b.e[j].k == K_CALL;
    return calls;
}

// Collect the entry block and the blocks reachable through static
// successors inside the same page. Only blocks that are currently decoded
// and valid in the block table are taken (they have been executed; never
// taken paths stay out).
void jit_plan(const Blk& entry, const uint8_t* pc_real, uint32_t pc, JitPlan& p) {
    const int32_t lo = -int32_t(pc & ~PPC_PAGE_MASK), hi = lo + int32_t(PPC_PAGE_SIZE);
    const uintptr_t fp_cur = blk_fp_cur();
    auto open_end = [&](const Blk& b, int32_t off) {
        return !blk_terminator(ppc_read_instruction(pc_real + off + ((b.n - 1) << 2)));
    };
    p.blk[0] = {&entry, 0, entry.raw0, 0, open_end(entry, 0)};
    p.n = 1; p.insns = entry.n;
    const unsigned max = std::min<unsigned>(JIT_REGION_MAX, 64);
    auto add = [&](int32_t toff) {
        if (toff == 0) { if (max) p.looped = true; return; }
        if (toff < lo || toff >= hi || p.n >= max) return;
        for (unsigned j = 1; j < p.n; j++) if (p.blk[j].off == toff) return;
        const uintptr_t tag = uintptr_t(pc_real + toff);
        const uint32_t bidx = blk_index(tag);
        const Blk& t = g_blk_table[blk_tag_match(g_blk_table[bidx].tag, tag, fp_cur) ? bidx : bidx ^ 1];
        uint32_t raw0;
        std::memcpy(&raw0, pc_real + toff, 4);
        if (!blk_tag_match(t.tag, tag, fp_cur) || t.pgen != entry.pgen || t.raw0 != raw0) return;
        if (t.hle) return;   // a loop the dispatcher runs natively: regions exit to it
        // A block with FP instructions is valid for one MSR[FP] state only.
        // The dispatcher checks that state through the entry block's tag,
        // so such a block may only join a region whose entry has it too.
        if ((t.tag & 3) && !(entry.tag & 3)) return;
        if (p.insns + t.n > JIT_REGION_INSNS || jit_calls(t) > JIT_MAX_CALLS) return;
        p.blk[p.n++] = {&t, toff, raw0, 0, open_end(t, toff)};
        p.insns += t.n;
    };
    for (unsigned i = 0; i < p.n; i++) {
        const Blk& b = *p.blk[i].b;
        const int32_t off = p.blk[i].off;
        for (unsigned j = 0; j < b.n; j++) {
            const BlkEntry& x = b.e[j];
            // static successors; keep in sync with the emitters that call goto_block
            const int32_t here = off + int32_t(j << 2);
            if (x.k == K_BC || x.k == K_JBCL) add(here + int32_t(int16_t(x.op & ~3U)));
            else if (x.k == K_JB && !(x.op & 1)) add(here + (int32_t((x.op & ~3U) << 6) >> 6));
            else if (x.k == K_JB && g_jit_callret) {
                // bl: the callee, and the return site so that its blr can come back
                const int32_t tgt = here + (int32_t((x.op & ~3U) << 6) >> 6);
                add(tgt);
                bool member = tgt == 0 && p.looped;
                for (unsigned q = 1; q < p.n; q++) member |= p.blk[q].off == tgt;
                if (member) {
                    add(here + 4);
                    for (unsigned q = 1; q < p.n; q++) if (p.blk[q].off == here + 4) p.blk[q].ret = true;
                }
            }
        }
        if (p.blk[i].open_end) add(off + int32_t(b.n << 2));
    }
}

void jit_emit_module(WasmBuf& m, const JitGen& g) {
    const uint8_t hdr[] = {0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00};
    m.v.assign(hdr, hdr + sizeof(hdr));
    WasmBuf s;
    // types: jit (i32)->i32, op (i32)->(), rd (i32,i32)->i32, wr (i32,i32,i32)->(),
    // link (i32,i32,i32,i32)->i32
    const bool link = !g_jit_nolink;
    s.u(6);
    s.b(0x60); s.u(1); s.b(W_T_I32); s.u(1); s.b(W_T_I32);
    s.b(0x60); s.u(1); s.b(W_T_I32); s.u(0);
    s.b(0x60); s.u(2); s.b(W_T_I32); s.b(W_T_I32); s.u(1); s.b(W_T_I32);
    s.b(0x60); s.u(3); s.b(W_T_I32); s.b(W_T_I32); s.b(W_T_I32); s.u(0);
    s.b(0x60); s.u(4); s.b(W_T_I32); s.b(W_T_I32); s.b(W_T_I32); s.b(W_T_I32); s.u(1); s.b(W_T_I32);
    s.b(0x60); s.u(3); s.b(W_T_I32); s.b(W_T_I32); s.b(W_T_I32); s.u(1); s.b(W_T_I32);   // ent
    m.append_section(1, s);
    s.v.clear();
    s.u(2);
    s.str("e"); s.str("m"); s.b(0x02); s.b(0x00); s.u(0);              // memory, min 0
    s.str("e"); s.str("t"); s.b(0x01); s.b(0x70); s.b(0x00); s.u(0);   // funcref table, min 0
    m.append_section(2, s);
    s.v.clear();
    s.u(link ? 2 : 1); s.u(T_ENT);  // region function: (pc0, host, entry member) -> index
    if (link) s.u(T_LINK);         // gen_link_helper
    m.append_section(3, s);
    s.v.clear();
    s.u(1); s.str("f"); s.b(0x00); s.u(0);
    m.append_section(7, s);
    s.v.clear();
    WasmBuf body;
    body.u(g.uses_vec ? 3 : 2); body.u(L_I32_END - L_PARAMS); body.b(W_T_I32); body.u(1); body.b(W_T_I64);
    if (g.uses_vec) { body.u(L_V_END - L_V0); body.b(0x7B); }
    body.v.insert(body.v.end(), g.c.v.begin(), g.c.v.end());
    s.u(link ? 2 : 1); s.u(body.v.size()); s.v.insert(s.v.end(), body.v.begin(), body.v.end());
    if (link) {
        // the helper depends on the time flavour only
        static std::vector<uint8_t> helper[2];
        std::vector<uint8_t>& h = helper[g_jit_real];
        if (h.empty()) {
            JitGen lg;
            lg.gen_link_helper();
            WasmBuf hb;
            hb.u(2); hb.u(1); hb.b(W_T_I32); hb.u(1); hb.b(W_T_I64);
            hb.v.insert(hb.v.end(), lg.c.v.begin(), lg.c.v.end());
            h = std::move(hb.v);
        }
        s.u(h.size()); s.v.insert(s.v.end(), h.begin(), h.end());
    }
    m.append_section(10, s);
    // name section: profiles show the guest address the region was compiled at
    s.v.clear();
    s.str("name");
    WasmBuf fn;
    { char t[16]; snprintf(t, sizeof t, "r%08x", g.name_pc); fn.u(1); fn.u(0); fn.str(t); }
    s.b(1); s.u(fn.v.size()); s.v.insert(s.v.end(), fn.v.begin(), fn.v.end());
    m.append_section(0, s);
}

std::vector<uint8_t> jit_module(JitPlan& p, uint32_t pc, std::vector<uint32_t*>& cells) {
    for (unsigned j = 0; j < p.n; j++) {   // scan pass: which slots each block loads first
        JitGen s;
        s.no_chain = true; s.rb = p.blk; s.nblk = p.n; s.looped = true;
        s.begin_block(j);
        s.ld_mask = 0;
        s.gen(*p.blk[j].b);
        p.blk[j].in = s.ld_mask;
    }
    JitGen g;
    g.name_pc = pc;
    g.cells = &cells;
    g.no_chain = JIT_REGION_MAX == 0;
    g.gen_region(p.blk, p.n, p.looped);
    WasmBuf m;
    jit_emit_module(m, g);
    return std::move(m.v);
}

void jit_release(Blk& b) { b.jit = 0; }

// Is the code around (pc_real, pc), the address of the region's first block,
// what region r was compiled from? Member `skip` is not compared: the
// caller matched it by its contents hash.
bool jit_region_fits(const JitRegion& r, const uint8_t* pc_real, uint32_t pc, unsigned skip) {
    if (r.fp_sens && r.grabber != ppc_opcode_grabber) return false;
    const int32_t lo = -int32_t(pc & ~PPC_PAGE_MASK), hi = lo + int32_t(PPC_PAGE_SIZE);
    for (unsigned i = 0; i < r.m.size(); i++) {
        if (i == skip) continue;
        const JitMember& m = r.m[i];
        const int32_t end = m.off + int32_t(m.n << 2);
        if (m.off < lo || end > hi) return false;
        // a block cut short by the page end would decode longer elsewhere
        if (m.open_end && m.n < BLK_MAX && end != hi) return false;
        if (std::memcmp(pc_real + m.off, &r.raw[m.raw_at], m.n << 2)) return false;
    }
    return true;
}

// The cache maps a block's contents hash to k | member << 16: the region in
// slot k has that block as member `member`, and can be entered there.

// after (re)decoding: reuse code already compiled for these contents
void jit_attach(Blk& b, const uint8_t* pc_real, uint32_t pc) {
    if (b.hle) return;   // run natively by the dispatcher (hle_loop_run), never compiled
    const auto range = g_jit.map.equal_range(b.jh);
    for (auto it = range.first; it != range.second; ++it) {
        const uint32_t k = it->second & 0xFFFF, i = it->second >> 16;
        const JitRegion& r = g_jit.reg[k];
        const int32_t off = r.m[i].off;
        // a region with FP instructions serves one MSR[FP] state; the
        // dispatcher only checks that state for blocks tagged with it
        if (i && r.fp_sens && !(b.tag & 3)) continue;
        if (((pc - off) ^ pc) & PPC_PAGE_MASK) continue;
        if (!jit_region_fits(r, pc_real - off, pc - off, i)) { g_jit.misfit++; continue; }
        b.jit = g_jit.slots[k];
        b.jit_k = k;
        b.jit_off = off;
        b.jit_ent = i;
        g_jit.reused++;
        return;
    }
}

// forget region k's cache entries
void jit_map_erase(uint32_t k) {
    const JitRegion& r = g_jit.reg[k];
    for (unsigned i = 0; i < r.m.size(); i++) {
        const auto range = g_jit.map.equal_range(r.m[i].jh);
        for (auto it = range.first; it != range.second; ++it)
            if (it->second == (k | i << 16)) { g_jit.map.erase(it); break; }
    }
}

// Drop all compiled code (the time flavour changed).
void jit_flush_all() {
    g_jit.map.clear();
    g_jit.free.clear();
    for (unsigned k = 0; k < g_jit.slots.size(); k++) { g_jit.used[k] = 0; g_jit.free.push_back(k); g_jit_cells.put(g_jit.reg[k].cells); }
    jit_link_invalidate();
    if (g_blk_table)
        for (unsigned j = 0; j < (1u << BLK_BITS); j++) { g_blk_table[j].jit = 0; g_blk_table[j].hits = 0; }
}
void jit_set_flavor(bool real) {
    if (g_jit_real == real) return;
    g_jit_real = real;
    jit_flush_all();
}

constexpr unsigned JIT_CHUNK = 256;  // slots are grown and evicted in chunks

void jit_compile(Blk& b, const uint8_t* pc_real, uint32_t pc) {
    static_assert(sizeof(TLBEntry) == 32, "jit assumes 32-byte TLB entries");
    jit_attach(b, pc_real, pc);   // another block with the same contents may have compiled it
    if (b.jit) return;
    const unsigned calls = jit_calls(b);
    g_jit_hothist[calls < 3 ? calls : 3]++;
    if (calls > JIT_MAX_CALLS) return;
    if (g_jit.free.empty()) {
        if (g_jit.slots.size() < JIT_MAX_SLOTS) {
            const int base = jit_js_grow(JIT_CHUNK);
            if (base < 0) return;
            for (unsigned j = 0; j < JIT_CHUNK; j++) {
                g_jit.free.push_back(g_jit.slots.size());
                g_jit.slots.push_back(uint32_t(base) + j);
                g_jit.key.push_back(0);
                g_jit.used.push_back(0);
                g_jit.reg.emplace_back();
            }
        } else {
            // evict one chunk round-robin and detach every block using it
            const unsigned size = g_jit.slots.size(), start = g_jit.evict;
            g_jit.evict = (start + JIT_CHUNK) % size;
            for (unsigned k = start; k < start + JIT_CHUNK; k++) {
                if (g_jit.used[k]) { jit_map_erase(k); g_jit.used[k] = 0; g_jit.evicted++; }
                g_jit_cells.put(g_jit.reg[k].cells);
                g_jit.free.push_back(k);
            }
            jit_link_invalidate();   // links into the evicted slots
            for (unsigned j = 0; j < (1u << BLK_BITS); j++) {
                Blk& o = g_blk_table[j];
                if (o.jit && o.jit_k - start < JIT_CHUNK) { o.jit = 0; o.hits = 0; }
            }
        }
    }
    const unsigned k = g_jit.free.back(); g_jit.free.pop_back();
    JitPlan plan;
    jit_plan(b, pc_real, pc, plan);
    std::vector<uint32_t*> cells;
    const double tc0 = g_jit_xs ? emscripten_get_now() : 0;
    const std::vector<uint8_t> mod = jit_module(plan, pc, cells);
    const double tc1 = g_jit_xs ? emscripten_get_now() : 0;
    g_jx_tgen += tc1 - tc0;
    static int dump = getenv("DPPC_JIT_DUMP") ? atoi(getenv("DPPC_JIT_DUMP")) : 0;
    // DPPC_JIT_DUMP_PC=<hex>[,<hex>...]: dump the regions compiled at these addresses
    static const std::vector<uint32_t> dump_pcs = [] {
        std::vector<uint32_t> v;
        for (const char* e = getenv("DPPC_JIT_DUMP_PC"); e && *e;) {
            char* end; v.push_back(strtoul(e, &end, 16));
            e = *end ? end + 1 : end;
        }
        return v;
    }();
    const bool dump_this = std::find(dump_pcs.begin(), dump_pcs.end(), pc) != dump_pcs.end();
    if ((dump > 0 && plan.n >= 2) || dump_this) {
        if (!dump_this) dump--;
        std::string t = "JITDUMP pc=";
        { char q[16]; snprintf(q, sizeof q, "%08x", pc); t += q; }
        char h[48];
        for (unsigned i = 0; i < plan.n; i++) {
            const Blk& o = *plan.blk[i].b;
            snprintf(h, sizeof h, " | blk%u off=%d in=%llx%s:", i, plan.blk[i].off, (unsigned long long)plan.blk[i].in,
                plan.blk[i].open_end ? " open" : ""); t += h;
            for (unsigned j = 0; j < o.n; j++) { snprintf(h, sizeof h, " %u:%08x", o.e[j].k, ppc_read_instruction(pc_real + plan.blk[i].off + 4 * j)); t += h; }
        }
        t += " mod ";
        for (uint8_t c : mod) { snprintf(h, sizeof h, "%02x", c); t += h; }
        fprintf(stderr, "%s\n", t.c_str());
    }
    const int inst_ok = jit_js_install(mod.data(), int(mod.size()), int(g_jit.slots[k]));
    if (g_jit_xs) g_jx_tinst += emscripten_get_now() - tc1;
    if (!inst_ok) {
        g_jit.failed++;
        g_jit_cells.put(cells);
        g_jit.free.push_back(k);
        b.hits = 0;
        return;
    }
    g_jit.compiled++;
    g_jit.blocks += plan.n; g_jit.insns += plan.insns; g_jit.bytes += mod.size();
    JitRegion& r = g_jit.reg[k];
    if (!r.m.empty() && g_jit.used[k]) jit_map_erase(k);
    r.m.clear(); r.raw.clear();
    g_jit_cells.put(r.cells);   // empty unless the slot was freed without going through eviction
    r.cells = std::move(cells);
    r.grabber = ppc_opcode_grabber;
    r.fp_sens = (b.tag & 3) != 0;   // members with FP instructions need an entry with them (jit_plan)
    for (unsigned i = 0; i < plan.n; i++) {
        const JitBlkInfo& o = plan.blk[i];
        r.m.push_back({o.off, o.b->n, uint32_t(r.raw.size()), o.open_end, o.b->jh});
        r.raw.resize(r.raw.size() + o.b->n);
        std::memcpy(&r.raw[r.m.back().raw_at], pc_real + o.off, o.b->n << 2);
    }
    g_jit.key[k] = b.jh;
    g_jit.used[k] = 1;
    g_jit.map.emplace(b.jh, k);
    b.jit = g_jit.slots[k];
    b.jit_k = k;
    b.jit_off = 0;
    b.jit_ent = 0;
    // The other members can be entered directly too, so they need no region
    // of their own (the dispatcher re-enters a loop at whichever block
    // follows a timer event; before, each of those became another copy).
    for (unsigned i = 1; i < plan.n && g_jit_multi; i++) {
        Blk& o = const_cast<Blk&>(*plan.blk[i].b);
        if ((b.tag & 3) && !(o.tag & 3)) continue;   // FP state is checked through the block's tag
        g_jit.map.emplace(o.jh, k | i << 16);
        if (o.jit) continue;
        o.jit = g_jit.slots[k];
        o.jit_k = k;
        o.jit_off = plan.blk[i].off;
        o.jit_ent = i;
    }
}

bool jit_verify_on() {
    static const bool on = getenv("DPPC_JIT_VERIFY") != nullptr;
    return on;
}

// Reference interpreter for blocks made only of inline register ops.
unsigned verify_interp(const Blk& b, uint32_t pc0) {
    uint32_t* const gpr = ppc_state.gpr;
    for (unsigned i = 0; i < b.n; i++) {
        const BlkEntry& x = b.e[i];
        const int32_t simm = int32_t(int16_t(x.op));
        auto cmpf = [&](bool lt, bool gt) {
            const uint32_t c = lt ? 0x80000000UL : gt ? 0x40000000UL : 0x20000000UL;
            ppc_state.cr = (ppc_state.cr & ~(0xF0000000UL >> x.d)) |
                ((c + ((ppc_state.spr[SPR::XER] & XER::SO) >> 3)) >> x.d);
        };
        ppc_state.pc = pc0 + 4 * i;
        switch (x.k) {
        case K_LI:     gpr[x.d] = simm; break;
        case K_ADDI:   gpr[x.d] = gpr[x.a] + simm; break;
        case K_LIS:    gpr[x.d] = x.op << 16; break;
        case K_ADDIS:  gpr[x.d] = gpr[x.a] + (x.op << 16); break;
        case K_ORI:    gpr[x.a] = gpr[x.d] | (x.op & 0xFFFF); break;
        case K_ORIS:   gpr[x.a] = gpr[x.d] | (x.op << 16); break;
        case K_RLWINM: { const uint32_t v = gpr[x.d], sh = x.b;
            gpr[x.a] = ((v << sh) | (v >> ((32 - sh) & 31))) & x.op; } break;
        case K_OR:     gpr[x.a] = gpr[x.d] | gpr[x.b]; break;
        case K_ADD:    gpr[x.d] = gpr[x.a] + gpr[x.b]; break;
        case K_CMPI:   cmpf(int32_t(gpr[x.a]) < simm, int32_t(gpr[x.a]) > simm); break;
        case K_CMPLI:  cmpf(gpr[x.a] < (x.op & 0xFFFF), gpr[x.a] > (x.op & 0xFFFF)); break;
        case K_CMP:    cmpf(int32_t(gpr[x.a]) < int32_t(gpr[x.b]), int32_t(gpr[x.a]) > int32_t(gpr[x.b])); break;
        case K_CMPL:   cmpf(gpr[x.a] < gpr[x.b], gpr[x.a] > gpr[x.b]); break;
        case K_BC: {
            const uint32_t bo = x.d, bi = x.a;
            if (!(bo & 0x04)) ppc_state.spr[SPR::CTR]--;
            const bool ctr_ok = (bo & 0x04) || ((ppc_state.spr[SPR::CTR] != 0) == !(bo & 0x02));
            const bool cnd_ok = (bo & 0x10) || (!(ppc_state.cr & (0x80000000UL >> bi)) == !(bo & 0x08));
            if (ctr_ok && cnd_ok) {
                const int32_t bd = int32_t(int16_t(x.op & ~3U));
                ppc_next_instruction_address = uint32_t(ppc_state.pc + bd);
                if (bd && !disable_branch_folding) branch_folding();
                exec_flags = EXEF_BRANCH;
                return i;
            }
        } break;
        default: return ~0u;
        }
    }
    return b.n;
}

unsigned jit_verify2(const Blk& b, uint32_t pc0, const uint8_t* pc_real);
unsigned jit_verify(const Blk& b, uint32_t pc0, const uint8_t* pc_real) {
    static const bool old_mode = !strcmp(getenv("DPPC_JIT_VERIFY"), "old");
    if (!old_mode) return jit_verify2(b, pc0, pc_real);
    auto jf0 = reinterpret_cast<uint32_t (*)(uint32_t, uint32_t, uint32_t)>(uintptr_t(b.jit));
    auto jf = [&](uint32_t pc) { return jf0(pc, uint32_t(uintptr_t(pc_real)), 0); };
    for (unsigned j = 0; j < b.n; j++) {
        const uint8_t k = b.e[j].k;
        if (k == K_CALL || (k >= K_LWZ && k <= K_STH)) return jf(pc0);
    }
    struct S { uint32_t gpr[32], cr, ctr, pc, ef, nia; uint64_t vt; };
    auto snap = [] { S s; memset(&s, 0, sizeof s); memcpy(s.gpr, ppc_state.gpr, sizeof s.gpr); s.cr = ppc_state.cr;
        s.ctr = ppc_state.spr[SPR::CTR]; s.pc = ppc_state.pc; s.ef = exec_flags;
        s.nia = ppc_next_instruction_address; s.vt = g_virt_time; return s; };
    auto restore = [](const S& s) { memcpy(ppc_state.gpr, s.gpr, sizeof s.gpr); ppc_state.cr = s.cr;
        ppc_state.spr[SPR::CTR] = s.ctr; ppc_state.pc = s.pc; exec_flags = s.ef;
        ppc_next_instruction_address = s.nia; g_virt_time = s.vt; };
    const S s0 = snap();
    const unsigned ri = verify_interp(b, pc0);
    const S sr = snap();
    restore(s0);
    const unsigned ji = jf(pc0);
    const S sj = snap();
    static int reports = 0;
    if ((ri != ji || memcmp(&sr, &sj, sizeof(S))) && reports < 20) {
        reports++;
        std::string t = "JITVERIFY mismatch ops";
        char h[64];
        for (unsigned j = 0; j < b.n; j++) { snprintf(h, sizeof h, " %u:%08x", b.e[j].k, b.e[j].op); t += h; }
        snprintf(h, sizeof h, " | ri=%u ji=%u", ri, ji); t += h;
        for (int r = 0; r < 32; r++) if (sr.gpr[r] != sj.gpr[r]) { snprintf(h, sizeof h, " r%d %x/%x(in %x)", r, sr.gpr[r], sj.gpr[r], s0.gpr[r]); t += h; }
        if (sr.cr != sj.cr) { snprintf(h, sizeof h, " cr %x/%x", sr.cr, sj.cr); t += h; }
        if (sr.ctr != sj.ctr) { snprintf(h, sizeof h, " ctr %x/%x", sr.ctr, sj.ctr); t += h; }
        if (sr.pc != sj.pc) { snprintf(h, sizeof h, " pc %x/%x", sr.pc, sj.pc); t += h; }
        if (sr.ef != sj.ef || sr.nia != sj.nia) { snprintf(h, sizeof h, " ef %x/%x nia %x/%x", sr.ef, sj.ef, sr.nia, sj.nia); t += h; }
        if (sr.vt != sj.vt) t += " vt";
        fprintf(stderr, "%s\n", t.c_str());
    }
    restore(sr);   // continue with the reference result
    return ri;
}

// DPPC_JIT_VERIFY (agent B): run the block through the interpreter handlers
// (reference), roll everything back, run the compiled code, and compare the
// whole ppc_state (GPR, FPR, CR, XER, LR, CTR, pc, ...), exec_flags, the next
// instruction address, virtual time and every stored byte. Blocks with a
// K_CALL entry are not comparable (unknown side effects) and just run
// compiled; blocks whose memory accesses miss the fast TLB path (MMIO, faults)
// or that may enter an HLE routine finish in the interpreter.
struct JitVJ { uint8_t* p; uint32_t len; uint8_t old[128], ref[128]; };
unsigned jit_verify2(const Blk& b, uint32_t pc0, const uint8_t* pc_real) {
    auto jf0 = reinterpret_cast<uint32_t (*)(uint32_t, uint32_t, uint32_t)>(uintptr_t(b.jit));
    auto jf = [&](uint32_t pc) { return jf0(pc, uint32_t(uintptr_t(pc_real)), 0); };
    // DPPC_JIT_VERIFY=N: compare one block execution in N (the rest just run compiled)
    static const unsigned every = std::max(1, atoi(getenv("DPPC_JIT_VERIFY")));
    static unsigned vctr = 0;
    if (every > 1 && ++vctr % every) return jf(pc0);
    for (unsigned j = 0; j < b.n; j++)
        if (b.e[j].k == K_CALL) { g_jit_vstat[1]++; return jf(pc0); }
    static SetPRS s0, sr;
    static JitVJ jr[BLK_MAX];
    unsigned nj = 0;
    memcpy(&s0, &ppc_state, sizeof s0);
    const uint32_t ef0 = exec_flags, nia0 = ppc_next_instruction_address;
    const uint64_t vt0 = g_virt_time;
    HleCacheEntry* hle_e = nullptr;
    uint8_t hle_r = 0;
    bool cmp = true;
    uint32_t* const gpr = ppc_state.gpr;
    unsigned i = 0;
    for (;;) {
        const BlkEntry& x = b.e[i];
        const uint32_t o = x.op;
        const int32_t simm = int32_t(int16_t(o));
        JMem m;
        if (cmp && jit_mem_decode(x, m)) {
            const unsigned rd = (o >> 21) & 31, ra = (o >> 16) & 31, rb = (o >> 11) & 31;
            const uint32_t ea = (m.indexed ? gpr[rb] + (ra ? gpr[ra] : 0) : (ra ? gpr[ra] : 0) + simm) & m.amask;
            const uint32_t len = m.multi ? 4 * (32 - rd) : m.size;
            const TLBEntry* te = &pCurDTLB1[(ea >> PPC_PAGE_SIZE_BITS) & (PPC_TLB1_SIZE - 1)];
            constexpr uint16_t ok = TLBFlags::PAGE_WRITABLE | TLBFlags::PTE_SET_C;
            const bool hit = te->tag == (ea & PPC_PAGE_MASK) && !(ea & (m.size - 1)) &&
                (!m.store || (te->flags & ok) == ok) && (ea & ~PPC_PAGE_MASK) + len <= PPC_PAGE_SIZE;
            if (!hit) cmp = false;
            else if (m.store) {
                JitVJ& j = jr[nj++];
                j.p = (uint8_t*)uintptr_t(te->host_va_offs_w + ea); j.len = len; memcpy(j.old, j.p, len);
            }
        }
        if (cmp && ((x.k == K_JB && (o & 1)) || x.k == K_JBCCTR)) {
            const uint32_t t = x.k == K_JB ? ppc_state.pc + (int32_t((o & ~3u) << 6) >> 6)
                                           : ppc_state.spr[SPR::CTR] & ~3u;
            HleCacheEntry& e = hle_cache[(t >> 2) & (HLE_CACHE_SIZE - 1)];
            if (e.addr == t && e.kind == 1 && e.recheck >= 3) { hle_e = &e; hle_r = e.recheck; }
            else cmp = false;
        }
        auto cmpf = [&](bool lt, bool gt) {
            const uint32_t c = lt ? 0x80000000UL : gt ? 0x40000000UL : 0x20000000UL;
            ppc_state.cr = (ppc_state.cr & ~(0xF0000000UL >> x.d)) |
                ((c + ((ppc_state.spr[SPR::XER] & XER::SO) >> 3)) >> x.d);
        };
        switch (x.k) {   // kinds whose entry was rewritten by blk_classify: as the block interpreter
        case K_LI:     gpr[x.d] = simm; break;
        case K_ADDI:   gpr[x.d] = gpr[x.a] + simm; break;
        case K_LIS:    gpr[x.d] = x.op << 16; break;
        case K_ADDIS:  gpr[x.d] = gpr[x.a] + (x.op << 16); break;
        case K_ORI:    gpr[x.a] = gpr[x.d] | (x.op & 0xFFFF); break;
        case K_ORIS:   gpr[x.a] = gpr[x.d] | (x.op << 16); break;
        case K_RLWINM: { const uint32_t v = gpr[x.d], sh = x.b;
            gpr[x.a] = ((v << sh) | (v >> ((32 - sh) & 31))) & x.op; } break;
        case K_OR:     gpr[x.a] = gpr[x.d] | gpr[x.b]; break;
        case K_ADD:    gpr[x.d] = gpr[x.a] + gpr[x.b]; break;
        case K_CMPI:   cmpf(int32_t(gpr[x.a]) < simm, int32_t(gpr[x.a]) > simm); break;
        case K_CMPLI:  cmpf(gpr[x.a] < (x.op & 0xFFFF), gpr[x.a] > (x.op & 0xFFFF)); break;
        case K_CMP:    cmpf(int32_t(gpr[x.a]) < int32_t(gpr[x.b]), int32_t(gpr[x.a]) > int32_t(gpr[x.b])); break;
        case K_CMPL:   cmpf(gpr[x.a] < gpr[x.b], gpr[x.a] > gpr[x.b]); break;
        default:       x.fn(x.op); break;   // op is the original opcode for every other kind
        }
        if (exec_flags) break;
        if (++i == b.n) break;
        ppc_state.pc = pc0 + (i << 2);
    }
    const unsigned ri = i;
    if (!cmp) { g_jit_vstat[2]++; return ri; }
    g_jit_vstat[0]++;
    memcpy(&sr, &ppc_state, sizeof sr);
    const uint32_t efr = exec_flags, niar = ppc_next_instruction_address;
    const uint64_t vtr = g_virt_time;
    for (unsigned j = 0; j < nj; j++) memcpy(jr[j].ref, jr[j].p, jr[j].len);
    // roll back and run the compiled code
    memcpy(&ppc_state, &s0, sizeof s0);
    exec_flags = ef0; ppc_next_instruction_address = nia0; g_virt_time = vt0;
    for (unsigned j = nj; j-- > 0;) memcpy(jr[j].p, jr[j].old, jr[j].len);
    if (hle_e) hle_e->recheck = hle_r;
    const unsigned ji = jf(pc0);
    bool bad = ri != ji || memcmp(&sr, &ppc_state, sizeof sr) || efr != exec_flags ||
        niar != ppc_next_instruction_address || vtr != g_virt_time;
    int badmem = -1;
    for (unsigned j = 0; j < nj; j++)
        if (memcmp(jr[j].ref, jr[j].p, jr[j].len)) { bad = true; badmem = int(j); }
    if (bad) {
        g_jit_vstat[3]++;
        static int reports = 0;
        if (reports < 40) {
            reports++;
            std::string t = "JITVERIFY mismatch ops";
            char h[160];
            for (unsigned j = 0; j < b.n; j++) { snprintf(h, sizeof h, " %u:%08x", b.e[j].k, b.e[j].op); t += h; }
            snprintf(h, sizeof h, " | pc0=%08x ri=%u ji=%u", pc0, ri, ji); t += h;
            for (int r = 0; r < 32; r++) if (sr.gpr[r] != ppc_state.gpr[r]) {
                snprintf(h, sizeof h, " r%d %x/%x(in %x)", r, sr.gpr[r], ppc_state.gpr[r], s0.gpr[r]); t += h; }
            for (int r = 0; r < 32; r++) if (memcmp(&sr.vr[r], &ppc_state.vr[r], 16)) {
                snprintf(h, sizeof h, " v%d %016llx%016llx/%016llx%016llx", r, (unsigned long long)sr.vr[r].u64[1],
                    (unsigned long long)sr.vr[r].u64[0], (unsigned long long)ppc_state.vr[r].u64[1],
                    (unsigned long long)ppc_state.vr[r].u64[0]); t += h; }
            if (sr.vscr != ppc_state.vscr) t += " vscr";
            for (int r = 0; r < 32; r++) if (sr.fpr[r].int64_r != ppc_state.fpr[r].int64_r) {
                snprintf(h, sizeof h, " f%d %llx/%llx", r, (unsigned long long)sr.fpr[r].int64_r,
                    (unsigned long long)ppc_state.fpr[r].int64_r); t += h; }
            auto d = [&](const char* n, uint32_t a, uint32_t c, uint32_t in) {
                if (a != c) { snprintf(h, sizeof h, " %s %x/%x(in %x)", n, a, c, in); t += h; } };
            d("cr", sr.cr, ppc_state.cr, s0.cr);
            d("xer", sr.spr[SPR::XER], ppc_state.spr[SPR::XER], s0.spr[SPR::XER]);
            d("lr", sr.spr[SPR::LR], ppc_state.spr[SPR::LR], s0.spr[SPR::LR]);
            d("ctr", sr.spr[SPR::CTR], ppc_state.spr[SPR::CTR], s0.spr[SPR::CTR]);
            d("pc", sr.pc, ppc_state.pc, s0.pc);
            d("ef", efr, exec_flags, ef0);
            d("nia", niar, ppc_next_instruction_address, nia0);
            if (vtr != g_virt_time) t += " vt";
            if (badmem >= 0) { snprintf(h, sizeof h, " mem[%d] len %u %02x%02x%02x%02x/%02x%02x%02x%02x", badmem, jr[badmem].len,
                jr[badmem].ref[0], jr[badmem].ref[1], jr[badmem].ref[2], jr[badmem].ref[3],
                jr[badmem].p[0], jr[badmem].p[1], jr[badmem].p[2], jr[badmem].p[3]); t += h; }
            fprintf(stderr, "%s\n", t.c_str());
        }
    }
    // continue with the reference result
    memcpy(&ppc_state, &sr, sizeof sr);
    exec_flags = efr; ppc_next_instruction_address = niar; g_virt_time = vtr;
    for (unsigned j = 0; j < nj; j++) memcpy(jr[j].p, jr[j].ref, jr[j].len);
    return ri;
}

// DPPC_JIT_TRACE=<log2 interval>[,from,to]: rolling hash of guest state
// after every block; prints a checkpoint every 2^interval blocks and every
// block with index in [from, to). Compare runs with and without DPPC_NO_JIT.
struct JitTrace { bool on = false; unsigned sh = 20; uint64_t from = ~0ull, to = 0, c = 0; uint64_t h = 0; };
JitTrace& jit_trace() {
    static JitTrace t = [] {
        JitTrace t;
        if (const char* e = getenv("DPPC_JIT_TRACE")) {
            t.on = true;
            unsigned long long a = 20, f = ~0ull, g = 0;
            sscanf(e, "%llu,%llu,%llu", &a, &f, &g);
            t.sh = unsigned(a); t.from = f; t.to = g;
        }
        return t;
    }();
    return t;
}
void jit_trace_block(uint32_t pc0, unsigned done) {
    JitTrace& t = jit_trace();
    uint64_t h = t.h * 0x100000001B3ull ^ pc0 ^ (uint64_t(done) << 32);
    for (int r = 0; r < 32; r++) h = (h ^ ppc_state.gpr[r]) * 0x100000001B3ull;
    h = (h ^ ppc_state.cr) * 0x100000001B3ull;
    h = (h ^ ppc_state.spr[SPR::CTR]) * 0x100000001B3ull;
    h = (h ^ ppc_state.spr[SPR::LR]) * 0x100000001B3ull;
    h = (h ^ ppc_state.spr[SPR::XER]) * 0x100000001B3ull;
    h = (h ^ ppc_state.msr) * 0x100000001B3ull;
    h = (h ^ uint64_t(g_virt_time)) * 0x100000001B3ull;
    t.h = h;
    const uint64_t c = t.c++;
    if (!(c & ((1ull << t.sh) - 1))) {
        // full-state hashes: whole ppc_state, and the first 64 MB of RAM
        uint64_t hs = 0xcbf29ce484222325ull, hm = hs;
        const uint64_t* q = (const uint64_t*)&ppc_state;
        for (size_t k = 0; k < sizeof(ppc_state) / 8; k++) hs = (hs ^ q[k]) * 0x100000001B3ull;
        static const uint64_t* ram = nullptr; static size_t ramw = 0;
        if (!ram) { if (auto* r = mem_ctrl_instance->find_range(0)) { ram = (const uint64_t*)r->mem_ptr;
            ramw = std::min<size_t>(size_t(r->end) + 1, 64u << 20) / 8; } }
        for (size_t k = 0; k < ramw; k++) hm = (hm ^ ram[k]) * 0x100000001B3ull;
        static long long rd_at = -2, rd_chunk = -1;
        if (rd_at == -2) { rd_at = -1; if (const char* e = getenv("DPPC_JIT_RAMDUMP")) sscanf(e, "%lld,%lld", &rd_at, &rd_chunk); }
        if ((long long)c == rd_at) {
            if (rd_chunk < 0) {
                for (size_t ch = 0; ch < ramw / 8192; ch++) { uint64_t x = 0xcbf29ce484222325ull;
                    for (size_t k = 0; k < 8192; k++) x = (x ^ ram[ch * 8192 + k]) * 0x100000001B3ull;
                    fprintf(stderr, "JB RC %zu %016llx\n", ch, (unsigned long long)x); }
            } else {
                const uint32_t* w = (const uint32_t*)ram + rd_chunk * 16384;
                for (size_t k = 0; k < 16384; k += 8)
                    fprintf(stderr, "JB RW %08llx %08x %08x %08x %08x %08x %08x %08x %08x\n",
                        (unsigned long long)(rd_chunk * 65536 + k * 4), w[k], w[k+1], w[k+2], w[k+3], w[k+4], w[k+5], w[k+6], w[k+7]);
            }
        }
        fprintf(stderr, "JT %llu %016llx s=%016llx m=%016llx\n", (unsigned long long)c, (unsigned long long)h,
            (unsigned long long)hs, (unsigned long long)hm);
    }
    if (c >= t.from && c < t.to) {
        fprintf(stderr, "JB %llu pc0=%08x done=%u pc=%08x ef=%x h=%016llx r0-7 %x %x %x %x %x %x %x %x cr=%x ctr=%x lr=%x vt=%llx\n",
            (unsigned long long)c, pc0, done, ppc_state.pc, exec_flags, (unsigned long long)h,
            ppc_state.gpr[0], ppc_state.gpr[1], ppc_state.gpr[2], ppc_state.gpr[3], ppc_state.gpr[4],
            ppc_state.gpr[5], ppc_state.gpr[6], ppc_state.gpr[7], ppc_state.cr,
            ppc_state.spr[SPR::CTR], ppc_state.spr[SPR::LR], (unsigned long long)g_virt_time);
    }
}

} // namespace

void jit_stats_dump() {
    fprintf(stderr, "JITCOV compiled cb0=%llu cb1=%llu cb2=%llu cb3+=%llu | hot k0=%llu k1=%llu k2=%llu k3+=%llu",
        (unsigned long long)g_jit_cbhist[0], (unsigned long long)g_jit_cbhist[1], (unsigned long long)g_jit_cbhist[2],
        (unsigned long long)g_jit_cbhist[3], (unsigned long long)g_jit_hothist[0], (unsigned long long)g_jit_hothist[1],
        (unsigned long long)g_jit_hothist[2], (unsigned long long)g_jit_hothist[3]);
    if (jit_prof_on())
        fprintf(stderr, " | jit_instrs=%llu callbacks=%llu (%.2f%%)", (unsigned long long)g_jit_prof[0],
            (unsigned long long)g_jit_prof[1], g_jit_prof[0] ? 100.0 * g_jit_prof[1] / g_jit_prof[0] : 0.0);
    if (jit_prof_on()) {
        std::vector<std::pair<uint32_t, uint32_t>> v;
        for (uint32_t k = 0; k < (1u << 16); k++) if (g_jit_cbop[k]) { v.push_back({g_jit_cbop[k], k}); g_jit_cbop[k] = 0; }
        std::sort(v.rbegin(), v.rend());
        fprintf(stderr, " | cb ops (primary.xo:count)");
        for (size_t j = 0; j < v.size() && j < 24; j++) fprintf(stderr, " %u.%u:%u", v[j].second >> 10, v[j].second & 0x3FF, v[j].first);
    }
    if (jit_verify_on())
        fprintf(stderr, " | verify compared=%llu static_skip=%llu dyn_abort=%llu mismatches=%llu",
            (unsigned long long)g_jit_vstat[0], (unsigned long long)g_jit_vstat[1],
            (unsigned long long)g_jit_vstat[2], (unsigned long long)g_jit_vstat[3]);
    fprintf(stderr, "\n");
    fprintf(stderr, "JITSTATS compiled=%llu failed=%llu evicted=%llu reused=%llu slots=%zu blocks=%llu insns=%llu bytes=%llu misfit=%llu\n",
        (unsigned long long)g_jit.compiled, (unsigned long long)g_jit.failed,
        (unsigned long long)g_jit.evicted, (unsigned long long)g_jit.reused, g_jit.slots.size(),
        (unsigned long long)g_jit.blocks, (unsigned long long)g_jit.insns, (unsigned long long)g_jit.bytes,
        (unsigned long long)g_jit.misfit);
    if (!g_jit_nolink)
        fprintf(stderr, "JITLINK fills=%llu invalidations=%llu cells=%zu\n", (unsigned long long)g_jit_link_fills,
            (unsigned long long)g_jit_link_invals, g_jit_cells.chunks.size() * JitCells::CHUNK - g_jit_cells.free.size());
    if (g_jit_xs) {
        fprintf(stderr, "JITX jit=%llu int=%llu | jit exits: same_page_branch=%llu cross_page_branch=%llu fall=%llu other=%llu\n",
            (unsigned long long)g_jx_jit, (unsigned long long)g_jx_int, (unsigned long long)g_jx_same,
            (unsigned long long)g_jx_cross, (unsigned long long)g_jx_fall, (unsigned long long)g_jx_other);
        fprintf(stderr, "JITX decodes: collision=%llu new=%llu pgen=%llu raw0=%llu | icbi=%llu inval_all=%llu\n",
            (unsigned long long)g_jx_dec_coll, (unsigned long long)g_jx_dec_new, (unsigned long long)g_jx_dec_pgen,
            (unsigned long long)g_jx_dec_raw, (unsigned long long)g_blk_icbi_count, (unsigned long long)g_blk_inval_all_count);
        g_jx_dec_coll = g_jx_dec_new = g_jx_dec_pgen = g_jx_dec_raw = 0;
        fprintf(stderr, "JITXT gen=%.0fms install=%.0fms\n", g_jx_tgen, g_jx_tinst);
        fprintf(stderr, "JITXI int by hits <100=%llu <1000=%llu <8000=%llu more=%llu instrs=%llu\n", (unsigned long long)g_jx_inth[0],
            (unsigned long long)g_jx_inth[1], (unsigned long long)g_jx_inth[2], (unsigned long long)g_jx_inth[3], (unsigned long long)g_jx_inti);
        g_jx_int = g_jx_same = g_jx_cross = g_jx_fall = g_jx_other = 0;
    }
}
