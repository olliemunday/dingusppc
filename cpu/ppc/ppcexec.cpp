/*
DingusPPC - The Experimental PowerPC Macintosh emulator
Copyright (C) 2018-26 The DingusPPC Development Team
          (See CREDITS.MD for more details)

(You may also contact divingkxt or powermax2286 on Discord)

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

#include <core/timermanager.h>
#include <loguru.hpp>
#include "ppcemu.h"
#include "ppcmmu.h"
#include <devices/memctrl/memctrlbase.h>
#include "ppcdisasm.h"
#include <debugger/symbols.h>

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <cstring>
#include <iostream>
#include <map>
#include <setjmp.h>
#include <stdexcept>
#include <stdio.h>
#include <string>
#include <thread>

#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#endif

#ifdef __APPLE__
    #ifdef USE_CLOCK_GETTIME_NSEC_NP
#include <ctime>
    #else
#include <mach/mach_time.h>
#undef EXC_SYSCALL
static struct mach_timebase_info timebase_info;
static uint64_t
ConvertHostTimeToNanos2(uint64_t host_time)
{
    if (timebase_info.numer == timebase_info.denom)
        return host_time;
    long double answer = host_time;
    answer *= timebase_info.numer;
    answer /= timebase_info.denom;
    return (uint64_t)answer;
}
    #endif
#endif

using namespace std;
using namespace dppc_interpreter;

MemCtrlBase* mem_ctrl_instance = 0;

bool is_601 = false;
bool is_altivec = false;
bool include_601 = false;
PPCPowMode ppc_pow_mode = PPCPowMode::None;
uint32_t ppc_pow_hid0_mask = 0;

// 603/7xx HID0 power-saving mode bits. They are selected in HID0,
// then entered by setting MSR[POW] with mtmsr.
static constexpr uint32_t HID0_DOZE  = 0x00800000;
static constexpr uint32_t HID0_NAP   = 0x00400000;
static constexpr uint32_t HID0_SLEEP = 0x00200000;
static constexpr uint32_t HID0_POWER_SAVE_MASK = HID0_DOZE | HID0_NAP | HID0_SLEEP;

bool is_deterministic = false;

bool power_on = false;
Po_Cause power_off_reason = po_enter_debugger;

const char * get_po_name(Po_Cause reason) {
#define onename(x) case x: return #x;
    switch (reason) {
    onename(po_none)
    onename(po_starting_up)
    onename(po_quit)
    onename(po_quitting)
    onename(po_shut_down)
    onename(po_shutting_down)
    onename(po_restart)
    onename(po_restarting)
    onename(po_disassemble_on)
    onename(po_disassemble_off)
    onename(po_enter_debugger)
    onename(po_entered_debugger)
    onename(po_signal_interrupt)
    onename(po_benchmark_exception)
    onename(po_exec_switch)
    default: return "unknown";
    }
#undef onename
}

void p_set_power_off_reason(const char* file, int line, Po_Cause new_reason) {
    if (new_reason != power_off_reason) {
        power_off_reason = new_reason;
#if 1
        LOG_F(INFO, "power_off_reason changed to %s at \"%s\":%d", get_po_name(new_reason), file, line);
#endif
    }
}

void p_power_off(const char* file, int line, Po_Cause new_reason) {
    power_on = false;
    p_set_power_off_reason(file, line, new_reason);
}

SetPRS ppc_state;
#ifdef LOG_INSTRUCTIONS
uint32_t pcp;
#define ATPCP , &pcp
#define INCPC(amount) do { pc_real += (amount); pcp += (amount); } while(0)
#else
#define ATPCP
#define INCPC(amount) pc_real += (amount)
#endif

uint32_t ppc_next_instruction_address;    // Used for branching, setting up the NIA

unsigned exec_flags; // execution control flags
// exec_timer is raised from two threads: by the realtime timer thread
// when the next timer deadline is reached, and by force_cycle_counter_reload
// whenever the timer queue changes (e.g. an immediate timer added from the
// audio thread's DMA channel), so it must be atomic.
std::atomic<bool> exec_timer;
bool int_pin = false; // interrupt request pin state: true - asserted
bool dec_exception_pending = false;
bool thrm_exception_pending = false;

/* variables related to virtual time */
std::atomic<bool> g_realtime = false;
// --paced: in instruction-timed (non-realtime) mode, guest time a napping
// CPU skips is slept on the host, so an idle guest runs at wall-clock pace.
std::atomic<bool> g_paced = false;
std::atomic<uint64_t> g_nanoseconds_base;
// Fixed-point nanoseconds, with four fractional bits. This provides enough
// precision for the supported CPU clocks and over 36 years before overflow.
using FixedNanoseconds = uint64_t;
static constexpr int VIRT_TIME_FRAC_BITS = 4;
static constexpr FixedNanoseconds FIXED_INSTRUCTION_PERIOD =
    16ULL << VIRT_TIME_FRAC_BITS; // 16ns/instruction (62.5 MHz)
FixedNanoseconds g_virt_time;          // extern in ppcemu.h for branch_folding()
FixedNanoseconds g_instruction_period;
static PPC_CPU_TimingMode g_cpu_timing_mode = PPC_CPU_TimingMode::Fixed;

static constexpr FixedNanoseconds instruction_period_for_frequency(uint64_t core_freq_hz)
{
    return (((uint64_t)NS_PER_SEC << VIRT_TIME_FRAC_BITS) + core_freq_hz / 2) /
        core_freq_hz;
}

void set_cpu_timing_mode(PPC_CPU_TimingMode mode)
{
    g_cpu_timing_mode = mode;
}

/* when true, sleep an idle guest in realtime mode to save host CPU */
std::atomic<bool> g_idle_cpu_save = false;
uint64_t g_rt_idle_ns = 0;   // guest time spent napping (MSR[POW]) in the block executor; bench statistic

/* global variables related to the timebase facility */
uint64_t tbr_wr_timestamp;  // stores vCPU virtual time of the last TBR write
uint64_t rtc_timestamp;     // stores vCPU virtual time of the last RTC write
uint64_t tbr_wr_value;      // last value written to the TBR
uint32_t tbr_freq_ghz;      // TBR/RTC driving frequency in GHz expressed as a
                            // 32 bit fraction less than 1.0 (999.999999 MHz maximum).
uint32_t tbr_freq_shift;    // If 32 bits is not sufficient, then include a shift.
uint64_t tbr_period_ns;     // TBR/RTC period in ns expressed as a 64 bit value
                            // with 32 fractional bits (<1 Hz minimum).
uint64_t dec_wr_timestamp;  // stores vCPU virtual time of the last DEC write
uint32_t dec_wr_value;      // last value written to the DEC register
uint32_t rtc_lo;            // MPC601 RTC lower, counts nanoseconds
uint32_t rtc_hi;            // MPC601 RTC upper, counts seconds

#ifdef CPU_PROFILING

/* global variables for lightweight CPU profiling */
uint64_t num_executed_instrs;
uint64_t num_supervisor_instrs;
uint64_t num_int_loads;
uint64_t num_int_stores;
uint64_t exceptions_processed;
#ifdef CPU_PROFILING_OPS
std::unordered_map<uint32_t, uint64_t> num_opcodes;
#endif

#include "utils/profiler.h"
#include <memory>

class CPUProfile : public BaseProfile {
public:
    CPUProfile() : BaseProfile("PPC_CPU") {}

    void populate_variables(std::vector<ProfileVar>& vars) {
        vars.clear();

        vars.push_back({.name = "Executed Instructions Total",
                        .format = ProfileVarFmt::DEC,
                        .value = num_executed_instrs});

        vars.push_back({.name = "Executed Supervisor Instructions",
                        .format = ProfileVarFmt::DEC,
                        .value = num_supervisor_instrs});

        vars.push_back({.name = "Integer Load Instructions",
                        .format = ProfileVarFmt::DEC,
                        .value = num_int_loads});

        vars.push_back({.name = "Integer Store Instructions",
                        .format = ProfileVarFmt::DEC,
                        .value = num_int_stores});

        vars.push_back({.name = "Exceptions processed",
                        .format = ProfileVarFmt::DEC,
                        .value = exceptions_processed});

        // Generate top N op counts with readable names.
#ifdef CPU_PROFILING_OPS
        PPCDisasmContext ctx;
        ctx.instr_addr = 0;
        ctx.simplified = false;
        std::vector<std::pair<std::string, uint64_t>> op_name_counts;
        for (const auto& pair : num_opcodes) {
            ctx.instr_code = pair.first;
            auto op_name = disassemble_single(&ctx);
            op_name_counts.emplace_back(op_name, pair.second);
        }
        size_t top_ops_size = std::min(op_name_counts.size(), size_t(20));
        std::partial_sort(
            op_name_counts.begin(), op_name_counts.begin() + top_ops_size, op_name_counts.end(),
            [](const auto& a, const auto& b) {
                return b.second < a.second;
            }
        );
        op_name_counts.resize(top_ops_size);
        for (const auto& pair : op_name_counts) {
            vars.push_back({.name = "Instruction " + pair.first,
                            .format = ProfileVarFmt::COUNT,
                            .value = pair.second,
                            .count_total = num_executed_instrs});
        }
#endif
    }

    void reset() {
        num_executed_instrs = 0;
        num_supervisor_instrs = 0;
        num_int_loads = 0;
        num_int_stores = 0;
        exceptions_processed = 0;
#ifdef CPU_PROFILING_OPS
        num_opcodes.clear();
#endif
    }
};

#endif

#ifdef LOG__doprnt
static bool try_doprint = false;
static uint32_t addr_doprint = 0;
static uint32_t addr_putc = 0;
#endif

#ifdef LOG_INSTRUCTIONS
InstructionRec InstructionLog[InstructionLogSize] = {0};
uint64_t InstructionNumber = 0;
#endif

/** Opcode lookup table, indexed by
    primary opcode (bits 0...5) and modifier (bits 21...31). */
static PPCOpcode OpcodeGrabber[64 * 2048];

/** Alternate lookup table when floating point instructions are disabled.
    Floating point instructions are mapped to ppc_fpu_off,
    everything else is the same.*/
static PPCOpcode OpcodeGrabberNoFPU[64 * 2048];


void ppc_msr_did_change(uint32_t old_msr_val, uint32_t new_msr_val, bool set_next_instruction_address) {
    ppc_state.msr = new_msr_val;
    if ((old_msr_val ^ new_msr_val) & MSR::FP) {
        bool newFP = (new_msr_val & MSR::FP) != 0;
        ppc_opcode_grabber = newFP ? OpcodeGrabber : OpcodeGrabberNoFPU;
        jit_link_select();
        //LOG_F(INFO, "changed FP to %s at %08x", newFP ? "yes" : "no", ppc_state.pc);
#if 1
        exec_flags |= EXEF_OPC_DECODER;
        if (set_next_instruction_address) {
            // Even though we're setting an exception flag, we want normal
            // instruction execution to continue.
            ppc_next_instruction_address = ppc_state.pc + 4;
        }
#else
        power_off(po_exec_switch);
#endif
    }
}

void ppc_change_endian(bool newLE) {
#if SUPPORTS_PPC_LITTLE_ENDIAN_MODE
    if (ppc_state.is_LE != newLE) {
        LOG_F(INFO, "changed endian to %s", newLE ? "LE" : "BE");
        ppc_state.is_LE = newLE;
        power_off(po_exec_switch);
    }
#else
    if (newLE) {
        LOG_F(ERROR, "unsupported endian %s", newLE ? "LE" : "BE");
        power_off(po_enter_debugger);
    }
#endif
}

PPCOpcode* ppc_opcode_grabber = OpcodeGrabberNoFPU;

/** Exception helpers. */

void ppc_illegalop(uint32_t opcode) {
    // Zero values are used as sentinels in the TNT ROM and are thus somewhat
    // common, don't log them.
    // Example: ciexit in Old World Open Firmware uses opcode 0.
    if (opcode) {
        PPCDisasmContext ctx;
        ctx.instr_code = opcode;
        ctx.instr_addr = 0;
        ctx.simplified = false;
        auto op_name = disassemble_single(&ctx);
        LOG_F(WARNING, "Illegal opcode exception raised for 0x%08x (decoded as %s). The PC was 0x%08x.", opcode, op_name.c_str(), ppc_state.pc);
    }

    ppc_exception_handler(Except_Type::EXC_PROGRAM, Exc_Cause::ILLEGAL_OP);
}

void ppc_fpu_off(uint32_t opcode) {
    ppc_exception_handler(Except_Type::EXC_NO_FPU, Exc_Cause::FPU_OFF);
}

void ppc_assert_int() {
    int_pin = true;
    if (ppc_state.msr & MSR::EE) {
        VLOG_SCOPE_F(loguru::Verbosity_5, "CPU ExtIntHandler");
        ppc_exception_handler(Except_Type::EXC_EXT_INT, 0);
    } else {
        LOG_F(5, "CPU IRQ ignored!");
    }
}

void ppc_release_int() {
    int_pin = false;
}

/** Opcode decoding functions. */

/* Dispatch using primary and modifier opcode */
void ppc_main_opcode(PPCOpcode *opcodeGrabber, uint32_t opcode)
{
#ifdef CPU_PROFILING
    num_executed_instrs++;
#if defined(CPU_PROFILING_OPS)
    num_opcodes[opcode]++;
#endif
#endif

#ifdef LOG_INSTRUCTIONS
    if (InstructionNumber && !InstructionLog[(InstructionNumber - 1) & (InstructionLogSize - 1)].flags_after) {
        // This happens for all exceptions except EXC_EXT_INT && EXC_DECR
        //LOG_F(ERROR, "previous instruction did not complete");
    }
    InstructionRec * irec = &InstructionLog[InstructionNumber & (InstructionLogSize - 1)];
    irec->cycle = InstructionNumber++;
    irec->addr = ppc_state.pc;
    irec->paddr = pcp;
    irec->ins = opcode;
    irec->msr = ppc_state.msr;
    irec->flags_before = exec_flags | ((uint32_t)exec_timer.load(std::memory_order_relaxed) << 7);
    irec->flags_after = 0;
#endif

#ifdef LOG__doprnt
    if (try_doprint) {
        if (ppc_state.pc == addr_doprint) {
            addr_putc = ppc_state.gpr[5];
            #if 0
                std::string name = get_name(addr_putc);
                printf("\n__doprnt(%s):", name.c_str());
            #endif
        }
        if (ppc_state.pc == addr_putc) {
            printf("%c", ppc_state.gpr[3]);
        }
    }
#endif

    opcodeGrabber[(opcode >> 15 & 0x1F800) | (opcode & 0x7FF)](opcode);

#ifdef LOG_INSTRUCTIONS
    irec->flags_after = exec_flags | ((uint32_t)exec_timer.load(std::memory_order_relaxed) << 7) | 0x80000000;
    irec->msr_after = ppc_state.msr;
#endif
}

static long long cpu_now_ns() {
#if defined(__EMSCRIPTEN__)
    // Direct performance.now() import; avoids the timespec/WASI conversions
    // behind std::chrono. Resolution is ~5 us in a cross-origin-isolated page.
    return (long long)(emscripten_get_now() * 1e6);
#elif defined(__APPLE__)
    #ifdef USE_CLOCK_GETTIME_NSEC_NP
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    #else
    return ConvertHostTimeToNanos2(mach_absolute_time());
    #endif
#else
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::high_resolution_clock::now().time_since_epoch()).count();
#endif
}

#ifdef __EMSCRIPTEN__
// Browser build, realtime mode: every host clock read is a JS call
// (performance.now()), and reading it on every mftb/timer check cost ~20% of
// CPU time. Cache one reading and refresh it only at the interpreter loop's
// clock-poll points (every 32-256 instructions), at the end of each event
// pass and in the sleep loop. Staleness is a few hundred instructions, below
// performance.now()'s own resolution. The single-threaded worker means no
// other thread reads the cache.
static uint64_t g_rt_now_cache = 0;
static bool     g_rt_now_valid = false;
static inline void rt_clock_invalidate() { g_rt_now_valid = false; }
#else
static inline void rt_clock_invalidate() {}
#endif

uint64_t get_virt_time_ns()
{
    if (g_realtime.load(std::memory_order_relaxed)) {
#ifdef __EMSCRIPTEN__
        if (!g_rt_now_valid) {
            g_rt_now_cache = cpu_now_ns() - g_nanoseconds_base.load(std::memory_order_relaxed);
            g_rt_now_valid = true;
        }
        return g_rt_now_cache;
#else
        return cpu_now_ns() - g_nanoseconds_base.load(std::memory_order_relaxed);
#endif
    } else {
        return g_virt_time >> VIRT_TIME_FRAC_BITS;
    }
}

void set_virt_time_ns(uint64_t time_now)
{
    rt_clock_invalidate();
    if (g_realtime.load(std::memory_order_relaxed)) {
        g_nanoseconds_base.store(cpu_now_ns() - time_now, std::memory_order_relaxed);
    } else {
        g_virt_time = time_now << VIRT_TIME_FRAC_BITS;
    }
    uint64_t time_new = get_virt_time_ns();
    if (g_realtime.load(std::memory_order_relaxed) && time_new > time_now) {
        g_nanoseconds_base.fetch_add(2 * (time_new - time_now), std::memory_order_relaxed);
        rt_clock_invalidate();
        time_new = get_virt_time_ns();
    }
    LOG_F(INFO, "time before: %lld  after: %lld  change: %lld", time_now, time_new, time_new - time_now);
}

static constexpr uint64_t TIMER_POLL_INTERVAL_NS = 500'000;

// Idle detection for realtime mode. The guest never halts (no PPC
// equivalent of x86 HLT), so at the desktop it keeps executing its idle
// path forever, burning a whole host core. We cannot simply sleep
// whenever the guest is quiet for a moment: stalling guest execution
// while wall time (and thus every time-based device, timer and driver
// timeout) keeps advancing derails the guest if it is still doing
// critical boot work. The distinguishing signal we use is the guest's
// memory-mapped I/O rate: boot and real work touch devices constantly
// (hundreds of thousands of accesses per second), while a settled idle
// desktop touches them at a steady few thousand per second. The rate is
// low-pass filtered (a burst of accesses an interrupt handler performs
// in a few microseconds would otherwise look like activity), and only
// once the filtered rate has stayed low continuously for
// IDLE_CONFIRM_NS do we throttle.
//
// The first confirmation must be long enough that it cannot be
// satisfied during boot at all; a boot that takes tens of seconds never
// yields that much uninterrupted low-rate time. Once the guest has been
// throttled once it has provably reached its idle state, so afterwards we
// only ever disengage for sustained work (see guest_is_idle).
// The confirm and uptime gates were 15 s each, which delayed throttling
// by ~30 s after the guest actually settled; 6 s / 8 s still skip the
// brief quiet spells a boot can have while engaging noticeably sooner.
static constexpr uint64_t IDLE_RATE_EMA_TAU_NS      = 1000000000ULL;   // 1 s
static constexpr uint64_t IDLE_CONFIRM_RATE         = 30000;           // MMIO accesses per second
static constexpr uint64_t IDLE_CONFIRM_NS           = 6000000000ULL;   // 6 s, first time
static constexpr uint64_t IDLE_DISENGAGE_NS         = 1000000000ULL;   // 1 s of sustained high rate
// Minimum uptime before the throttle may engage at all, so a guest that
// is still in the middle of booting is never throttled; the confirm
// timer guards against throttling during any later settling work.
static constexpr uint64_t IDLE_UPTIME_GUARD_NS      = 8000000000ULL;   // 8 s
// Upper bound for a single throttle sleep. The sleep normally ends at the
// next timer deadline, but is capped here so the guest's periodic timers
// (VBL, decrementer) are never deferred by more than one VBL period; the
// realtime timer thread polls no faster than this while the throttle is
// active for the same reason.
static constexpr uint64_t IDLE_MAX_SLEEP_NS         = 16000000ULL;     // 16 ms
// While the user is interacting, the throttle must not sleep: the guest
// services host input (mouse, keyboard, gamepad) and the MMIO that input
// generates is far below IDLE_CONFIRM_RATE, so without this the throttle
// would never disengage for interaction and the guest would stay
// sluggish. mark_host_input() is called by the event poller for every
// input event; guest_is_idle() refuses to sleep until this long after the
// last one.
static constexpr uint64_t IDLE_HOST_INPUT_WAKE_NS   = 300000000ULL;    // 300 ms
// The detector state is only ever touched by the emulation thread (from
// guest_is_idle and reset_idle_detector), so it needs no synchronization;
// the realtime timer thread only reads g_idle_throttle_active below.
static uint64_t g_idle_last_ns       = 0;
static uint64_t g_idle_last_mmio     = 0;
static uint64_t g_mmio_count_ema     = 0; // converges to rate * IDLE_RATE_EMA_TAU_NS
static uint64_t g_idle_low_ns        = 0; // continuous time with a low filtered rate
static uint64_t g_idle_high_ns       = 0; // continuous time with a high filtered rate
static uint64_t g_idle_boot_start_ns = 0;
static bool     g_idle_engaged       = false;
// Last guest-time an input event was delivered to the guest. Only
// written by the event poller and read by guest_is_idle, both on the
// emulation thread; see IDLE_HOST_INPUT_WAKE_NS.
static uint64_t g_last_host_input_ns = 0;
// True from just before the idle throttle starts its deadline-bounded sleep
// until the end of the servicing burst that follows it. The sleep is exactly
// as long as to the next timer deadline, so the throttle fires the due
// timers itself on wakeup; the realtime timer thread must not raise
// exec_timer while the throttle is active or it races the idle decision
// (guest_is_idle bails on exec_timer) and forces a full-speed slice instead
// of the sleep, and it must not cut the burst short or the guest is starved
// of the execution it needs to service its devices (the throttle then flaps
// between sleep and full-speed catch-up, costing more host CPU than the
// sleep/burst duty cycle alone).
static std::atomic<bool> g_idle_throttle_active = false;

static void reset_idle_detector()
{
    // Called from ppc_cpu_init, i.e. on every boot (including guest
    // restarts): start over with the long first confirmation and a
    // fresh uptime gate so a rebooting guest is never throttled during
    // its boot phase.
    g_idle_last_ns = 0;
    g_idle_last_mmio = 0;
    g_mmio_count_ema = 0;
    g_idle_low_ns = 0;
    g_idle_high_ns = 0;
    g_idle_boot_start_ns = get_virt_time_ns();
    g_idle_engaged = false;
    g_idle_throttle_active.store(false);
}

static bool guest_is_idle()
{
    const uint64_t now_ns = get_virt_time_ns();
    const uint64_t elapsed_ns = now_ns - g_idle_last_ns;
    g_idle_last_ns = now_ns;

    const uint64_t mmio_count = g_mmio_access_count;
    const uint64_t mmio_delta = mmio_count - g_idle_last_mmio;
    g_idle_last_mmio = mmio_count;

    if (elapsed_ns > 0) {
        // Exponential-decay accumulator on the MMIO count. Each window
        // adds its accesses and the total decays by exp(-elapsed/tau);
        // it converges to rate * tau regardless of how often this is
        // called, unlike an additive EMA which tracks the per-window
        // count when windows are much shorter than tau. Rate is then
        // count / tau.
        uint64_t decayed;
        if (elapsed_ns >= IDLE_RATE_EMA_TAU_NS) {
            decayed = 0;
        } else {
            decayed = g_mmio_count_ema * (IDLE_RATE_EMA_TAU_NS - elapsed_ns) / IDLE_RATE_EMA_TAU_NS;
        }
        g_mmio_count_ema = decayed + mmio_delta;

        const uint64_t rate = g_mmio_count_ema * 1000000000ULL / IDLE_RATE_EMA_TAU_NS;
        if (rate < IDLE_CONFIRM_RATE) {
            g_idle_high_ns = 0;
            g_idle_low_ns += elapsed_ns;
        } else {
            g_idle_low_ns = 0;
            g_idle_high_ns += elapsed_ns;
        }
    }

    // The user just interacted: wake up and process the input at full
    // speed instead of in short throttle bursts. The wake window is
    // refreshed by every input event, so it stays disengaged for the
    // whole interaction and re-throttles shortly after the user stops.
    if (now_ns < g_last_host_input_ns + IDLE_HOST_INPUT_WAKE_NS) {
        return false;
    }

    // The guest has real work to do: an exception to take, an interrupt
    // asserted that it cannot take yet (MSR.EE off), or a device that
    // requested immediate processing. Do not sleep in these cases.
    if ((exec_flags & EXEF_EXCEPTION) || int_pin || exec_timer.load(std::memory_order_relaxed)) {
        return false;
    }

    // Never throttle before the guest has had a chance to boot.
    if (now_ns - g_idle_boot_start_ns < IDLE_UPTIME_GUARD_NS) {
        return false;
    }

    // The first throttle only happens after IDLE_CONFIRM_NS of
    // continuous low rate. Afterwards the throttle stays on through
    // brief activity (input, a momentary burst) - the guest services it
    // during the bursts - and only yields to sustained work: once the
    // rate has been high for IDLE_DISENGAGE_NS it runs at full speed
    // until the rate drops again, then throttling resumes immediately.
    // This avoids the flapping where any short spike above the
    // threshold disengages the throttle for seconds at a time, which
    // showed up as the CPU jumping back to 99% at the settled desktop.
    if (g_idle_engaged) {
        return g_idle_high_ns < IDLE_DISENGAGE_NS;
    }

    if (g_idle_low_ns >= IDLE_CONFIRM_NS) {
        g_idle_engaged = true;
        return true;
    }
    return false;
}

// The realtime timer thread waits for the earliest timer deadline it last
// saw. Timers added since (notably the 500 ns DBDMA/ATA steps, which are
// re-armed from inside timer callbacks) can be due much earlier, so the
// interpreter kicks the thread whenever the earliest deadline moved before
// the one it is waiting for. Without this every DMA step waited for the
// next unrelated timer (VBL etc.), making realtime disk I/O ~100x slower.
static std::mutex              g_rt_wait_mtx;
static std::condition_variable g_rt_wait_cv;
static std::atomic<uint32_t>   g_rt_wait_gen{0};
static std::atomic<uint64_t>   g_rt_wait_deadline{UINT64_MAX};

static inline void realtime_timer_kick(uint64_t next_ns)
{
#ifdef __EMSCRIPTEN__
    (void)next_ns; // no timer thread to wake in the browser build
    return;
#endif
    if (next_ns && next_ns < g_rt_wait_deadline.load()) {
        g_rt_wait_deadline.store(next_ns);
        {
            std::lock_guard<std::mutex> lk(g_rt_wait_mtx);
            g_rt_wait_gen.fetch_add(1, std::memory_order_relaxed);
        }
        g_rt_wait_cv.notify_one();
    }
}

// Realtime mode: deadline of a timer due within RT_NEAR_NS, or 0. The
// interpreter loop polls the host clock for it itself every few dozen
// instructions. Relying on the timer thread alone added its wakeup latency
// (a condition-variable wake, often tens of microseconds) to every short
// device delay: chained sequencer steps that take ~4 us took 60-70 us,
// which is right at the AppleMesh driver's Arbitrate timeout and made the
// realtime boot stall at random. CPU thread only.
static uint64_t g_rt_near_deadline = 0;
static constexpr int64_t RT_NEAR_NS = 500000;
static constexpr int RT_POLL_INSTRS = 32;
#ifdef __EMSCRIPTEN__
// Browser build: there is no timer thread (single-threaded worker), so the
// interpreter loop is the only thing that fires realtime timers. It always
// has a deadline to poll for; far deadlines are polled less often because
// each clock read is a JS call.
static constexpr int RT_FAR_POLL_INSTRS = 256;
static int g_rt_poll_reload = RT_POLL_INSTRS;
#endif

static void process_events_real()
{
    exec_timer.store(false);
    uint64_t next_ns = TimerManager::get_instance()->process_timers();
    realtime_timer_kick(next_ns);
#ifdef __EMSCRIPTEN__
    {
        uint64_t now = get_virt_time_ns();
        bool near = next_ns && (int64_t)(next_ns - now) < RT_NEAR_NS;
        g_rt_near_deadline = next_ns ? next_ns : now + TIMER_POLL_INTERVAL_NS;
        g_rt_poll_reload = near ? RT_POLL_INSTRS : RT_FAR_POLL_INSTRS;
    }
#else
    g_rt_near_deadline = (next_ns && (int64_t)(next_ns - get_virt_time_ns()) < RT_NEAR_NS) ? next_ns : 0;
#endif
    if (g_idle_cpu_save.load(std::memory_order_relaxed)) {
        if (guest_is_idle()) {
            // The guest is idling: sleep until the next scheduled event
            // instead of executing its idle path. Guest time is wall-clock
            // based in realtime mode, so the sleep advances guest time and
            // the guest's timers (VBL, decrementer, ...) keep firing on
            // schedule. We still run a short burst afterwards so the guest
            // services those interrupts and keeps its devices polled.
            // Only sleep if a timer is actually pending; otherwise the
            // guest has no interrupt to wake it and the host must keep
            // executing.
            if (next_ns != 0) {
                // The burst must be long enough for the guest to fully
                // service its pending interrupts (VBL, DEC, device polls)
                // and return to its idle loop. Shorter bursts (1-4 ms)
                // starve that servicing: guest time keeps advancing while
                // the guest executes too little, so it ends up stuck in a
                // machine-check storm at the external-interrupt vector.
                // 6 ms per 16 ms window keeps Mac OS X DP3 healthy at ~7%
                // host CPU.
                uint64_t time_now = get_virt_time_ns();
                int64_t slice_ns = next_ns - time_now;
                const int64_t sleep_ns = std::min((int64_t)IDLE_MAX_SLEEP_NS, slice_ns);
                g_idle_throttle_active.store(true, std::memory_order_relaxed);
                if (sleep_ns > 0)
                    std::this_thread::sleep_for(std::chrono::nanoseconds(sleep_ns));
                rt_clock_invalidate();
                return;
            }
        }
    }
    g_idle_throttle_active.store(false, std::memory_order_relaxed);
}

#ifdef __EMSCRIPTEN__
// Realtime mode, guest napping (MSR[POW]): block the worker until the next
// timer deadline instead of spinning on the clock. workerApi.sleep uses
// Atomics.wait, returns early on host input and runs Infinite Mac's
// periodic tasks. Guest time is the host clock, so nothing is skipped.
static void rt_idle_nap()
{
    rt_clock_invalidate();
    const uint64_t now = get_virt_time_ns();
    const uint64_t dl  = g_rt_near_deadline;
    if (!dl || dl <= now)
        return;
    const uint64_t ns = std::min<uint64_t>(dl - now, 8000000ULL);
    if (ns < 200000ULL)   // short gaps: keep polling
        return;
    EM_ASM({ workerApi.sleep($0); }, (double)ns / 1e9);
    rt_clock_invalidate();
}
#endif

#ifdef __EMSCRIPTEN__
// Adaptive realtime clock polling (block executor). Each clock read is a JS
// call (performance.now), and fixed 32/256-instruction polling spent ~12% of
// CPU on it. Instead, estimate the guest instruction rate and schedule the
// next poll at half the time remaining to the next timer deadline, capped
// at RT_POLL_MAX_NS so the cached clock (mftb, timer reads) stays fresh.
static constexpr uint64_t RT_POLL_MAX_NS = 50000;   // 50 us
static uint64_t g_rt_last_poll_ns;
static int      g_rt_last_reload = RT_POLL_INSTRS;
static uint64_t g_rt_rate = 64 << 10;               // instrs per us, 10-bit fraction

static int rt_adaptive_poll(int countdown)
{
    rt_clock_invalidate();
    uint64_t now = get_virt_time_ns();
    // instructions executed since the previous poll (countdown <= 0 here)
    const uint64_t executed = (uint64_t)(g_rt_last_reload - countdown);
    const uint64_t elapsed  = now - g_rt_last_poll_ns;
    if (elapsed >= 2000 && elapsed < 10000000) {
        const uint64_t r = (executed << 10) * 1000 / elapsed;
        g_rt_rate = (g_rt_rate * 3 + r) >> 2;   // EMA; idle sleeps only lower it (safe)
        g_rt_rate = std::clamp<uint64_t>(g_rt_rate, 4 << 10, 1000 << 10);
    }
    if (now >= g_rt_near_deadline) {
        process_events_real();
        now = get_virt_time_ns();
    }
    g_rt_last_poll_ns = now;
    uint64_t wait_ns = g_rt_near_deadline > now ? (g_rt_near_deadline - now) / 2 : 0;
    wait_ns = std::min(wait_ns, RT_POLL_MAX_NS);
    int64_t reload = (int64_t)((wait_ns * g_rt_rate / 1000) >> 10);
    reload = std::max<int64_t>(reload, RT_POLL_INSTRS);
    g_rt_last_reload = (int)reload;
    return (int)reload;
}
#endif

static uint64_t process_events()
{
    exec_timer.store(false);
    uint64_t next_ns = TimerManager::get_instance()->process_timers();
    return (
        (
            next_ns ?
                next_ns
            :
                get_virt_time_ns() + TIMER_POLL_INTERVAL_NS
        ) << VIRT_TIME_FRAC_BITS
    );
}

static void force_cycle_counter_reload()
{
    // Tell the interpreter loop to reload the cycle counter. While the idle
    // throttle is in its sleep/burst cycle the burst must run to its budget
    // (that servicing is why the guest is awake at all), so do not cut it
    // short with an early wakeup: process_events runs at the end of the
    // burst and picks the new timer up anyway.
    if (!g_idle_throttle_active.load(std::memory_order_relaxed))
        exec_timer.store(true);
}

uint64_t increment_instruction_period()
{
    uint64_t time_now = get_virt_time_ns();
    g_instruction_period += 1;
    set_virt_time_ns(time_now);
    power_off(po_exec_switch);
    return g_instruction_period;
}

uint64_t decrement_instruction_period()
{
    uint64_t time_now = get_virt_time_ns();
    g_instruction_period = (g_instruction_period < 2) ? 1 : g_instruction_period - 1;
    set_virt_time_ns(time_now);
    power_off(po_exec_switch);
    return g_instruction_period;
}

uint64_t get_instruction_period()
{
    return g_instruction_period;
}

// In realtime mode the interpreter loop must not poll the clock: guest
// time follows the host clock, so a timer's guest-time deadline is a
// fixed wall-clock instant. A dedicated thread sleeps until that instant
// and then raises exec_timer, waking the interpreter to process the due
// timers. The thread only runs while realtime mode is enabled and is
// stopped (joined) when realtime mode is turned off or the emulator shuts
// down; it never touches guest state itself.
static std::thread g_realtime_timer_thread;
static std::atomic<bool> g_realtime_timer_stop = true;

static void realtime_timer_thread_fn()
{
    TimerManager* timer_manager = TimerManager::get_instance();
    while (!g_realtime_timer_stop.load(std::memory_order_relaxed)) {
        if (!g_realtime.load(std::memory_order_relaxed)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }
        if (g_idle_throttle_active.load(std::memory_order_relaxed)) {
            // The idle throttle is in its sleep/burst cycle and fires the
            // due timers itself (the sleep is bounded by the next timer
            // deadline, the burst by its 6 ms budget); raising exec_timer
            // here would race its idle decision and force full-speed
            // slices. The throttle wakes at least every IDLE_MAX_SLEEP_NS,
            // so poll no faster than that instead of adding a wakeup storm
            // on top of the throttled cycle.
            std::this_thread::sleep_for(std::chrono::nanoseconds(IDLE_MAX_SLEEP_NS));
            continue;
        }
        const uint32_t gen = g_rt_wait_gen.load(std::memory_order_relaxed);
        const uint64_t deadline_ns = timer_manager->get_next_timeout_ns();
        g_rt_wait_deadline.store(deadline_ns ? deadline_ns : UINT64_MAX);
        // An earlier timer added between the queue read and the store above
        // was compared by realtime_timer_kick against the previous (stale)
        // deadline and may not have kicked us; re-check before waiting.
        if (timer_manager->get_next_timeout_ns() != deadline_ns)
            continue;
        if (deadline_ns == 0) {
            // No timer pending: nothing to schedule, the interpreter loop
            // keeps executing on its own instruction-count budget.
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }
        // Timer deadlines are expressed in guest time; in realtime mode
        // guest time is the host clock minus the base, so the wall-clock
        // instant to wake up at is the deadline plus the base.
        const uint64_t target_wall_ns = deadline_ns + g_nanoseconds_base.load(std::memory_order_relaxed);
        const uint64_t now_ns = cpu_now_ns();
        if (target_wall_ns > now_ns + 50000) {
            // Wait, but wake early if an earlier timer shows up; then
            // re-evaluate the deadline from the top.
            // Either way the loop re-evaluates: a timeout leaves us within
            // 20 us of the deadline, which the spin below finishes.
            std::unique_lock<std::mutex> lk(g_rt_wait_mtx);
            g_rt_wait_cv.wait_for(lk, std::chrono::nanoseconds(target_wall_ns - now_ns - 20000),
                [gen] { return g_rt_wait_gen.load(std::memory_order_relaxed) != gen ||
                               g_realtime_timer_stop.load(std::memory_order_relaxed); });
            continue;
        } else if (target_wall_ns > now_ns) {
            // Too short for a reliable host sleep: spin.
            while (cpu_now_ns() < target_wall_ns &&
                   g_rt_wait_gen.load(std::memory_order_relaxed) == gen)
                std::this_thread::yield();
            if (g_rt_wait_gen.load(std::memory_order_relaxed) != gen)
                continue;
        } else if (exec_timer.load(std::memory_order_relaxed)) {
            // The interpreter is already about to process events; do not
            // stampede it with an immediate wakeup. Wait for it to consume
            // the request and then re-evaluate: the next deadline may be
            // only microseconds away. (A blind 100 us sleep here delayed
            // such timers by ~100 us - e.g. the Cuda SR ack 61 us after a
            // packet arrived after the 13 us TREQ assertion, and the ROM
            // took its collision path and hung reading zeros at FFF84270.)
            const uint64_t give_up_ns = now_ns + 100000;
            while (exec_timer.load(std::memory_order_relaxed) &&
                   cpu_now_ns() < give_up_ns &&
                   !g_realtime_timer_stop.load(std::memory_order_relaxed))
                std::this_thread::yield();
            if (!exec_timer.load(std::memory_order_relaxed))
                continue;
        }
        exec_timer.store(true, std::memory_order_relaxed);
    }
}

void start_realtime_timer_thread()
{
#ifdef __EMSCRIPTEN__
    return; // single-threaded browser build: the interpreter polls instead
#endif
    if (!g_realtime_timer_stop.exchange(false)) {
        return; // already running
    }
    g_realtime_timer_thread = std::thread(realtime_timer_thread_fn);
}

void stop_realtime_timer_thread()
{
    if (g_realtime_timer_stop.exchange(true)) {
        return; // already stopped
    }
    {
        std::lock_guard<std::mutex> lk(g_rt_wait_mtx);
        g_rt_wait_gen.fetch_add(1, std::memory_order_relaxed);
    }
    g_rt_wait_cv.notify_one();
    if (g_realtime_timer_thread.joinable()) {
        g_realtime_timer_thread.join();
    }
}

bool toggle_g_realtime()
{
    uint64_t time_now = get_virt_time_ns();
    g_realtime.store(!g_realtime.load(std::memory_order_relaxed));
    set_virt_time_ns(time_now);
    power_off(po_exec_switch);
    if (g_realtime.load(std::memory_order_relaxed)) {
        start_realtime_timer_thread();
    } else {
        stop_realtime_timer_thread();
    }
    return g_realtime.load(std::memory_order_relaxed);
}

void set_g_idle_cpu_save(bool enabled)
{
    g_idle_cpu_save.store(enabled);
}

void mark_host_input()
{
    // Called by the host event poller (emulation thread) for every mouse,
    // keyboard and gamepad event delivered to the guest; guest_is_idle
    // uses this to keep the throttle awake while the user interacts.
    // Recorded in guest time (get_virt_time_ns) so guest_is_idle can
    // compare it against its already-computed now_ns without a second
    // clock read; guest time only differs from the wall clock by the
    // constant g_nanoseconds_base in realtime mode.
    g_last_host_input_ns = get_virt_time_ns();
}

typedef enum {
    main,
    until,
    debug,
} ppc_exec_type_t;

typedef enum {
    virt,
    real,
} ppc_time_type_t;

uint64_t g_sleep_skipped_ns = 0; // guest time skipped while the CPU napped

// Paced mode: sleep the host for the guest time a nap skips. Naps are often
// far shorter than a reliable host sleep (500 ns DMA steps), so the skipped
// time accumulates as debt and is slept off once it reaches PACE_MIN_SLEEP_NS;
// oversleeping is credited against later naps. Busy guest work never adds
// debt, so the guest gets ahead of the wall clock by however much faster than
// the instruction-timing model the host executes, which is the point.
static int64_t g_pace_debt_ns = 0;
static constexpr int64_t PACE_MIN_SLEEP_NS = 1000000;   // 1 ms
// Naps never span more than the 11 ms host event poll timer, so this cap only
// bounds pathological cases (no timers armed at all).
static constexpr int64_t PACE_MAX_SLEEP_NS = 100000000;
static constexpr int64_t PACE_MAX_CREDIT_NS = 2000000;

static void pace_nap(uint64_t skipped_ns)
{
    g_pace_debt_ns += (int64_t)std::min<uint64_t>(skipped_ns, 1000000000ULL);
    if (g_pace_debt_ns < PACE_MIN_SLEEP_NS)
        return;
    const int64_t want = std::min(g_pace_debt_ns, PACE_MAX_SLEEP_NS);
#ifdef __EMSCRIPTEN__
    // Single-threaded worker: sleep_for would busy-wait. Block in
    // Atomics.wait through the worker API instead; it also returns early
    // on host input and runs Infinite Mac's periodic tasks.
    const double t0 = emscripten_get_now();
    EM_ASM({ workerApi.sleep($0); }, (double)want / 1e9);
    const int64_t slept = (int64_t)((emscripten_get_now() - t0) * 1e6);
#else
    const auto t0 = std::chrono::steady_clock::now();
    std::this_thread::sleep_for(std::chrono::nanoseconds(want));
    const int64_t slept = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - t0).count();
#endif
    // Debt beyond the cap is dropped rather than carried.
    g_pace_debt_ns = std::max(std::min(g_pace_debt_ns, PACE_MAX_SLEEP_NS) - slept,
                              -PACE_MAX_CREDIT_NS);
}

// inner interpreter loop
template <ppc_exec_type_t exec_type, endian_switch endian, ppc_time_type_t time_type>
static
// Under Emscripten, inlining this into ppc_exec() (which calls setjmp)
// produces very slow code, so keep it out of line there.
#ifdef __EMSCRIPTEN__
__attribute__((noinline))
#endif
void ppc_exec_inner(uint32_t start_addr, uint32_t size)
{
    struct EmptyDummy {};
    std::conditional_t<time_type == virt, FixedNanoseconds, EmptyDummy> event_deadline;
    std::conditional_t<time_type == virt, FixedNanoseconds, EmptyDummy> instruction_period;

    if constexpr (time_type == virt) {
        event_deadline = 0;
        instruction_period = g_instruction_period;
    }
    uint32_t eb_start, eb_end = 0;
    uint32_t opcode;
    PPCOpcode* opcode_grabber = ppc_opcode_grabber;
    [[maybe_unused]] int rt_poll_countdown = RT_POLL_INSTRS;
    uint8_t* pc_real;

    while (power_on) {
        if constexpr (exec_type == debug)
            if (ppc_state.pc >= start_addr && ppc_state.pc < start_addr + size)
                break;

        if (ppc_state.pc >= eb_end) {
            // define boundaries of the next execution block
            // max execution block length = one memory page
            eb_start = ppc_state.pc;
            eb_end = (eb_start & PPC_PAGE_MASK) + PPC_PAGE_SIZE - 1;
            exec_flags = 0;
            pc_real    = mmu_translate_imem(eb_start ATPCP); // &pcp
        }

        opcode = ppc_read_instruction(pc_real);
        ppc_main_opcode(opcode_grabber, opcode);
        // In realtime mode guest time is the wall clock, so there is no
        // per-instruction time to advance; the instruction budget only
        // bounds the idle burst so a fast host cannot over-run it. The
        // burst is never cut short because neither exec_timer writer (the
        // realtime timer thread and force_cycle_counter_reload) raises it
        // while the throttle is active; the throttle fires due timers
        // itself on wakeup. In non-realtime mode the throttle is never
        // active, so this single condition reduces to plain exec_timer
        // handling and avoids an atomic load and branch on every
        // instruction.
        if constexpr (time_type == virt) {
            g_virt_time += instruction_period;
            if (g_virt_time >= event_deadline || exec_timer.load(std::memory_order_relaxed)) [[unlikely]] {
                event_deadline = process_events();
                instruction_period = g_instruction_period;
            }
        }
        if constexpr (time_type == real) {
            if (exec_timer.load(std::memory_order_relaxed)) [[unlikely]] {
                process_events_real();
            } else if (g_rt_near_deadline) [[unlikely]] {
                if (--rt_poll_countdown <= 0) {
#ifdef __EMSCRIPTEN__
                    rt_poll_countdown = g_rt_poll_reload;
#else
                    rt_poll_countdown = RT_POLL_INSTRS;
#endif
                    rt_clock_invalidate();
                    if (get_virt_time_ns() >= g_rt_near_deadline)
                        process_events_real();
                }
            }
        }

        if (exec_flags) {
            if ((exec_flags & EXEF_SLEEP) && !(exec_flags & EXEF_EXCEPTION)) [[unlikely]] {
                while (power_on && (exec_flags & EXEF_SLEEP)) {
                    if constexpr (time_type == virt) {
                        event_deadline = process_events();
                        instruction_period = g_instruction_period;
                    }
                    if constexpr (time_type == real) {
                        rt_clock_invalidate();
                        process_events_real();
                    }
                    if (!(exec_flags & EXEF_SLEEP)) {
                        break;
                    }
#ifdef __EMSCRIPTEN__
                    if constexpr (time_type == real)
                        rt_idle_nap();
#endif
                    if constexpr (time_type == virt) {
                        if (event_deadline > g_virt_time) {
                            g_sleep_skipped_ns += event_deadline - g_virt_time;
                            if (g_paced.load(std::memory_order_relaxed))
                                pace_nap((event_deadline - g_virt_time) >> VIRT_TIME_FRAC_BITS);
                            g_virt_time = event_deadline;
                        } else {
                            g_virt_time += instruction_period;
                        }
                    }
                }
            }
            if (exec_flags & EXEF_OPC_DECODER) [[unlikely]] {
                opcode_grabber = ppc_opcode_grabber;
            }
            // define next execution block
            eb_start = ppc_next_instruction_address;
            if (!(exec_flags & EXEF_RFI) &&
                (eb_start & PPC_PAGE_MASK) == (eb_end & PPC_PAGE_MASK)) {
                if constexpr (endian == big_end)
                    INCPC((int)eb_start - (int)ppc_state.pc);
                else
                    pc_real = mmu_translate_imem(eb_start ATPCP); // &pcp
            } else {
                eb_end = (eb_start & PPC_PAGE_MASK) + PPC_PAGE_SIZE - 1;
                pc_real = mmu_translate_imem(eb_start ATPCP); // &pcp
            }
            ppc_state.pc = eb_start;
            exec_flags = 0;
        } else [[likely]] {
            ppc_state.pc += 4;
            if constexpr (endian == big_end)
                INCPC(4);
            else
                pc_real = mmu_translate_imem(ppc_state.pc ATPCP); // &pcp
        }

        if constexpr (exec_type == until)
            if (ppc_state.pc == start_addr)
                break;
    }
}

/** Execute PPC code as long as power is on. */

// inner interpreter loop
template void ppc_exec_inner<main, big_end   , virt>(uint32_t start_addr, uint32_t size);
template void ppc_exec_inner<main, big_end   , real>(uint32_t start_addr, uint32_t size);
template void ppc_exec_inner<main, little_end, virt>(uint32_t start_addr, uint32_t size);
template void ppc_exec_inner<main, little_end, real>(uint32_t start_addr, uint32_t size);

// ---------------------------------------------------------------------------
// Pre-decoded block interpreter (big-endian, main loop only).
//
// A block is a run of up to BLK_MAX instructions inside one page, ending
// after the first branch-class instruction (primary opcodes 16-19, which
// include sc, rfi and isync) or icbi. Each entry holds the byte-swapped
// opcode and its handler, so the per-instruction work is one indirect call
// and an exec_flags test; guest time and timer events are accounted once
// per block. Blocks are keyed by host address (= physical location) and
// FPU state, validated by the first instruction word and a global
// generation that icbi / HID0[ICFI] bump. Software must issue icbi after
// writing code (the G4 does not keep its I-cache coherent), which is what
// keeps blocks fresh. DPPC_NO_BLOCKS=1 selects the plain loop.
// ---------------------------------------------------------------------------
// Per-physical-page generations (hashed to 64K pages); icbi bumps one,
// HID0[ICFI] bumps all.
uint32_t g_blk_pg_gen[1u << 16];
// State shared with JIT-compiled regions (ppcjit.inc), which do the
// dispatcher's per-block work themselves on internal block transitions:
// set whenever a page generation changes (cleared before entering a region),
// and the dispatcher's event deadline / instruction period / poll countdown.
uint32_t g_jit_stale;
static uint64_t g_blk_event_deadline, g_blk_instr_period;
static int g_blk_rt_countdown;
// Region links (ppcjit.inc): an exit of a compiled region caches the region
// it last led to in a cell {target pc, host address, table slot, epoch} and
// tail-calls it while the cell's epoch equals g_jit_link_epoch. A link stands
// for what the dispatcher would find again: the same instruction translation
// (ITLB), unchanged code (icbi generations) and the same compiled region in
// that slot. There is one epoch per ITLB mode and MSR[FP] state, selected
// when either changes; everything that drops ITLB entries, bumps a page
// generation or reuses a JIT slot gives all of them new values.
uint32_t g_jit_link_epoch;
uint32_t* g_jit_link_cell;          // exit that just missed, for the dispatcher to fill
uint64_t g_jit_link_invals;
static uint32_t g_link_epochs[8], g_link_ctr;
extern uint8_t CurITLBMode;
void (*g_jit_link_wrap)();          // epoch counter wrapped: clear every cell
void jit_link_select() {
    g_jit_link_epoch = g_link_epochs[(CurITLBMode & 3) | (ppc_opcode_grabber == OpcodeGrabber ? 4 : 0)];
}
void jit_link_invalidate() {
    g_jit_link_invals++;
    if (g_link_ctr > 0xFFFFFF00u) { g_link_ctr = 0; if (g_jit_link_wrap) g_jit_link_wrap(); }
    for (auto& e : g_link_epochs) e = ++g_link_ctr;
    jit_link_select();
}
// Pages (same hash as g_blk_pg_gen) that had a block decoded since their
// generation last changed. An icbi on any other page has nothing to
// invalidate: no block, region or link carries the current generation.
// (Loading code issues one icbi per cache line, millions during a boot.)
static uint8_t g_blk_pg_used[1u << 16];
uint64_t g_blk_inval_all_count;
void blk_invalidate_all() {
    g_blk_inval_all_count++;
    g_jit_stale = 1;
    jit_link_invalidate();
    std::memset(g_blk_pg_used, 0, sizeof g_blk_pg_used);
    for (auto& g : g_blk_pg_gen)
        g++;
}
uint64_t g_blk_icbi_count;
void blk_invalidate_ea(uint32_t ea) {
    g_blk_icbi_count++;
    uint32_t pa;
    const TLBEntry& te = pCurDTLB1[(ea >> PPC_PAGE_SIZE_BITS) & (PPC_TLB1_SIZE - 1)];
    if (te.tag == (ea & PPC_PAGE_MASK))
        pa = te.phys_tag;
    else if (!mmu_translate_dbg(ea, pa)) {
        blk_invalidate_all();
        return;
    }
    const uint32_t pi = (pa >> 12) & 0xFFFF;
    if (!g_blk_pg_used[pi])
        return;
    g_blk_pg_used[pi] = 0;
    g_jit_stale = 1;
    jit_link_invalidate();
    g_blk_pg_gen[pi]++;
}

extern TLBEntry* pCurITLB1;   // ppcmmu.cpp
namespace {
constexpr unsigned BLK_MAX  = 32;
constexpr unsigned BLK_BITS = 16;
// k selects an inline implementation of a hot instruction (0 = call fn);
// d/a/b are pre-extracted register fields (meaning depends on k).
struct BlkEntry { PPCOpcode fn; uint32_t op; uint8_t k, d, a, b; };
enum : uint8_t {
    K_CALL = 0, K_LI, K_ADDI, K_LIS, K_ADDIS, K_ORI, K_ORIS, K_RLWINM,
    K_CMPI, K_CMPLI, K_CMP, K_CMPL, K_OR, K_ADD,
    K_LWZ, K_LBZ, K_LHZ, K_STW, K_STB, K_STH, K_BC,
    // JIT-only kinds (agent B): no inline case in the block interpreter, which
    // reaches them through `default:` (fn called with the unmodified opcode).
    K_JB, K_JBCL, K_JBCLR, K_JBCCTR, K_JSPR, K_JCR, K_JALU, K_JLOAD, K_JSTORE, K_JFP,
    K_JNOP, K_JVEC,
    K_JLIGHT,   // handler called without flushing the register cache (FP arithmetic, mftb)
    K_JATOM,    // lwarx / stwcx.
};
struct Blk {
    uintptr_t tag;
    uint32_t  pgen;
    uint32_t  raw0;   // first instruction word as stored in memory
    uint32_t  n;
    uint32_t  hits;   // executions since decode (JIT trigger)
    uint32_t  jit;    // table index of compiled code, 0 = none
    uint32_t  jit_k;  // JIT slot bookkeeping index
    int32_t   jit_off;  // this block's byte offset from the region's first block
    uint32_t  jit_ent;  // and its member index there (0 = it is the first block)
    uint32_t  hle;    // HLE_LOOP_*: head of a guest loop that hle_loop_run() runs natively
    uint64_t  jh;     // hash of the decoded contents (JIT cache key)
    BlkEntry  e[BLK_MAX];
};
Blk* g_blk_table;
// Block tags: host address of the first instruction, plus in the low bits
// which opcode table the block was decoded with -- but only for blocks that
// contain floating-point instructions (the tables differ only there:
// ppc_fpu_off when MSR[FP] is clear). Other blocks are tagged 0 and serve
// both states, so most code is stored (and compiled) once instead of twice.
constexpr uintptr_t BLK_FP_ON = 1, BLK_FP_OFF = 2;
inline uintptr_t blk_fp_cur() { return ppc_opcode_grabber == OpcodeGrabber ? BLK_FP_ON : BLK_FP_OFF; }
// does the block tagged `tag` serve host address `key` in FP state `cur`?
inline bool blk_tag_match(uintptr_t tag, uintptr_t key, uintptr_t cur) { return !((tag ^ key) & ~cur); }
inline uint32_t blk_index(uintptr_t key) {
    return ((key >> 2) ^ (key >> (2 + BLK_BITS))) & ((1u << BLK_BITS) - 1);
}
}
#ifdef BLK_STATS
static uint64_t st_blocks, st_instrs, st_decodes;
void blk_stats_dump() {
    fprintf(stderr, "BLKSTATS blocks=%llu instrs=%llu avg=%.2f decodes=%llu (%.3f%%) icbi=%llu\n",
        (unsigned long long)st_blocks, (unsigned long long)st_instrs, st_blocks ? (double)st_instrs / st_blocks : 0.0,
        (unsigned long long)st_decodes, st_blocks ? 100.0 * st_decodes / st_blocks : 0.0, (unsigned long long)g_blk_icbi_count);
}
#define BLK_STAT(x) x
#else
#define BLK_STAT(x)
void blk_stats_dump() {}
#endif

// Blocks end at unconditional control transfers; conditional branches
// leave the block dynamically (exec_flags) only when taken.
static inline bool blk_terminator(uint32_t op) {
    const uint32_t prim = op >> 26;
    const uint32_t xo   = (op >> 1) & 0x3FF;
    const bool bo_always = ((op >> 21) & 0x14) == 0x14;
    switch (prim) {
    case 17: case 18: return true;                       // sc, b
    case 16: return bo_always;                           // bc always
    case 19: return xo == 50 || xo == 150 ||             // rfi, isync
                    ((xo == 16 || xo == 528) && bo_always); // bclr/bcctr always
    case 31: return xo == 982;                           // icbi
    default: return false;
    }
}

extern bool disable_branch_folding; // ppcopcodes.cpp

// Inline hot instructions in the block executor. Measured: +15% in wasm
// (call_indirect is expensive there) but -8% natively on Apple M4, where
// the extra switch dispatch costs more than the predicted indirect call.
#ifndef BLK_INLINE
#  ifdef __EMSCRIPTEN__
#    define BLK_INLINE 1
#  else
#    define BLK_INLINE 0
#  endif
#endif

static inline uint32_t blk_rot_mask(unsigned mb, unsigned me) {
    uint32_t m1 = 0xFFFFFFFFUL >> mb;
    uint32_t m2 = uint32_t(0xFFFFFFFFUL << (31 - me));
    return (mb <= me) ? m2 & m1 : m1 | m2;
}

// JIT-only classification (wasm JIT, ppcjit.inc): returns a K_J* kind when
// the opcode table maps the instruction to the exact standard handler the
// JIT emitter replicates, else K_CALL. The entry's op is left untouched.
static uint8_t blk_classify_ext(const BlkEntry& x) {
    const uint32_t op = x.op;
    const bool rc = op & 1;
    const uint32_t xo = (op >> 1) & 0x3FF;
    const unsigned rd = (op >> 21) & 31, ra = (op >> 16) & 31;
    const bool upd_ld = ra && ra != rd;   // valid update-form load
    PPCOpcode e = nullptr;
    uint8_t k = K_CALL;
    switch (op >> 26) {
    case 7:  e = ppc_mulli; k = K_JALU; break;
    case 8:  e = ppc_subfic; k = K_JALU; break;
    case 12: e = ppc_addic<RC0>; k = K_JALU; break;
    case 13: e = ppc_addic<RC1>; k = K_JALU; break;
    case 20: e = ppc_rlwimi; k = K_JALU; break;
    case 21: e = ppc_rlwinm; k = K_JALU; break;   // Rc=1 (Rc=0 is K_RLWINM)
    case 23: e = ppc_rlwnm; k = K_JALU; break;
    case 26: e = ppc_xori<SHFT0>; k = K_JALU; break;
    case 27: e = ppc_xori<SHFT1>; k = K_JALU; break;
    case 28: e = ppc_andirc<SHFT0>; k = K_JALU; break;
    case 29: e = ppc_andirc<SHFT1>; k = K_JALU; break;
    case 16: if ((op & 3) == 1) { e = ppc_bc<LK1, AA0>; k = K_JBCL; } break;
    case 18: if (!(op & 2)) { e = rc ? PPCOpcode(ppc_b<LK1, AA0>) : PPCOpcode(ppc_b<LK0, AA0>); k = K_JB; } break;
    case 33: if (upd_ld) { e = ppc_lzu<uint32_t>; k = K_JLOAD; } break;
    case 35: if (upd_ld) { e = ppc_lzu<uint8_t>; k = K_JLOAD; } break;
    case 41: if (upd_ld) { e = ppc_lzu<uint16_t>; k = K_JLOAD; } break;
    case 42: e = ppc_lha; k = K_JLOAD; break;
    case 43: if (upd_ld) { e = ppc_lhau; k = K_JLOAD; } break;
    case 37: if (ra) { e = ppc_stu<uint32_t>; k = K_JSTORE; } break;
    case 39: if (ra) { e = ppc_stu<uint8_t>; k = K_JSTORE; } break;
    case 45: if (ra) { e = ppc_stu<uint16_t>; k = K_JSTORE; } break;
    case 46: e = ppc_lmw; k = K_JLOAD; break;
    case 47: e = ppc_stmw; k = K_JSTORE; break;
    case 48: e = ppc_lfs; k = K_JFP; break;
    case 50: e = ppc_lfd; k = K_JFP; break;
    case 52: e = ppc_stfs; k = K_JFP; break;
    case 54: e = ppc_stfd; k = K_JFP; break;
    case 63:
        if (!rc) switch (xo) {
        case 72:  e = ppc_fmr<RC0>; k = K_JFP; break;
        case 264: e = ppc_fabs<RC0>; k = K_JFP; break;
        case 40:  e = ppc_fneg<RC0>; k = K_JFP; break;
        case 136: e = ppc_fnabs<RC0>; k = K_JFP; break;
        }
        break;
#ifdef DPPC_ALTIVEC
    case 4:
        k = K_JVEC;
        if (op & 0x20) switch (op & 0x3F) {
        case 32: e = altivec_vmhaddshs; break;
        case 34: e = altivec_vmladduhm; break;
        case 42: e = altivec_vsel; break;
        case 43: e = altivec_vperm; break;
        case 44: e = altivec_vsldoi; break;
        }
        else switch (op & 0x7FF) {
        case 0:    e = altivec_vaddubm; break;
        case 64:   e = altivec_vadduhm; break;
        case 128:  e = altivec_vadduwm; break;
        case 1024: e = altivec_vsububm; break;
        case 1088: e = altivec_vsubuhm; break;
        case 1152: e = altivec_vsubuwm; break;
        case 2:    e = altivec_vmaxub; break;
        case 66:   e = altivec_vmaxuh; break;
        case 130:  e = altivec_vmaxuw; break;
        case 258:  e = altivec_vmaxsb; break;
        case 322:  e = altivec_vmaxsh; break;
        case 386:  e = altivec_vmaxsw; break;
        case 514:  e = altivec_vminub; break;
        case 578:  e = altivec_vminuh; break;
        case 642:  e = altivec_vminuw; break;
        case 770:  e = altivec_vminsb; break;
        case 834:  e = altivec_vminsh; break;
        case 898:  e = altivec_vminsw; break;
        case 1026: e = altivec_vavgub; break;
        case 1090: e = altivec_vavguh; break;
        case 1028: e = altivec_vand; break;
        case 1092: e = altivec_vandc; break;
        case 1156: e = altivec_vor; break;
        case 1220: e = altivec_vxor; break;
        case 1284: e = altivec_vnor; break;
        case 6:    e = altivec_vcmpequbx<RC0>; break;
        case 70:   e = altivec_vcmpequhx<RC0>; break;
        case 134:  e = altivec_vcmpequwx<RC0>; break;
        case 518:  e = altivec_vcmpgtubx<RC0>; break;
        case 582:  e = altivec_vcmpgtuhx<RC0>; break;
        case 646:  e = altivec_vcmpgtuwx<RC0>; break;
        case 774:  e = altivec_vcmpgtsbx<RC0>; break;
        case 838:  e = altivec_vcmpgtshx<RC0>; break;
        case 902:  e = altivec_vcmpgtswx<RC0>; break;
        case 260:  e = altivec_vslb; break;
        case 324:  e = altivec_vslh; break;
        case 388:  e = altivec_vslw; break;
        case 516:  e = altivec_vsrb; break;
        case 580:  e = altivec_vsrh; break;
        case 644:  e = altivec_vsrw; break;
        case 772:  e = altivec_vsrab; break;
        case 836:  e = altivec_vsrah; break;
        case 900:  e = altivec_vsraw; break;
        case 524:  e = altivec_vspltb; break;
        case 588:  e = altivec_vsplth; break;
        case 652:  e = altivec_vspltw; break;
        case 780:  e = altivec_vspltisb; break;
        case 844:  e = altivec_vspltish; break;
        case 908:  e = altivec_vspltisw; break;
        case 270:  e = altivec_vpkshus; break;
        case 12:   e = altivec_vmrghb; break;
        case 76:   e = altivec_vmrghh; break;
        case 140:  e = altivec_vmrghw; break;
        case 268:  e = altivec_vmrglb; break;
        case 332:  e = altivec_vmrglh; break;
        case 396:  e = altivec_vmrglw; break;
        }
        break;
#endif
    case 19:
        switch (xo) {
        case 16:  e = rc ? PPCOpcode(ppc_bclr<LK1>) : PPCOpcode(ppc_bclr<LK0>); k = K_JBCLR; break;
        case 528: if (op & (4u << 21)) {   // forms that do not test CTR
                      e = rc ? PPCOpcode(ppc_bcctr<LK1, NOT601>) : PPCOpcode(ppc_bcctr<LK0, NOT601>); k = K_JBCCTR; }
                  break;
        case 0:   e = ppc_mcrf; k = K_JCR; break;
        case 33:  e = ppc_crnor; k = K_JCR; break;
        case 129: e = ppc_crandc; k = K_JCR; break;
        case 193: e = ppc_crxor; k = K_JCR; break;
        case 225: e = ppc_crnand; k = K_JCR; break;
        case 257: e = ppc_crand; k = K_JCR; break;
        case 289: e = ppc_creqv; k = K_JCR; break;
        case 417: e = ppc_crorc; k = K_JCR; break;
        case 449: e = ppc_cror; k = K_JCR; break;
        }
        break;
    case 31:
        k = K_JALU;
        switch (xo) {
        case 8:   e = rc ? PPCOpcode(ppc_subf<CARRY1, RC1, OV0>) : PPCOpcode(ppc_subf<CARRY1, RC0, OV0>); break;
        case 40:  e = rc ? PPCOpcode(ppc_subf<CARRY0, RC1, OV0>) : PPCOpcode(ppc_subf<CARRY0, RC0, OV0>); break;
        case 104: e = rc ? PPCOpcode(ppc_neg<RC1, OV0>) : PPCOpcode(ppc_neg<RC0, OV0>); break;
        case 136: e = rc ? PPCOpcode(ppc_subfe<RC1, OV0>) : PPCOpcode(ppc_subfe<RC0, OV0>); break;
        case 200: e = rc ? PPCOpcode(ppc_subfze<RC1, OV0>) : PPCOpcode(ppc_subfze<RC0, OV0>); break;
        case 232: e = rc ? PPCOpcode(ppc_subfme<RC1, OV0>) : PPCOpcode(ppc_subfme<RC0, OV0>); break;
        case 10:  e = rc ? PPCOpcode(ppc_add<CARRY1, RC1, OV0>) : PPCOpcode(ppc_add<CARRY1, RC0, OV0>); break;
        case 138: e = rc ? PPCOpcode(ppc_adde<RC1, OV0>) : PPCOpcode(ppc_adde<RC0, OV0>); break;
        case 202: e = rc ? PPCOpcode(ppc_addze<RC1, OV0>) : PPCOpcode(ppc_addze<RC0, OV0>); break;
        case 234: e = rc ? PPCOpcode(ppc_addme<RC1, OV0>) : PPCOpcode(ppc_addme<RC0, OV0>); break;
        case 266: e = rc ? PPCOpcode(ppc_add<CARRY0, RC1, OV0>) : PPCOpcode(ppc_add<CARRY0, RC0, OV0>); break;
        case 11:  e = rc ? PPCOpcode(ppc_mulhwu<RC1>) : PPCOpcode(ppc_mulhwu<RC0>); break;
        case 75:  e = rc ? PPCOpcode(ppc_mulhw<RC1>) : PPCOpcode(ppc_mulhw<RC0>); break;
        case 235: e = rc ? PPCOpcode(ppc_mullw<RC1, OV0>) : PPCOpcode(ppc_mullw<RC0, OV0>); break;
        case 459: if (!rc && !is_601) e = ppc_divwu<RC0, OV0>; break;
        case 491: if (!rc && !is_601) e = ppc_divw<RC0, OV0>; break;
        case 24:  e = rc ? PPCOpcode(ppc_shift<LEFT1, RC1>) : PPCOpcode(ppc_shift<LEFT1, RC0>); break;
        case 536: e = rc ? PPCOpcode(ppc_shift<RIGHT0, RC1>) : PPCOpcode(ppc_shift<RIGHT0, RC0>); break;
        case 28:  e = rc ? PPCOpcode(ppc_logical<ppc_and, RC1>) : PPCOpcode(ppc_logical<ppc_and, RC0>); break;
        case 60:  e = rc ? PPCOpcode(ppc_logical<ppc_andc, RC1>) : PPCOpcode(ppc_logical<ppc_andc, RC0>); break;
        case 124: e = rc ? PPCOpcode(ppc_logical<ppc_nor, RC1>) : PPCOpcode(ppc_logical<ppc_nor, RC0>); break;
        case 284: e = rc ? PPCOpcode(ppc_logical<ppc_eqv, RC1>) : PPCOpcode(ppc_logical<ppc_eqv, RC0>); break;
        case 316: e = rc ? PPCOpcode(ppc_logical<ppc_xor, RC1>) : PPCOpcode(ppc_logical<ppc_xor, RC0>); break;
        case 412: e = rc ? PPCOpcode(ppc_logical<ppc_orc, RC1>) : PPCOpcode(ppc_logical<ppc_orc, RC0>); break;
        case 444: e = rc ? PPCOpcode(ppc_logical<ppc_or, RC1>) : PPCOpcode(ppc_logical<ppc_or, RC0>); break;
        case 476: e = rc ? PPCOpcode(ppc_logical<ppc_nand, RC1>) : PPCOpcode(ppc_logical<ppc_nand, RC0>); break;
        case 792: e = rc ? PPCOpcode(ppc_sraw<RC1>) : PPCOpcode(ppc_sraw<RC0>); break;
        case 824: e = rc ? PPCOpcode(ppc_srawi<RC1>) : PPCOpcode(ppc_srawi<RC0>); break;
        case 922: e = rc ? PPCOpcode(ppc_exts<int16_t, RC1>) : PPCOpcode(ppc_exts<int16_t, RC0>); break;
        case 954: e = rc ? PPCOpcode(ppc_exts<int8_t, RC1>) : PPCOpcode(ppc_exts<int8_t, RC0>); break;
        case 26:  e = rc ? PPCOpcode(ppc_cntlzw<RC1>) : PPCOpcode(ppc_cntlzw<RC0>); break;
        case 19:  e = ppc_mfcr; k = K_JSPR; break;
        case 144: e = ppc_mtcrf; k = K_JSPR; break;
        case 339: case 467: {
            const uint32_t spr = ((op >> 6) & 0x3E0) | ra;
            // LR/CTR/XER, and SPRs both handlers treat as plain storage
            if (spr == SPR::LR || spr == SPR::CTR || spr == SPR::XER || spr == SPR::VRSAVE ||
                (spr >= SPR::SPRG0 && spr <= SPR::SPRG3) || spr == SPR::SRR0 || spr == SPR::SRR1 ||
                spr == SPR::DSISR || spr == SPR::DAR) {
                e = xo == 339 ? ppc_mfspr : ppc_mtspr; k = K_JSPR; }
        } break;
        case 83:  e = ppc_mfmsr; k = K_JSPR; break;
        case 371: { const uint32_t spr = ((op >> 6) & 0x3E0) | ra;
                    if (spr == SPR::TBL_U || spr == SPR::TBU_U) { e = ppc_mftb; k = K_JLIGHT; } } break;
        case 20:  e = ppc_lwarx; k = K_JATOM; break;
        case 150: e = ppc_stwcx; k = K_JATOM; break;
        case 23:  e = ppc_lzx<uint32_t>; k = K_JLOAD; break;
        case 87:  e = ppc_lzx<uint8_t>; k = K_JLOAD; break;
        case 279: e = ppc_lzx<uint16_t>; k = K_JLOAD; break;
        case 343: e = ppc_lhax; k = K_JLOAD; break;
        case 534: e = ppc_lwbrx; k = K_JLOAD; break;
        case 790: e = ppc_lhbrx; k = K_JLOAD; break;
        case 55:  if (upd_ld) { e = ppc_lzux<uint32_t>; k = K_JLOAD; } break;
        case 119: if (upd_ld) { e = ppc_lzux<uint8_t>; k = K_JLOAD; } break;
        case 311: if (upd_ld) { e = ppc_lzux<uint16_t>; k = K_JLOAD; } break;
        case 375: if (upd_ld) { e = ppc_lhaux; k = K_JLOAD; } break;
        case 151: e = ppc_stx<uint32_t>; k = K_JSTORE; break;
        case 215: e = ppc_stx<uint8_t>; k = K_JSTORE; break;
        case 407: e = ppc_stx<uint16_t>; k = K_JSTORE; break;
        case 662: e = ppc_stwbrx; k = K_JSTORE; break;
        case 918: e = ppc_sthbrx; k = K_JSTORE; break;
        case 183: if (ra) { e = ppc_stux<uint32_t>; k = K_JSTORE; } break;
        case 247: if (ra) { e = ppc_stux<uint8_t>; k = K_JSTORE; } break;
        case 439: if (ra) { e = ppc_stux<uint16_t>; k = K_JSTORE; } break;
        case 512: e = ppc_mcrxr; k = K_JSPR; break;
        case 278: case 758: e = ppc_dcbt; k = K_JNOP; break;
        case 246: e = ppc_dcbtst; k = K_JNOP; break;
        case 54:  e = ppc_dcbst; k = K_JNOP; break;
        case 86:  e = ppc_dcbf; k = K_JNOP; break;
        case 598: e = ppc_sync; k = K_JNOP; break;
        case 854: e = ppc_eieio; k = K_JNOP; break;
#ifdef DPPC_ALTIVEC
        case 342: e = altivec_dst; k = K_JNOP; break;
        case 374: e = altivec_dstst; k = K_JNOP; break;
        case 822: e = altivec_dss; k = K_JNOP; break;
        case 6:   e = altivec_lvsl; k = K_JVEC; break;
        case 38:  e = altivec_lvsr; k = K_JVEC; break;
        case 71:  e = altivec_lvewx; k = K_JVEC; break;
        case 103: e = altivec_lvx; k = K_JVEC; break;
        case 359: e = altivec_lvxl; k = K_JVEC; break;
        case 199: e = altivec_stvewx; k = K_JVEC; break;
        case 231: e = altivec_stvx; k = K_JVEC; break;
        case 487: e = altivec_stvxl; k = K_JVEC; break;
#endif
        case 535: e = ppc_lfsx; k = K_JFP; break;
        case 599: e = ppc_lfdx; k = K_JFP; break;
        case 663: e = ppc_stfsx; k = K_JFP; break;
        case 727: e = ppc_stfdx; k = K_JFP; break;
        }
        break;
    }
    // Every other FP instruction (primaries 59 / 63: arithmetic, compares,
    // conversions, FPSCR moves): the handlers in ppcfpopcodes.cpp use only
    // FPRs, FPSCR and CR and never raise an exception.
    if (!e && ((op >> 26) == 59 || (op >> 26) == 63) && x.fn != ppc_fpu_off && x.fn != ppc_illegalop)
        return K_JLIGHT;
    return (e && x.fn == e) ? k : uint8_t(K_CALL);
}

// Select an inline implementation only when the opcode table maps the
// instruction to the exact handler being replicated (so alternative tables
// and record/overflow forms keep their handlers).
static void blk_classify(BlkEntry& x) {
    const uint32_t op = x.op;
    const PPCOpcode fn = x.fn;
    const uint8_t r1 = (op >> 21) & 0x1F, r2 = (op >> 16) & 0x1F, r3 = (op >> 11) & 0x1F;
    uint8_t k = K_CALL;
    x.d = r1; x.a = r2; x.b = r3;
    if (fn == ppc_addi<SHFT0>)                    k = r2 ? K_ADDI : K_LI;
    else if (fn == ppc_addi<SHFT1>)               k = r2 ? K_ADDIS : K_LIS;
    else if (fn == ppc_ori<SHFT0>)                k = K_ORI;
    else if (fn == ppc_ori<SHFT1>)                k = K_ORIS;
    else if (fn == ppc_rlwinm && !(op & 1)) {
        k = K_RLWINM;
        x.b = r3;  // shift amount
        x.op = blk_rot_mask((op >> 6) & 0x1F, (op >> 1) & 0x1F);
    }
    else if (fn == ppc_cmpi)                      k = K_CMPI;
    else if (fn == ppc_cmpli)                     k = K_CMPLI;
    else if (fn == ppc_cmp)                       k = K_CMP;
    else if (fn == ppc_cmpl)                      k = K_CMPL;
    else if (fn == ppc_logical<ppc_or, RC0>)      k = K_OR;
    else if (fn == ppc_add<CARRY0, RC0, OV0>)     k = K_ADD;
    else if (fn == ppc_lz<uint32_t>)              k = K_LWZ;
    else if (fn == ppc_lz<uint8_t>)               k = K_LBZ;
    else if (fn == ppc_lz<uint16_t>)              k = K_LHZ;
    else if (fn == ppc_st<uint32_t>)              k = K_STW;
    else if (fn == ppc_st<uint8_t>)               k = K_STB;
    else if (fn == ppc_st<uint16_t>)              k = K_STH;
    else if (fn == ppc_bc<LK0, AA0>)              k = K_BC;
    if (k == K_CMPI || k == K_CMPLI || k == K_CMP || k == K_CMPL)
        x.d = (op >> 21) & 0x1C;  // crf_d * 4
#if defined(__EMSCRIPTEN__)
    if (k == K_CALL) k = blk_classify_ext(x);
#endif
    x.k = k;
}

#if defined(__EMSCRIPTEN__) && BLK_INLINE && !defined(BLK_JIT)
#  define BLK_JIT 1
#endif
#if BLK_JIT
#  include "ppcjit.inc"
#else
void jit_stats_dump() {}
#endif

static __attribute__((noinline)) void blk_decode(Blk& b, const uint8_t* pc_real,
                                                 uintptr_t tag, uint32_t pc, uint32_t pgen) {
    PPCOpcode* grabber = ppc_opcode_grabber;
#if BLK_JIT
    jit_release(b);
    b.hits = 0;
#endif
    const unsigned max = std::min<unsigned>(BLK_MAX, (PPC_PAGE_SIZE - (pc & ~PPC_PAGE_MASK)) >> 2);
    unsigned k = 0;
    bool fp_sens = false;   // decodes differently with MSR[FP] clear
    [[maybe_unused]] uint64_t jh = 0xcbf29ce484222325ull;
    while (k < max) {
        const uint32_t op = ppc_read_instruction(pc_real + 4 * k);
        b.e[k].op = op;
        b.e[k].fn = grabber[(op >> 15 & 0x1F800) | (op & 0x7FF)];
        fp_sens |= OpcodeGrabberNoFPU[(op >> 15 & 0x1F800) | (op & 0x7FF)] == ppc_fpu_off;
#if BLK_JIT
        jh = (jh ^ op) * 0x100000001B3ull;
        jh = (jh ^ uintptr_t(b.e[k].fn)) * 0x100000001B3ull;
#endif
#if BLK_INLINE
        blk_classify(b.e[k]);
#endif
        k++;
        if (blk_terminator(op))
            break;
    }
    b.n = k;
    std::memcpy(&b.raw0, pc_real, 4);
    b.pgen = pgen;
    b.tag = tag | (fp_sens ? blk_fp_cur() : 0);
    b.hle = hle_loop_identify(pc, pc_real);
#if BLK_JIT
    b.jh = (jh ^ k) * 0x100000001B3ull;
    jit_attach(b, pc_real, pc);
#endif
}

template <ppc_time_type_t time_type>
static __attribute__((noinline)) void ppc_exec_blocks()
{
    struct EmptyDummy {};
    std::conditional_t<time_type == virt, FixedNanoseconds, EmptyDummy> event_deadline;
    std::conditional_t<time_type == virt, FixedNanoseconds, EmptyDummy> instruction_period;
    if constexpr (time_type == virt) {
        event_deadline = 0;
        instruction_period = g_instruction_period;
    }
// mirror for JIT regions
#define BLK_SYNC_TIME() do { if constexpr (time_type == virt) { \
        g_blk_event_deadline = event_deadline; g_blk_instr_period = instruction_period; } } while (0)
    BLK_SYNC_TIME();
    if (!g_blk_table)
        g_blk_table = new Blk[1u << BLK_BITS]();
    Blk* const table = g_blk_table;
#if BLK_JIT
    const bool jit_on = jit_enabled(), jit_tr = jit_trace().on, jit_vf = jit_verify_on();
    if (jit_on) jit_set_flavor(time_type == real);
#endif
    uint32_t eb_start, eb_end = 0;
    int& rt_poll_countdown = g_blk_rt_countdown;
    rt_poll_countdown = RT_POLL_INSTRS;
#ifdef __EMSCRIPTEN__
    g_rt_last_reload = RT_POLL_INSTRS;   // re-entered after every exception longjmp
#endif
    uint8_t* pc_real = nullptr;
    uint32_t pc_phys = 0;
// primary ITLB hit inline (same result as mmu_translate_imem's fast path)
#define BLK_TRANSLATE(ea) do { const uint32_t ea_ = (ea); \
        const TLBEntry* const te_ = &pCurITLB1[(ea_ >> PPC_PAGE_SIZE_BITS) & (PPC_TLB1_SIZE - 1)]; \
        if (te_->tag == (ea_ & PPC_PAGE_MASK)) [[likely]] { \
            pc_real = (uint8_t*)(uintptr_t)(te_->host_va_offs_r + ea_); \
            pc_phys = te_->phys_tag | (ea_ & 0xFFFUL); \
        } else pc_real = mmu_translate_imem(ea_, &pc_phys); \
        pg = &g_blk_pg_gen[(pc_phys >> 12) & 0xFFFF]; } while (0)
    uint32_t* pg = g_blk_pg_gen;

    while (power_on) {
        if (ppc_state.pc >= eb_end) {
            eb_start = ppc_state.pc;
            eb_end = (eb_start & PPC_PAGE_MASK) + PPC_PAGE_SIZE - 1;
            exec_flags = 0;
            BLK_TRANSLATE(eb_start);
        }

        const uintptr_t tag = (uintptr_t)pc_real, fp_cur = blk_fp_cur();
        // 2-way: a block lives at its hashed slot or at the neighbouring one
        const uint32_t bidx = blk_index(tag);
        Blk* bp = &table[bidx];
        if (!blk_tag_match(bp->tag, tag, fp_cur)) [[unlikely]] {
            Blk* const alt = &table[bidx ^ 1];
            if (blk_tag_match(alt->tag, tag, fp_cur)) bp = alt;
            else if (bp->tag) {
                // both taken by other blocks: replace an empty or uncompiled
                // one, else alternate
                static uint32_t flip;
                if (!alt->tag || (bp->jit && !alt->jit) || (!bp->jit == !alt->jit && (++flip & 1))) bp = alt;
            }
        }
        Blk& b = *bp;
        uint32_t raw0;
        std::memcpy(&raw0, pc_real, 4);
        const bool tag_ok = blk_tag_match(b.tag, tag, fp_cur);
        if (!tag_ok || b.pgen != *pg || b.raw0 != raw0) [[unlikely]] {
            BLK_STAT(st_decodes++;)
#if BLK_JIT
            if (g_jit_xs) [[unlikely]]
                (!tag_ok ? (b.tag ? g_jx_dec_coll : g_jx_dec_new) : b.pgen != *pg ? g_jx_dec_pgen : g_jx_dec_raw)++;
#endif
            g_blk_pg_used[pg - g_blk_pg_gen] = 1;
            blk_decode(b, pc_real, tag, ppc_state.pc, *pg);
        }

        const BlkEntry* e = b.e;
        const unsigned n = b.n;
        const uint32_t pc0 = ppc_state.pc;
        unsigned i = 0;
        [[maybe_unused]] bool xpage = false;   // a JIT region chain ended on another page
        bool hle_ran = false;
        if (b.hle) [[unlikely]] {
            // head of a guest loop with a native equivalent: run as many
            // passes as fit before the next event is due
            uint32_t budget = 1U << 16;
            uint64_t now = 0, period = 0;
            if constexpr (time_type == virt) {
                now = g_virt_time; period = instruction_period;
                budget = g_virt_time < event_deadline ?
                    uint32_t(std::min<uint64_t>((event_deadline - g_virt_time - 1) / instruction_period, 1U << 16)) : 0;
            }
            if (const uint32_t ran = hle_loop_run(b.hle, pc0, pc_real, budget, now, period)) {
                // as if the block's first instruction had branched to the loop's exit
                i = ran - 1;
                exec_flags = EXEF_BRANCH;
                hle_ran = true;
#if BLK_JIT
                g_jit_link_cell = nullptr;
#endif
            }
        }
        if (!hle_ran) [[likely]] {
#if BLK_JIT
        if (b.jit) [[likely]] {
            if (uint32_t* const cell = g_jit_link_cell) {
                // the exit that led here missed its link cell: point it at this region
                g_jit_link_cell = nullptr;
                cell[0] = pc0; cell[1] = uint32_t(uintptr_t(pc_real)) - b.jit_off; cell[2] = b.jit;
                cell[3] = g_jit_link_epoch; cell[4] = pc0 - b.jit_off; cell[5] = b.jit_ent;
                g_jit_link_fills++;
            }
            g_jit_stale = 0;
            if (jit_vf) [[unlikely]]
                i = jit_verify(b, pc0, pc_real);
            else
                i = reinterpret_cast<uint32_t (*)(uint32_t, uint32_t, uint32_t)>(uintptr_t(b.jit))(
                    pc0 - b.jit_off, uint32_t(uintptr_t(pc_real)) - b.jit_off, b.jit_ent);
            if (g_jit_xpage) { g_jit_xpage = 0; xpage = true; }
        } else {
        g_jit_link_cell = nullptr;
        if (jit_on && !b.hle && ++b.hits == JIT_HOT)
            jit_compile(b, pc_real, pc0);
#endif
#if BLK_INLINE
        uint32_t* const gpr = ppc_state.gpr;
#define BLK_SIMM  int32_t(int16_t(x.op))
#define BLK_RA0   (x.a ? gpr[x.a] : 0)
#define BLK_CMP(lt, gt) { const uint32_t c = (lt) ? 0x80000000UL : (gt) ? 0x40000000UL : 0x20000000UL; \
            ppc_state.cr = (ppc_state.cr & ~(0xF0000000UL >> x.d)) | \
                ((c + ((ppc_state.spr[SPR::XER] & XER::SO) >> 3)) >> x.d); }
        for (;;) {
            const BlkEntry& x = e[i];
            switch (x.k) {
            case K_LI:     gpr[x.d] = BLK_SIMM; break;
            case K_ADDI:   gpr[x.d] = gpr[x.a] + BLK_SIMM; break;
            case K_LIS:    gpr[x.d] = x.op << 16; break;
            case K_ADDIS:  gpr[x.d] = gpr[x.a] + (x.op << 16); break;
            case K_ORI:    gpr[x.a] = gpr[x.d] | (x.op & 0xFFFF); break;
            case K_ORIS:   gpr[x.a] = gpr[x.d] | (x.op << 16); break;
            case K_RLWINM: { const uint32_t v = gpr[x.d], sh = x.b;
                gpr[x.a] = ((v << sh) | (v >> ((32 - sh) & 31))) & x.op; } break;
            case K_OR:     gpr[x.a] = gpr[x.d] | gpr[x.b]; break;
            case K_ADD:    gpr[x.d] = gpr[x.a] + gpr[x.b]; break;
            case K_CMPI:   { const int32_t va = int32_t(gpr[x.a]), im = BLK_SIMM;
                BLK_CMP(va < im, va > im) } break;
            case K_CMPLI:  { const uint32_t va = gpr[x.a], im = x.op & 0xFFFF;
                BLK_CMP(va < im, va > im) } break;
            case K_CMP:    { const int32_t va = int32_t(gpr[x.a]), vb = int32_t(gpr[x.b]);
                BLK_CMP(va < vb, va > vb) } break;
            case K_CMPL:   { const uint32_t va = gpr[x.a], vb = gpr[x.b];
                BLK_CMP(va < vb, va > vb) } break;
            // memory ops: exceptions longjmp out; a device access may still
            // raise an interrupt (exec_flags), so test it afterwards
            case K_LWZ: { const uint32_t ea = BLK_RA0 + BLK_SIMM;
                gpr[x.d] = mmu_read_vmem<uint32_t>(x.op, ea); if (exec_flags) goto stop; } break;
            case K_LBZ: { const uint32_t ea = BLK_RA0 + BLK_SIMM;
                gpr[x.d] = mmu_read_vmem<uint8_t>(x.op, ea); if (exec_flags) goto stop; } break;
            case K_LHZ: { const uint32_t ea = BLK_RA0 + BLK_SIMM;
                gpr[x.d] = mmu_read_vmem<uint16_t>(x.op, ea); if (exec_flags) goto stop; } break;
            case K_STW: { const uint32_t ea = BLK_RA0 + BLK_SIMM;
                mmu_write_vmem<uint32_t>(x.op, ea, gpr[x.d]); if (exec_flags) goto stop; } break;
            case K_STB: { const uint32_t ea = BLK_RA0 + BLK_SIMM;
                mmu_write_vmem<uint8_t>(x.op, ea, uint8_t(gpr[x.d])); if (exec_flags) goto stop; } break;
            case K_STH: { const uint32_t ea = BLK_RA0 + BLK_SIMM;
                mmu_write_vmem<uint16_t>(x.op, ea, uint16_t(gpr[x.d])); if (exec_flags) goto stop; } break;
            case K_BC: {  // bc (AA=0, LK=0); mirrors ppc_bc
                const uint32_t bo = x.d, bi = x.a;
                if (!(bo & 0x04))
                    ppc_state.spr[SPR::CTR]--;
                const bool ctr_ok = (bo & 0x04) || ((ppc_state.spr[SPR::CTR] != 0) == !(bo & 0x02));
                const bool cnd_ok = (bo & 0x10) || (!(ppc_state.cr & (0x80000000UL >> bi)) == !(bo & 0x08));
                if (ctr_ok && cnd_ok) {
                    const int32_t bd = int32_t(int16_t(x.op & ~3U));
                    ppc_next_instruction_address = uint32_t(ppc_state.pc + bd);
                    if (bd && !disable_branch_folding)
                        branch_folding();
                    exec_flags = EXEF_BRANCH;
                    goto stop;
                }
            } break;
            default:
                x.fn(x.op);
                if (exec_flags) [[unlikely]]
                    goto stop;
            }
            if (++i == n)
                break;
            ppc_state.pc = pc0 + (i << 2);
        }
    stop:
#undef BLK_SIMM
#undef BLK_RA0
#undef BLK_CMP
#else
        for (;;) {
            e[i].fn(e[i].op);
            if (exec_flags) [[unlikely]]
                break;
            if (++i == n)
                break;
            ppc_state.pc = pc0 + (i << 2);
        }
#endif
#if BLK_JIT
        }
#endif
        }
        // executed = i + 1 if stopped by exec_flags, else n (== i)
        const unsigned done = exec_flags ? i + 1 : i;
#if BLK_JIT
        if (g_jit_xs) [[unlikely]] {
            if (!b.jit) { g_jx_int++; g_jx_inth[b.hits < 100 ? 0 : b.hits < 1000 ? 1 : b.hits < 8000 ? 2 : 3]++; g_jx_inti += done; }
            else {
                if (!(++g_jx_jit & 0xFFFFFF)) jit_stats_dump();
                if (!exec_flags) g_jx_fall++;
                else if (exec_flags == EXEF_BRANCH)
                    ((ppc_next_instruction_address & PPC_PAGE_MASK) == (eb_end & PPC_PAGE_MASK) ? g_jx_same : g_jx_cross)++;
                else g_jx_other++;
            }
        }
#endif
        BLK_STAT(st_blocks++; st_instrs += done;)
#if BLK_JIT
        if (jit_tr) [[unlikely]]
            jit_trace_block(pc0, done);
#endif

        if constexpr (time_type == virt) {
            g_virt_time += instruction_period * done;
            if (g_virt_time >= event_deadline || exec_timer.load(std::memory_order_relaxed)) [[unlikely]] {
                event_deadline = process_events();
                instruction_period = g_instruction_period;

                BLK_SYNC_TIME();
            }
        }
        if constexpr (time_type == real) {
            if (exec_timer.load(std::memory_order_relaxed)) [[unlikely]] {
                process_events_real();
            } else if (g_rt_near_deadline) [[unlikely]] {
                rt_poll_countdown -= done;
                if (rt_poll_countdown <= 0) {
#ifdef __EMSCRIPTEN__
                    rt_poll_countdown = rt_adaptive_poll(rt_poll_countdown);
#else
                    rt_poll_countdown = RT_POLL_INSTRS;
                    rt_clock_invalidate();
                    if (get_virt_time_ns() >= g_rt_near_deadline)
                        process_events_real();
#endif
                }
            }
        }

        if (exec_flags) {
            // ppc_state.pc is the last executed instruction; sync pc_real
            pc_real += ppc_state.pc - pc0;
            if ((exec_flags & EXEF_SLEEP) && !(exec_flags & EXEF_EXCEPTION)) [[unlikely]] {
                const uint64_t idle_t0 = get_virt_time_ns();
                while (power_on && (exec_flags & EXEF_SLEEP)) {
                    if constexpr (time_type == virt) {
                        event_deadline = process_events();
                        instruction_period = g_instruction_period;
                        BLK_SYNC_TIME();
                    }
                    if constexpr (time_type == real) {
                        rt_clock_invalidate();
                        process_events_real();
                    }
                    if (!(exec_flags & EXEF_SLEEP)) {
                        break;
                    }
#ifdef __EMSCRIPTEN__
                    if constexpr (time_type == real)
                        rt_idle_nap();
#endif
                    if constexpr (time_type == virt) {
                        if (event_deadline > g_virt_time) {
                            g_sleep_skipped_ns += event_deadline - g_virt_time;
                            if (g_paced.load(std::memory_order_relaxed))
                                pace_nap((event_deadline - g_virt_time) >> VIRT_TIME_FRAC_BITS);
                            g_virt_time = event_deadline;
                        } else {
                            g_virt_time += instruction_period;
                        }
                    }
                }
                g_rt_idle_ns += get_virt_time_ns() - idle_t0;
            }
            eb_start = ppc_next_instruction_address;
            if (!(exec_flags & EXEF_RFI) && !xpage &&
                (eb_start & PPC_PAGE_MASK) == (eb_end & PPC_PAGE_MASK)) {
                INCPC((int)eb_start - (int)ppc_state.pc);
            } else {
                eb_end = (eb_start & PPC_PAGE_MASK) + PPC_PAGE_SIZE - 1;
                BLK_TRANSLATE(eb_start);
            }
            ppc_state.pc = eb_start;
            exec_flags = 0;
        } else [[likely]] {
            // ppc_state.pc is the last executed instruction (of the last
            // block run, when a JIT region ran several)
            const uint32_t np = ppc_state.pc + 4;
            if (xpage) [[unlikely]]
                eb_end = 0;   // retranslate at the top of the loop
            else
                INCPC(np - pc0);
            ppc_state.pc = np;
        }
    }
}


// outer interpreter loop
void ppc_exec()
{
    if (setjmp(exc_env)) {
        // process low-level exceptions
        //LOG_F(9, "PPC-EXEC: low_level exception raised!");
        ppc_state.pc = ppc_next_instruction_address;
    }

    // evaluated after main() has applied --env options
    static const bool g_use_blocks = getenv("DPPC_NO_BLOCKS") == nullptr;
    while (power_on) {
#if SUPPORTS_PPC_LITTLE_ENDIAN_MODE
        if (ppc_state.is_LE)
            if (g_realtime)
                ppc_exec_inner<main, little_end, real>(0, 0);
            else
                ppc_exec_inner<main, little_end, virt>(0, 0);
        else
#endif
        [[likely]] {
#ifdef __EMSCRIPTEN__
            // wasm-opt ignores clang's noinline and would inline the hot loop
            // into this setjmp function (whose calls Wasm SjLj wraps in
            // exception handlers); an opaque call through a volatile pointer
            // keeps the loop in its own function.
            static void (*volatile inner_real)(uint32_t, uint32_t) = ppc_exec_inner<main, big_end, real>;
            static void (*volatile inner_virt)(uint32_t, uint32_t) = ppc_exec_inner<main, big_end, virt>;
            static void (*volatile blk_real)() = ppc_exec_blocks<real>;
            static void (*volatile blk_virt)() = ppc_exec_blocks<virt>;
            if (g_use_blocks)
                (g_realtime ? blk_real : blk_virt)();
            else if (g_realtime)
                inner_real(0, 0);
            else
                inner_virt(0, 0);
#else
            if (g_use_blocks) {
                if (g_realtime)
                    ppc_exec_blocks<real>();
                else
                    ppc_exec_blocks<virt>();
            } else if (g_realtime)
                ppc_exec_inner<main, big_end, real>(0, 0);
            else
                ppc_exec_inner<main, big_end, virt>(0, 0);
#endif
        }
        if (!power_on && power_off_reason == po_exec_switch) [[unlikely]] {
            power_on = true;
        }
    }
}

/** Execute one PPC instruction. */
void ppc_exec_single()
{
    if (setjmp(exc_env)) {
        // process low-level exceptions
        //LOG_F(9, "PPC-EXEC: low_level exception raised!");
        ppc_state.pc = ppc_next_instruction_address;
        exec_flags = 0;
        return;
    }

    uint8_t* pc_real = mmu_translate_imem(ppc_state.pc ATPCP); // &pcp
    uint32_t opcode = ppc_read_instruction(pc_real);
    ppc_main_opcode(ppc_opcode_grabber, opcode);
    if (!g_realtime) {
        g_virt_time += g_instruction_period;
        process_events();
    } else {
        rt_clock_invalidate();
        process_events_real();
    }

    if (exec_flags) {
        ppc_state.pc = ppc_next_instruction_address;
        exec_flags = 0;
    } else {
        ppc_state.pc += 4;
    }
}

/** Execute PPC code until goal_addr is reached. */

// inner interpreter loop
template void ppc_exec_inner<until, big_end   , virt>(uint32_t start_addr, uint32_t size);
template void ppc_exec_inner<until, big_end   , real>(uint32_t start_addr, uint32_t size);
template void ppc_exec_inner<until, little_end, virt>(uint32_t start_addr, uint32_t size);
template void ppc_exec_inner<until, little_end, real>(uint32_t start_addr, uint32_t size);

// outer interpreter loop
void ppc_exec_until(volatile uint32_t goal_addr) {
    if (setjmp(exc_env)) {
        // process low-level exceptions
        // LOG_F(9, "PPC-EXEC: low_level exception raised!");
        ppc_state.pc = ppc_next_instruction_address;
    }

    while (power_on) {
#if SUPPORTS_PPC_LITTLE_ENDIAN_MODE
        if (ppc_state.is_LE)
            if (g_realtime)
                ppc_exec_inner<until, little_end, real>(goal_addr, 0);
            else
                ppc_exec_inner<until, little_end, virt>(goal_addr, 0);
        else
#endif
        [[likely]] {
            if (g_realtime)
                ppc_exec_inner<until, big_end, real>(goal_addr, 0);
            else
                ppc_exec_inner<until, big_end, virt>(goal_addr, 0);
        }
        if (!power_on && power_off_reason == po_exec_switch) [[unlikely]] {
            power_on = true;
        }
        if (ppc_state.pc == goal_addr)
            break;
    }
}

/** Execute PPC code until control is reached the specified region. */

// inner interpreter loop
template void ppc_exec_inner<debug, big_end   , virt>(uint32_t start_addr, uint32_t size);
template void ppc_exec_inner<debug, big_end   , real>(uint32_t start_addr, uint32_t size);
template void ppc_exec_inner<debug, little_end, virt>(uint32_t start_addr, uint32_t size);
template void ppc_exec_inner<debug, little_end, real>(uint32_t start_addr, uint32_t size);

// outer interpreter loop
void ppc_exec_dbg(volatile uint32_t start_addr, volatile uint32_t size)
{
    if (setjmp(exc_env)) {
        // process low-level exceptions
        //LOG_F(9, "PPC-EXEC: low_level exception raised!");
        ppc_state.pc = ppc_next_instruction_address;
    }

    while (power_on && (ppc_state.pc < start_addr || ppc_state.pc >= start_addr + size)) {
#if SUPPORTS_PPC_LITTLE_ENDIAN_MODE
        if (ppc_state.is_LE)
            if (g_realtime)
                ppc_exec_inner<debug, little_end, real>(start_addr, size);
            else
                ppc_exec_inner<debug, little_end, virt>(start_addr, size);
        else
#endif
        [[likely]] {
            if (g_realtime)
                ppc_exec_inner<debug, big_end, real>(start_addr, size);
            else
                ppc_exec_inner<debug, big_end, virt>(start_addr, size);
        }
        if (!power_on && power_off_reason == po_exec_switch) [[unlikely]] {
            power_on = true;
        }
    }
}

/*
Opcode table macros:
- d is for dot (RC).
- o is for overflow (OV).
- c is for carry CARRY0/CARRY1. It also works for other options:
  SHFT0/SHFT1, RIGHT0/LEFT1, uint8_t/uint16_t/uint32_t, and int8_t/int16_t.
- a is for absolute address (AA).
- l is for link register (LK).
- r is for raw (adding custom entries to the table)
 */

#define OPr(opcode, mod, fn) \
do { \
    OpcodeGrabber[((opcode) << 11) | (mod)] = fn; \
} while (0)

#define OPr_fp(opcode, mod, fn) \
do { \
    OPr(opcode, mod, fn); \
    OpcodeGrabberNoFPU[((opcode) << 11) | (mod)] = ppc_fpu_off; \
} while (0)

#define OP(opcode, fn) \
do { \
    for (uint32_t mod = 0; mod < 2048; mod++) { \
        OPr(opcode, mod, fn); \
    } \
} while (0)

#define OP_fp(opcode, fn) \
do { \
    for (uint32_t mod = 0; mod < 2048; mod++) { \
        OPr_fp(opcode, mod, fn); \
    } \
} while (0)

#define OPX(opcode, subopcode, fn) OPr(opcode, (subopcode)<<1, fn)

#define OPX_fp(opcode, subopcode, fn) OPr_fp(opcode, (subopcode)<<1, fn)

#define OPXd(opcode, subopcode, fn) \
do { \
    OPr(opcode, ((subopcode)<<1) | 0, fn<RC0>); \
    OPr(opcode, ((subopcode)<<1) | 1, fn<RC1>); \
} while (0)

#define OPXd_fp(opcode, subopcode, fn) \
do { \
    OPr_fp(opcode, ((subopcode)<<1) | 0, fn<RC0>); \
    OPr_fp(opcode, ((subopcode)<<1) | 1, fn<RC1>); \
} while (0)

#define OPXod(opcode, subopcode, fn) \
do { \
    OPr(opcode, ((subopcode)<<1) | 0x000, (fn<RC0, OV0>)); \
    OPr(opcode, ((subopcode)<<1) | 0x001, (fn<RC1, OV0>)); \
    OPr(opcode, ((subopcode)<<1) | 0x400, (fn<RC0, OV1>)); \
    OPr(opcode, ((subopcode)<<1) | 0x401, (fn<RC1, OV1>)); \
} while (0)

#define OPXdc(opcode, subopcode, fn, carry) \
do { \
    OPr(opcode, ((subopcode)<<1) | 0, (fn<carry, RC0>)); \
    OPr(opcode, ((subopcode)<<1) | 1, (fn<carry, RC1>)); \
} while (0)

#define OPXdc_fp(opcode, subopcode, fn, carry) \
do { \
    OPr_fp(opcode, ((subopcode)<<1) | 0, (fn<carry, RC0>)); \
    OPr_fp(opcode, ((subopcode)<<1) | 1, (fn<carry, RC1>)); \
} while (0)

#define OPXcod(opcode, subopcode, fn, carry) \
do { \
    OPr(opcode, ((subopcode)<<1) | 0x000, (fn<carry, RC0, OV0>)); \
    OPr(opcode, ((subopcode)<<1) | 0x001, (fn<carry, RC1, OV0>)); \
    OPr(opcode, ((subopcode)<<1) | 0x400, (fn<carry, RC0, OV1>)); \
    OPr(opcode, ((subopcode)<<1) | 0x401, (fn<carry, RC1, OV1>)); \
} while (0)

#define OPla(opcode, subopcode, fn) \
do { \
    for (uint32_t mod = 0; mod < 512; mod++) { \
        OPr(opcode, (mod << 2) | (subopcode), fn); \
    } \
} while (0)

#define OP31(subopcode, fn) OPX(31, subopcode, fn)
#define OP31_fp(subopcode, fn) OPX_fp(31, subopcode, fn)
#define OP31d(subopcode, fn) OPXd(31, subopcode, fn)
#define OP31od(subopcode, fn) OPXod(31, subopcode, fn)
#define OP31dc(subopcode, fn, carry) OPXdc(31, subopcode, fn, carry)
#define OP31cod(subopcode, fn, carry) OPXcod(31, subopcode, fn, carry)

#define OP63(subopcode, fn) OPX_fp(63, subopcode, fn)
#define OP63d(subopcode, fn) OPXd_fp(63, subopcode, fn)
#define OP63dc(subopcode, fn, carry) OPXdc_fp(63, subopcode, fn, carry)

#define OP59d(subopcode, fn) OPXd_fp(59, (subopcode), fn)

#define OP59cd(subopcode, fn) \
do { \
    for (uint32_t ccccc = 0; ccccc < 32; ccccc++) { \
        OPXd_fp(59, (ccccc << 5) | (subopcode), fn); \
    } \
} while (0)

#ifdef DPPC_ALTIVEC
#define OP4_ccccc10xxxx(subopcode, fn) \
do { \
    for (uint32_t ccccc = 0; ccccc < 32; ccccc++) { \
        OPr(4, (ccccc << 6) | 0x20 | (subopcode), fn); \
    } \
} while (0)

#define OP4_dxxxx000110(subopcode, fn) \
do { \
    OPr(4, subopcode, fn<RC0>); \
    OPr(4, subopcode + (1 << 10), fn<RC1>); \
} while (0)

#define OP4_xxxxx00xxxx(subopcode, fn) OPr(4, subopcode, fn)
#endif

void initialize_ppc_opcode_table() {
    auto opcodeGrabberSize = sizeof(OpcodeGrabber) / sizeof(OpcodeGrabber[0]);
    std::fill_n(OpcodeGrabber, opcodeGrabberSize, ppc_illegalop);
    std::fill_n(OpcodeGrabberNoFPU, opcodeGrabberSize, ppc_illegalop);

    OP(3,  ppc_twi);
    OP(7,  ppc_mulli);
    OP(8,  ppc_subfic);
    if (is_601 || include_601) OP(9, power_dozi);
    OP(10, ppc_cmpli);
    OP(11, ppc_cmpi);
    OP(12, ppc_addic<RC0>);
    OP(13, ppc_addic<RC1>);
    OP(14, ppc_addi<SHFT0>);
    OP(15, ppc_addi<SHFT1>);
    OP(17, ppc_sc);
    OP(20, ppc_rlwimi);
    OP(21, ppc_rlwinm);
    if (is_601 || include_601) OP(22, power_rlmi);
    OP(23, ppc_rlwnm);
    OP(24, ppc_ori<SHFT0>);
    OP(25, ppc_ori<SHFT1>);
    OP(26, ppc_xori<SHFT0>);
    OP(27, ppc_xori<SHFT1>);
    OP(28, ppc_andirc<SHFT0>);
    OP(29, ppc_andirc<SHFT1>);
    OP(32, ppc_lz<uint32_t>);
    OP(33, ppc_lzu<uint32_t>);
    OP(34, ppc_lz<uint8_t>);
    OP(35, ppc_lzu<uint8_t>);
    OP(36, ppc_st<uint32_t>);
    OP(37, ppc_stu<uint32_t>);
    OP(38, ppc_st<uint8_t>);
    OP(39, ppc_stu<uint8_t>);
    OP(40, ppc_lz<uint16_t>);
    OP(41, ppc_lzu<uint16_t>);
    OP(42, ppc_lha);
    OP(43, ppc_lhau);
    OP(44, ppc_st<uint16_t>);
    OP(45, ppc_stu<uint16_t>);
    OP(46, ppc_lmw);
    OP(47, ppc_stmw);
    OP_fp(48, ppc_lfs);
    OP_fp(49, ppc_lfsu);
    OP_fp(50, ppc_lfd);
    OP_fp(51, ppc_lfdu);
    OP_fp(52, ppc_stfs);
    OP_fp(53, ppc_stfsu);
    OP_fp(54, ppc_stfd);
    OP_fp(55, ppc_stfdu);

    OPla(16, 0x0, (dppc_interpreter::ppc_bc<LK0, AA0>)); // bc
    OPla(16, 0x1, (dppc_interpreter::ppc_bc<LK1, AA0>)); // bcl
    OPla(16, 0x2, (dppc_interpreter::ppc_bc<LK0, AA1>)); // bca
    OPla(16, 0x3, (dppc_interpreter::ppc_bc<LK1, AA1>)); // bcla

    OPla(18, 0x0, (dppc_interpreter::ppc_b<LK0, AA0>)); // b
    OPla(18, 0x1, (dppc_interpreter::ppc_b<LK1, AA0>)); // bl
    OPla(18, 0x2, (dppc_interpreter::ppc_b<LK0, AA1>)); // ba
    OPla(18, 0x3, (dppc_interpreter::ppc_b<LK1, AA1>)); // bla

    OPr(19, 0, ppc_mcrf);
    OPr(19, 32, ppc_bclr<LK0>);
    OPr(19, 33, ppc_bclr<LK1>);
    OPr(19, 66, ppc_crnor);
    OPr(19, 100, ppc_rfi);
    OPr(19, 258, ppc_crandc);
    OPr(19, 300, ppc_isync);
    OPr(19, 386, ppc_crxor);
    OPr(19, 450, ppc_crnand);
    OPr(19, 514, ppc_crand);
    OPr(19, 578, ppc_creqv);
    OPr(19, 834, ppc_crorc);
    OPr(19, 898, ppc_cror);
    OPr(19, 1056, (is_601 ? ppc_bcctr<LK0, IS601> : ppc_bcctr<LK0, NOT601>));
    OPr(19, 1057, (is_601 ? ppc_bcctr<LK1, IS601> : ppc_bcctr<LK1, NOT601>));

    OP31(0,      ppc_cmp);
    OP31(4,      ppc_tw);
    OP31(32,     ppc_cmpl);

    OP31cod(8,   ppc_subf, CARRY1);
    OP31cod(40,  ppc_subf, CARRY0);
    OP31od(104,  ppc_neg);
    OP31od(136,  ppc_subfe);
    OP31od(200,  ppc_subfze);
    OP31od(232,  ppc_subfme);

    OP31cod(10,  ppc_add, CARRY1);
    OP31od(138,  ppc_adde);
    OP31od(202,  ppc_addze);
    OP31od(234,  ppc_addme);
    OP31cod(266, ppc_add, CARRY0);

    OP31d(11,    ppc_mulhwu);
    OP31d(75,    ppc_mulhw);
    OP31od(235,  ppc_mullw);
    OP31od(459,  ppc_divwu);
    OP31od(491,  ppc_divw);

    OP31(20,     ppc_lwarx);
    OP31(23,     ppc_lzx<uint32_t>);
    OP31(55,     ppc_lzux<uint32_t>);
    OP31(87,     ppc_lzx<uint8_t>);
    OP31(119,    ppc_lzux<uint8_t>);
    OP31(279,    ppc_lzx<uint16_t>);
    OP31(311,    ppc_lzux<uint16_t>);
    OP31(343,    ppc_lhax);
    OP31(375,    ppc_lhaux);
    OP31(533,    ppc_lswx);
    OP31(534,    ppc_lwbrx);
    OP31_fp(535,    ppc_lfsx);
    OP31_fp(567,    ppc_lfsux);
    OP31(597,    ppc_lswi);
    OP31_fp(599,    ppc_lfdx);
    OP31_fp(631,    ppc_lfdux);
    OP31(790,    ppc_lhbrx);

    OPr(31, (150<<1) | 1, ppc_stwcx); // No Rc=0 variant.
    OP31(151,    ppc_stx<uint32_t>);
    OP31(183,    ppc_stux<uint32_t>);
    OP31(215,    ppc_stx<uint8_t>);
    OP31(247,    ppc_stux<uint8_t>);
    OP31(407,    ppc_stx<uint16_t>);
    OP31(439,    ppc_stux<uint16_t>);
    OP31(661,    ppc_stswx);
    OP31(662,    ppc_stwbrx);
    OP31_fp(663,    ppc_stfsx);
    OP31_fp(695,    ppc_stfsux);
    OP31(725,    ppc_stswi);
    OP31_fp(727,    ppc_stfdx);
    OP31_fp(759,    ppc_stfdux);
    OP31(918,    ppc_sthbrx);
    if (!is_601) OP31_fp(983, ppc_stfiwx);

    OP31(310,    ppc_eciwx);
    OP31(438,    ppc_ecowx);

    OP31dc(24,   ppc_shift, LEFT1); // slw
    OP31dc(28,   ppc_logical, ppc_and);
    OP31dc(60,   ppc_logical, ppc_andc);
    OP31dc(124,  ppc_logical, ppc_nor);
    OP31dc(284,  ppc_logical, ppc_eqv);
    OP31dc(316,  ppc_logical, ppc_xor);
    OP31dc(412,  ppc_logical, ppc_orc);
    OP31dc(444,  ppc_logical, ppc_or);
    OP31dc(476,  ppc_logical, ppc_nand);
    OP31dc(536,  ppc_shift, RIGHT0); // srw
    OP31d(792,   ppc_sraw);
    OP31d(824,   ppc_srawi);
    OP31dc(922,  ppc_exts, int16_t);
    OP31dc(954,  ppc_exts, int8_t);

    OP31d(26,    ppc_cntlzw);

    OP31(19,     ppc_mfcr);
    OP31(83,     ppc_mfmsr);
    OP31(144,    ppc_mtcrf);
    OP31(146,    ppc_mtmsr);
    OP31(210,    ppc_mtsr);
    OP31(242,    ppc_mtsrin);
    OP31(339,    ppc_mfspr);
    if (!is_601) OP31(371, ppc_mftb);
    OP31(467,    ppc_mtspr);
    OP31(512,    ppc_mcrxr);
    OP31(595,    ppc_mfsr);
    OP31(659,    ppc_mfsrin);

    OP31(54,     ppc_dcbst);
    OP31(86,     ppc_dcbf);
    OP31(246,    ppc_dcbtst);
    OP31(278,    ppc_dcbt);
    OP31(598,    ppc_sync);
    OP31(470,    ppc_dcbi);
    OP31(1014,   ppc_dcbz);

    if (is_601 || include_601) {
        OP31d(29,   power_maskg);
        OP31od(107, power_mul);
        OP31d(152,  power_slq);
        OP31d(153,  power_sle);
        OP31d(184,  power_sliq);
        OP31d(216,  power_sllq);
        OP31d(217,  power_sleq);
        OP31d(248,  power_slliq);
        OP31od(264, power_doz);
        OP31d(277,  power_lscbx);
        OP31od(331, power_div);
        OP31od(360, power_abs);
        OP31od(363, power_divs);
        OP31od(488, power_nabs);
        OP31(531,   power_clcs);
        OP31d(537,  power_rrib);
        OP31d(541,  power_maskir);
        OP31d(664,  power_srq);
        OP31d(665,  power_sre);
        OP31d(696,  power_sriq);
        OP31d(728,  power_srlq);
        OP31d(729,  power_sreq);
        OP31d(760,  power_srliq);
        OP31d(920,  power_sraq);
        OP31d(921,  power_srea);
        OP31d(952,  power_sraiq);
    }

    OP31(306,    ppc_tlbie);
    if (!is_601) OP31(370, ppc_tlbia);
    if (!is_601) OP31(566, ppc_tlbsync);
    OP31(854,    ppc_eieio);
    OP31(982,    ppc_icbi);
    if (!is_601) OP31(978, ppc_tlbld);
    if (!is_601) OP31(1010, ppc_tlbli);

    OP59d(18,    ppc_fdivs);
    OP59d(20,    ppc_fsubs);
    OP59d(21,    ppc_fadds);
    if (ppc_state.spr[SPR::PVR] == PPC_VER::MPC970MP) OP59d(22, ppc_fsqrts);
    if (!is_601) OP59d(24, ppc_fres);
    OP59cd(25,   ppc_fmuls);
    OP59cd(28,   ppc_fmsubs);
    OP59cd(29,   ppc_fmadds);
    OP59cd(30,   ppc_fnmsubs);
    OP59cd(31,   ppc_fnmadds);

    OP63(0,      ppc_fcmpu);
    OP63d(12,    ppc_frsp);
    OP63d(14,    ppc_fctiw);
    OP63d(15,    ppc_fctiwz);
    OP63d(18,    ppc_fdiv);
    OP63d(20,    ppc_fsub);
    OP63d(21,    ppc_fadd);
    if (ppc_state.spr[SPR::PVR] == PPC_VER::MPC970MP) OP63d(22, ppc_fsqrt);
    if (!is_601) OP63d(26, ppc_frsqrte);
    OP63(32,     ppc_fcmpo);
    OP63d(38,    ppc_mtfsb1);
    OP63d(40,    ppc_fneg);
    OP63(64,     ppc_mcrfs);
    OP63d(70,    ppc_mtfsb0);
    OP63d(72,    ppc_fmr);
    OP63d(134,   ppc_mtfsfi);
    OP63d(136,   ppc_fnabs);
    OP63d(264,   ppc_fabs);
    if (is_601) OP63dc(583, ppc_mffs, IS601); else OP63dc(583, ppc_mffs, NOT601);
    OP63d(711,   ppc_mtfsf);

    for (int i = 0; i < 1024; i += 32) {
        if (!is_601) OP63d(i + 23, ppc_fsel);
        OP63d(i + 25, ppc_fmul);
        OP63d(i + 28, ppc_fmsub);
        OP63d(i + 29, ppc_fmadd);
        OP63d(i + 30, ppc_fnmsub);
        OP63d(i + 31, ppc_fnmadd);
    }

#ifdef DPPC_ALTIVEC
    if (is_altivec) {
    OP31(758,    ppc_dcbt);     // dcba: 7400 implements it; a no-op is architecturally valid
    OP31(6,      altivec_lvsl);
    OP31(38,     altivec_lvsr);
    OP31(342,    altivec_dst); // dstt
    OP31(374,    altivec_dstst); // dststt
    OP31(822,    altivec_dss);  // dssall
    OP31(7,      altivec_lvebx);
    OP31(39,     altivec_lvehx);
    OP31(71,     altivec_lvewx);
    OP31(103,    altivec_lvx);
    OP31(359,    altivec_lvxl);
    OP31(135,    altivec_stvebx);
    OP31(167,    altivec_stvehx);
    OP31(199,    altivec_stvewx);
    OP31(231,    altivec_stvx);
    OP31(487,    altivec_stvxl);

    OP4_ccccc10xxxx( 0, altivec_vmhaddshs);
    OP4_ccccc10xxxx( 1, altivec_vmhraddshs);
    OP4_ccccc10xxxx( 2, altivec_vmladduhm);
    OP4_ccccc10xxxx( 4, altivec_vmsumubm);
    OP4_ccccc10xxxx( 5, altivec_vmsummbm);
    OP4_ccccc10xxxx( 6, altivec_vmsumuhm);
    OP4_ccccc10xxxx( 7, altivec_vmsumuhs);
    OP4_ccccc10xxxx( 8, altivec_vmsumshm);
    OP4_ccccc10xxxx( 9, altivec_vmsumshs);
    OP4_ccccc10xxxx(10, altivec_vsel);
    OP4_ccccc10xxxx(11, altivec_vperm);
    OP4_ccccc10xxxx(12, altivec_vsldoi);
    OP4_ccccc10xxxx(14, altivec_vmaddfp);
    OP4_ccccc10xxxx(15, altivec_vnmsubfp);

    OP4_dxxxx000110(  6, altivec_vcmpequbx);
    OP4_dxxxx000110( 70, altivec_vcmpequhx);
    OP4_dxxxx000110(134, altivec_vcmpequwx);
    OP4_dxxxx000110(198, altivec_vcmpeqfpx);
    OP4_dxxxx000110(454, altivec_vcmpgefpx);
    OP4_dxxxx000110(518, altivec_vcmpgtubx);
    OP4_dxxxx000110(582, altivec_vcmpgtuhx);
    OP4_dxxxx000110(646, altivec_vcmpgtuwx);
    OP4_dxxxx000110(710, altivec_vcmpgtfpx);
    OP4_dxxxx000110(774, altivec_vcmpgtsbx);
    OP4_dxxxx000110(838, altivec_vcmpgtshx);
    OP4_dxxxx000110(902, altivec_vcmpgtswx);
    OP4_dxxxx000110(966, altivec_vcmpbfpx);

    OP4_xxxxx00xxxx(   0, altivec_vaddubm);
    OP4_xxxxx00xxxx(   2, altivec_vmaxub);
    OP4_xxxxx00xxxx(   4, altivec_vrlb);
    OP4_xxxxx00xxxx(   8, altivec_vmuloub);
    OP4_xxxxx00xxxx(  10, altivec_vaddfp);
    OP4_xxxxx00xxxx(  12, altivec_vmrghb);
    OP4_xxxxx00xxxx(  14, altivec_vpkuhum);
    OP4_xxxxx00xxxx(  64, altivec_vadduhm);
    OP4_xxxxx00xxxx(  66, altivec_vmaxuh);
    OP4_xxxxx00xxxx(  68, altivec_vrlh);
    OP4_xxxxx00xxxx(  72, altivec_vmulouh);
    OP4_xxxxx00xxxx(  74, altivec_vsubfp);
    OP4_xxxxx00xxxx(  76, altivec_vmrghh);
    OP4_xxxxx00xxxx(  78, altivec_vpkuwum);
    OP4_xxxxx00xxxx( 128, altivec_vadduwm);
    OP4_xxxxx00xxxx( 130, altivec_vmaxuw);
    OP4_xxxxx00xxxx( 132, altivec_vrlw);
    OP4_xxxxx00xxxx( 140, altivec_vmrghw);
    OP4_xxxxx00xxxx( 142, altivec_vpkuhus);
    OP4_xxxxx00xxxx( 206, altivec_vpkuwus);
    OP4_xxxxx00xxxx( 258, altivec_vmaxsb);
    OP4_xxxxx00xxxx( 260, altivec_vslb);
    OP4_xxxxx00xxxx( 264, altivec_vmulosb);
    OP4_xxxxx00xxxx( 266, altivec_vrefp);
    OP4_xxxxx00xxxx( 268, altivec_vmrglb);
    OP4_xxxxx00xxxx( 270, altivec_vpkshus);
    OP4_xxxxx00xxxx( 322, altivec_vmaxsh);
    OP4_xxxxx00xxxx( 324, altivec_vslh);
    OP4_xxxxx00xxxx( 328, altivec_vmulosh);
    OP4_xxxxx00xxxx( 330, altivec_vrsqrtefp);
    OP4_xxxxx00xxxx( 332, altivec_vmrglh);
    OP4_xxxxx00xxxx( 334, altivec_vpkswus);
    OP4_xxxxx00xxxx( 384, altivec_vaddcuw);
    OP4_xxxxx00xxxx( 386, altivec_vmaxsw);
    OP4_xxxxx00xxxx( 388, altivec_vslw);
    OP4_xxxxx00xxxx( 394, altivec_vexptefp);
    OP4_xxxxx00xxxx( 396, altivec_vmrglw);
    OP4_xxxxx00xxxx( 398, altivec_vpkshss);
    OP4_xxxxx00xxxx( 452, altivec_vsl);
    OP4_xxxxx00xxxx( 458, altivec_vlogefp);
    OP4_xxxxx00xxxx( 462, altivec_vpkswss);
    OP4_xxxxx00xxxx( 512, altivec_vaddubs);
    OP4_xxxxx00xxxx( 514, altivec_vminub);
    OP4_xxxxx00xxxx( 516, altivec_vsrb);
    OP4_xxxxx00xxxx( 520, altivec_vmuleub);
    OP4_xxxxx00xxxx( 522, altivec_vrfin);
    OP4_xxxxx00xxxx( 524, altivec_vspltb);
    OP4_xxxxx00xxxx( 526, altivec_vupkhsb);
    OP4_xxxxx00xxxx( 576, altivec_vadduhs);
    OP4_xxxxx00xxxx( 578, altivec_vminuh);
    OP4_xxxxx00xxxx( 580, altivec_vsrh);
    OP4_xxxxx00xxxx( 584, altivec_vmuleuh);
    OP4_xxxxx00xxxx( 586, altivec_vrfiz);
    OP4_xxxxx00xxxx( 588, altivec_vsplth);
    OP4_xxxxx00xxxx( 590, altivec_vupkhsh);
    OP4_xxxxx00xxxx( 640, altivec_vadduws);
    OP4_xxxxx00xxxx( 642, altivec_vminuw);
    OP4_xxxxx00xxxx( 644, altivec_vsrw);
    OP4_xxxxx00xxxx( 650, altivec_vrfip);
    OP4_xxxxx00xxxx( 652, altivec_vspltw);
    OP4_xxxxx00xxxx( 654, altivec_vupklsb);
    OP4_xxxxx00xxxx( 708, altivec_vsr);
    OP4_xxxxx00xxxx( 714, altivec_vrfim);
    OP4_xxxxx00xxxx( 718, altivec_vupklsh);
    OP4_xxxxx00xxxx( 768, altivec_vaddsbs);
    OP4_xxxxx00xxxx( 770, altivec_vminsb);
    OP4_xxxxx00xxxx( 772, altivec_vsrab);
    OP4_xxxxx00xxxx( 776, altivec_vmulesb);
    OP4_xxxxx00xxxx( 778, altivec_vcfux);
    OP4_xxxxx00xxxx( 780, altivec_vspltisb);
    OP4_xxxxx00xxxx( 782, altivec_vpkpx);
    OP4_xxxxx00xxxx( 832, altivec_vaddshs);
    OP4_xxxxx00xxxx( 834, altivec_vminsh);
    OP4_xxxxx00xxxx( 836, altivec_vsrah);
    OP4_xxxxx00xxxx( 840, altivec_vmulesh);
    OP4_xxxxx00xxxx( 842, altivec_vcfsx);
    OP4_xxxxx00xxxx( 844, altivec_vspltish);
    OP4_xxxxx00xxxx( 846, altivec_vupkhpx);
    OP4_xxxxx00xxxx( 896, altivec_vaddsws);
    OP4_xxxxx00xxxx( 898, altivec_vminsw);
    OP4_xxxxx00xxxx( 900, altivec_vsraw);
    OP4_xxxxx00xxxx( 906, altivec_vctuxs);
    OP4_xxxxx00xxxx( 908, altivec_vspltisw);
    OP4_xxxxx00xxxx( 970, altivec_vctsxs);
    OP4_xxxxx00xxxx( 974, altivec_vupklpx);
    OP4_xxxxx00xxxx(1024, altivec_vsububm);
    OP4_xxxxx00xxxx(1026, altivec_vavgub);
    OP4_xxxxx00xxxx(1028, altivec_vand);
    OP4_xxxxx00xxxx(1034, altivec_vmaxfp);
    OP4_xxxxx00xxxx(1036, altivec_vslo);
    OP4_xxxxx00xxxx(1088, altivec_vsubuhm);
    OP4_xxxxx00xxxx(1090, altivec_vavguh);
    OP4_xxxxx00xxxx(1092, altivec_vandc);
    OP4_xxxxx00xxxx(1098, altivec_vminfp);
    OP4_xxxxx00xxxx(1100, altivec_vsro);
    OP4_xxxxx00xxxx(1152, altivec_vsubuwm);
    OP4_xxxxx00xxxx(1154, altivec_vavguw);
    OP4_xxxxx00xxxx(1156, altivec_vor);
    OP4_xxxxx00xxxx(1220, altivec_vxor);
    OP4_xxxxx00xxxx(1282, altivec_vavgsb);
    OP4_xxxxx00xxxx(1284, altivec_vnor);
    OP4_xxxxx00xxxx(1346, altivec_vavgsh);
    OP4_xxxxx00xxxx(1408, altivec_vsubcuw);
    OP4_xxxxx00xxxx(1410, altivec_vavgsw);
    OP4_xxxxx00xxxx(1536, altivec_vsububs);
    OP4_xxxxx00xxxx(1540, altivec_mfvscr);
    OP4_xxxxx00xxxx(1544, altivec_vsum4ubs);
    OP4_xxxxx00xxxx(1600, altivec_vsubuhs);
    OP4_xxxxx00xxxx(1604, altivec_mtvscr);
    OP4_xxxxx00xxxx(1608, altivec_vsum4shs);
    OP4_xxxxx00xxxx(1664, altivec_vsubuws);
    OP4_xxxxx00xxxx(1672, altivec_vsum2sws);
    OP4_xxxxx00xxxx(1792, altivec_vsubsbs);
    OP4_xxxxx00xxxx(1800, altivec_vsum4sbs);
    OP4_xxxxx00xxxx(1856, altivec_vsubshs);
    OP4_xxxxx00xxxx(1920, altivec_vsubsws);
    OP4_xxxxx00xxxx(1928, altivec_vsumsws);
    }
#endif

    for (auto i = 0; i < opcodeGrabberSize; i++) {
        if (OpcodeGrabberNoFPU[i] != ppc_fpu_off) {
            OpcodeGrabberNoFPU[i] = OpcodeGrabber[i];
        }
    }
}

static uint32_t get_cpu_pll_value(const PPC_CPU_Config& config)
{
    switch (config.version) {
    case PPC_VER::MPC603EV:
        if (config.core_freq_hz * 2 == config.bus_freq_hz * 9)
            return 7;  // 4.5:1 ratio
        if (config.core_freq_hz == config.bus_freq_hz * 5)
            return 11; // 5:1 ratio
        if (config.core_freq_hz * 2 == config.bus_freq_hz * 11)
            return 9;  // 5.5:1 ratio
        break;
    case PPC_VER::MPC750:
        if (config.core_freq_hz * 2 == config.bus_freq_hz * 7)
            return 14; // 3.5:1 ratio
        if (config.core_freq_hz == config.bus_freq_hz * 6)
            return 13; // 6:1 ratio
        if (config.core_freq_hz == config.bus_freq_hz * 8)
            return 12; // 8:1 ratio
        break;
    default:
        break;
    }

    ABORT_F("Unsupported CPU/bus frequency combination: %" PRIu64 "/%" PRIu64 " Hz",
            config.core_freq_hz, config.bus_freq_hz);
}

void ppc_cpu_init(MemCtrlBase* mem_ctrl, const PPC_CPU_Config& config)
{
    if (!config.timebase_freq_hz || !config.bus_freq_hz || !config.core_freq_hz)
        ABORT_F("CPU clock frequencies must be non-zero");

    mem_ctrl_instance = mem_ctrl;

    int_pin = false;
    std::memset(&ppc_state, 0, sizeof(ppc_state));
    set_host_rounding_mode(0);

    // DPPC_PVR=<hex> overrides the machine's CPU model (testing hook, e.g. 000C0209 = MPC7400)
    uint32_t version = config.version;
    if (const char* pvr_env = getenv("DPPC_PVR")) {
        version = (uint32_t)strtoul(pvr_env, nullptr, 16);
        LOG_F(WARNING, "CPU PVR overridden: 0x%08X -> 0x%08X", config.version, version);
    }

    ppc_state.spr[SPR::PVR] = version;
    switch (version) {
    case PPC_VER::MPC603EV:
    case PPC_VER::MPC750:
        ppc_state.spr[SPR::HID1] = get_cpu_pll_value(config) << 28;
        break;
    default:
        break;
    }
    is_601 = (version >> 16) == 1;
    is_altivec = ppc_ver_has_altivec(version);
    if (is_altivec) {
        ppc_state.vscr = VSCR::NJ; // reset value per the MPC7400 manual
        ppc_state.spr[SPR::L2CR] = 0;
    }
    include_601 = config.include_601;
    ppc_pow_mode = PPCPowMode::None;
    ppc_pow_hid0_mask = 0;

    switch (version) {
    case PPC_VER::MPC603:
    case PPC_VER::MPC603E:
    case PPC_VER::MPC603EV:
    case PPC_VER::MPC750:
    case PPC_VER::MPC7400:
    case PPC_VER::MPC7410:
        // 603/7xx enter power-saving modes through HID0 doze/nap/sleep
        // bits selected before MSR[POW] is set.
        ppc_pow_mode = PPCPowMode::HID0;
        ppc_pow_hid0_mask = HID0_POWER_SAVE_MASK;
        break;
    case PPC_VER::MPC604:
    case PPC_VER::MPC604E:
        // 604-family processors use MSR[POW] directly.
        ppc_pow_mode = PPCPowMode::Unconditional;
        break;
    default:
        break;
    }

    initialize_ppc_opcode_table();

    // initialize emulator timers
    TimerManager::get_instance()->set_time_now_cb(&get_virt_time_ns);
    TimerManager::get_instance()->set_notify_changes_cb(&force_cycle_counter_reload);

    // initialize time base facility
#ifdef __APPLE__
    #ifdef USE_CLOCK_GETTIME_NSEC_NP
    #else
        mach_timebase_info(&timebase_info);
    #endif
#endif
    g_nanoseconds_base.store(cpu_now_ns(), std::memory_order_relaxed);
    g_virt_time = 0;
    g_instruction_period = g_cpu_timing_mode == PPC_CPU_TimingMode::PerMachine
        ? instruction_period_for_frequency(config.core_freq_hz)
        : FIXED_INSTRUCTION_PERIOD;

    tbr_wr_timestamp = 0;
    rtc_timestamp = 0;
    tbr_wr_value = 0;
    uint64_t tb_freq = config.timebase_freq_hz;
    if (is_601)
        tb_freq <<= 7;
    tbr_freq_shift = 0;
    uint64_t x;
    for (x = (tb_freq << 32) / NS_PER_SEC; x >> 32; x >>= 1)
        tbr_freq_shift++;
    tbr_freq_ghz = (uint32_t)x;
    tbr_period_ns = ((uint64_t)NS_PER_SEC << 32) / tb_freq;

    exec_flags = 0;
    exec_timer.store(false);

    dec_wr_value = 0;

#ifdef LOG_INSTRUCTIONS
    pcp = 0;
#endif

    uint32_t new_msr_val;
    if (is_601) {
        /* MPC601 sets MSR[ME] bit during hard reset / Power-On */
        new_msr_val = (MSR::ME + MSR::IP);
    } else {
        new_msr_val = MSR::IP;
        ppc_state.spr[SPR::DEC_S] = 0xFFFFFFFFUL;
        ppc_change_endian((new_msr_val & MSR::LE) != 0);
    }
    new_msr_val |= config.msr_set_bits;
    ppc_msr_did_change(0, new_msr_val, false);

    ppc_mmu_init();

    /* redirect code execution to reset vector */
    ppc_state.pc = 0xFFF00100;

    reset_idle_detector();

#ifdef CPU_PROFILING
    gProfilerObj->register_profile("PPC_CPU",
        std::unique_ptr<BaseProfile>(new CPUProfile()));
#endif

#ifdef LOG__doprnt
    if (!addr_doprint) {
        lookup_name_kernel("__doprnt", addr_doprint);
        try_doprint = (addr_doprint != 0);
    }
#endif
}

static map<string, int> SPRName2Num = {
    {"XER",    SPR::XER},       {"LR",     SPR::LR},    {"CTR",    SPR::CTR},
    {"DEC",    SPR::DEC_S},     {"PVR",    SPR::PVR},   {"SPRG0",  SPR::SPRG0},
    {"SPRG1",  SPR::SPRG1},     {"SPRG2",  SPR::SPRG2}, {"SPRG3",  SPR::SPRG3},
    {"SRR0",   SPR::SRR0},      {"SRR1",   SPR::SRR1},  {"IBAT0U", 528},
    {"IBAT0L", 529},            {"IBAT1U", 530},        {"IBAT1L", 531},
    {"IBAT2U", 532},            {"IBAT2L", 533},        {"IBAT3U", 534},
    {"IBAT3L", 535},            {"DBAT0U", 536},        {"DBAT0L", 537},
    {"DBAT1U", 538},            {"DBAT1L", 539},        {"DBAT2U", 540},
    {"DBAT2L", 541},            {"DBAT3U", 542},        {"DBAT3L", 543},
    {"HID0",   SPR::HID0},      {"HID1",   SPR::HID1},  {"IABR",   1010},
    {"DABR",   1013},           {"L2CR",   1017},       {"ICTC",   1019},
    {"THRM1",  SPR::THRM1},     {"THRM2",  SPR::THRM2}, {"THRM3",  SPR::THRM3},
    {"PIR",    1023},           {"TBL",    SPR::TBL_S}, {"TBU",    SPR::TBU_S},
    {"SDR1",   SPR::SDR1},      {"MQ",     SPR::MQ},    {"RTCU",   SPR::RTCU_S},
    {"RTCL",   SPR::RTCL_S},    {"DSISR",  SPR::DSISR}, {"DAR",    SPR::DAR},
    {"MMCR0",  SPR::MMCR0},     {"PMC1",   SPR::PMC1},  {"PMC2",   SPR::PMC2},
    {"SDA",    SPR::SDA},       {"SIA",    SPR::SIA},   {"MMCR1",  SPR::MMCR1},
    {"PMC3",   SPR::PMC3},      {"PMC4",   SPR::PMC4},  {"EAR",    SPR::EAR},

// get value from supervisor index same as we do for SPR268 and SPR269
    {"TBL_U",  SPR::TBL_S},     {"TBU_U",  SPR::TBU_S},
};

static uint64_t reg_op(string& reg_name, uint64_t val, bool is_write) {
    string reg_name_u, reg_num_str;
    unsigned reg_num;
    map<string, int>::iterator spr;

    if (reg_name.length() < 2)
        goto bail_out;

    reg_name_u = reg_name;

    /* convert reg_name string to uppercase */
    std::for_each(reg_name_u.begin(), reg_name_u.end(), [](char& c) {
        c = ::toupper(c);
    });

    try {
        if (reg_name_u == "PC") {
            if (is_write)
                ppc_state.pc = (uint32_t)val;
            return ppc_state.pc;
        }
        if (reg_name_u == "MSR") {
            if (is_write) {
                uint32_t old_msr_val = ppc_state.msr;
                uint32_t new_msr_val = (uint32_t)val;
                if (!is_601) {
                    ppc_change_endian((new_msr_val & MSR::LE) != 0);
                }
                ppc_msr_did_change(old_msr_val, new_msr_val, false);
            }
            return ppc_state.msr;
        }
        if (reg_name_u == "CR") {
            if (is_write)
                ppc_state.cr = (uint32_t)val;
            return ppc_state.cr;
        }
        if (reg_name_u == "FPSCR") {
            if (is_write)
                ppc_state.fpscr = (uint32_t)val;
            return ppc_state.fpscr;
        }
    } catch (...) {
    }

    try {
        if (reg_name_u.substr(0, 1) == "R") {
            reg_num_str = reg_name_u.substr(1);
            reg_num     = (unsigned)stoul(reg_num_str, NULL, 0);
            if (reg_num < 32) {
                if (is_write)
                    ppc_state.gpr[reg_num] = (uint32_t)val;
                return ppc_state.gpr[reg_num];
            }
        }
    } catch (...) {
    }

    try {
        if (reg_name_u.substr(0, 1) == "F") {
            reg_num_str = reg_name_u.substr(1);
            reg_num     = (unsigned)stoul(reg_num_str, NULL, 0);
            if (reg_num < 32) {
                if (is_write)
                    ppc_state.fpr[reg_num].int64_r = val;
                return ppc_state.fpr[reg_num].int64_r;
            }
        }
    } catch (...) {
    }

    try {
        if (reg_name_u.substr(0, 3) == "SPR") {
            reg_num_str = reg_name_u.substr(3);
            reg_num     = (unsigned)stoul(reg_num_str, NULL, 0);
            if (reg_num < 1024) {
                switch (reg_num) {
                case SPR::DEC_U  : reg_num = SPR::DEC_S  ; break;
                case SPR::RTCL_U : reg_num = SPR::RTCL_S ; break;
                case SPR::RTCU_U : reg_num = SPR::RTCU_S ; break;
                case SPR::TBL_U  : reg_num = SPR::TBL_S  ; break;
                case SPR::TBU_U  : reg_num = SPR::TBU_S  ; break;
                }
                if (is_write) {
                    ppc_state.spr[reg_num] = (uint32_t)val;
                    if (reg_num == SPR::HID0)
                        if (is_601) {
                            ppc_change_endian((val & 0x10000000) != 0);
                        }
                }
                return ppc_state.spr[reg_num];
            }
        }
    } catch (...) {
    }

    try {
        if (reg_name_u.substr(0, 2) == "SR") {
            reg_num_str = reg_name_u.substr(2);
            reg_num     = (unsigned)stoul(reg_num_str, NULL, 0);
            if (reg_num < 16) {
                if (is_write)
                    ppc_state.sr[reg_num] = (uint32_t)val;
                return ppc_state.sr[reg_num];
            }
        }
    } catch (...) {
    }

    try {
        spr = SPRName2Num.find(reg_name_u);
        if (spr != SPRName2Num.end()) {
            if (is_write)
                ppc_state.spr[spr->second] = (uint32_t)val;
            return ppc_state.spr[spr->second];
        }
    } catch (...) {
    }

bail_out:
    throw std::invalid_argument(string("Unknown register ") + reg_name);
}

uint64_t get_reg(string reg_name) {
    return reg_op(reg_name, 0, false);
}

void set_reg(string reg_name, uint64_t val) {
    reg_op(reg_name, val, true);
}
