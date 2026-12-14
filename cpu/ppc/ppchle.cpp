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

/** @file High-level emulation of hot guest library routines.

    BootX (the Mac OS X secondary loader) is built without optimisation and
    copies the kernel, kext cache and device tree with a byte-at-a-time
    memmove that costs ~18 guest instructions per byte; it is ~15% of the
    whole boot to the desktop. A relative "bl" into the BootX load area
    whose target matches that routine instruction-for-instruction is
    executed natively instead. The same is done for its byte-wise memset,
    strlen and strcmp (another ~4% between them).

    The same mechanism also covers strcmp in the Mach kernel and in
    libSystem (each several percent of the boot, mostly from KLD symbol
    lookup and CFString/dictionary work). Every "bl" and taken "bctrl"
    target is checked: hle_call() in ppcemu.h keeps a direct-mapped cache
    of targets known not to match, so most calls cost one compare, and a
    cached match is re-verified against the signature before each use so
    that code that is paged out or replaced is never misidentified.

    The routine is only replaced when every source and destination page is
    plain RAM, translatable with the current MMU context and the ranges do
    not overlap; otherwise the guest code runs as usual. Set DPPC_NO_HLE=1
    to disable.
*/

#include <core/memaccess.h>
#include <cpu/ppc/ppcemu.h>
#include <cpu/ppc/ppcmmu.h>
#include <devices/memctrl/memctrlbase.h>

#include <algorithm>
#include <cstdio>
#include <vector>
#include <cstdlib>
#include <cstring>

bool g_hle_enabled = std::getenv("DPPC_NO_HLE") == nullptr;

// BootX memmove(dst=r3, src=r4, len=r5), returns dst. Position independent.
static const uint32_t bootx_memmove_sig[] = {
    0xbfc1fff8, 0x9421ffc0, 0x7c3e0b78, 0x907e0058, 0x909e005c, 0x90be0060,
    0x801e005c, 0x901e0018, 0x801e0058, 0x901e001c, 0x38000000, 0x901e0020,
    0x38000001, 0x901e0024, 0x801e001c, 0x813e0018, 0x7c004840, 0x40810018,
    0x3800ffff, 0x901e0024, 0x813e0060, 0x3809ffff, 0x901e0020, 0x393e0060,
    0x81690000, 0x7d605b78, 0x396bffff, 0x91690000, 0x2c000000, 0x40820008,
    0x48000038, 0x801e001c, 0x817e0020, 0x7d205a14, 0x801e0018, 0x815e0020,
    0x7d605214, 0x880b0000, 0x98090000, 0x801e0020, 0x813e0024, 0x7c004a14,
    0x901e0020, 0x4bffffb0, 0x801e0058, 0x7c030378, 0x48000004, 0x80210000,
    0xbbc1fff8, 0x4e800020,
};

// BootX memset, 77 words
static const uint32_t bootx_memset_sig[] = {
    0xbfc1fff8, 0x9421ffd0, 0x7c3e0b78, 0x907e0048, 0x909e004c, 0x90be0050,
    0x813e004c, 0x5520063e, 0x3d200101, 0x61290101, 0x7c0049d6, 0x901e0018,
    0x801e0050, 0x2800001f, 0x41810040, 0x393e0050, 0x81690000, 0x7d605b78,
    0x396bffff, 0x91690000, 0x2c000000, 0x40820008, 0x4800001c, 0x813e0048,
    0x881e004f, 0x98090000, 0x39290001, 0x913e0048, 0x4bffffcc, 0x480000a8,
    0x813e0048, 0x552007be, 0x2c000000, 0x40820008, 0x48000028, 0x813e0050,
    0x3809ffff, 0x901e0050, 0x813e0048, 0x881e004f, 0x98090000, 0x39290001,
    0x913e0048, 0x4bffffcc, 0x801e0050, 0x28000003, 0x41810008, 0x48000028,
    0x813e0050, 0x3809fffc, 0x901e0050, 0x813e0048, 0x801e0018, 0x90090000,
    0x39290004, 0x913e0048, 0x4bffffd0, 0x393e0050, 0x81690000, 0x7d605b78,
    0x396bffff, 0x91690000, 0x2c000000, 0x40820008, 0x4800001c, 0x813e0048,
    0x881e004f, 0x98090000, 0x39290001, 0x913e0048, 0x4bffffcc, 0x801e0048,
    0x7c030378, 0x48000004, 0x80210000, 0xbbc1fff8, 0x4e800020,
};
// BootX strlen, 24 words
static const uint32_t bootx_strlen_sig[] = {
    0xbfc1fff8, 0x9421ffd0, 0x7c3e0b78, 0x907e0048, 0x38000000, 0x901e0018,
    0x813e0048, 0x89690000, 0x7d600774, 0x39290001, 0x913e0048, 0x2c000000,
    0x40820008, 0x48000014, 0x813e0018, 0x38090001, 0x901e0018, 0x4bffffd4,
    0x801e0018, 0x7c030378, 0x48000004, 0x80210000, 0xbbc1fff8, 0x4e800020,
};
// BootX strcmp, 39 words
static const uint32_t bootx_strcmp_sig[] = {
    0xbfc1fff8, 0x9421ffd0, 0x7c3e0b78, 0x907e0048, 0x909e004c, 0x813e0048,
    0x89690000, 0x7d600774, 0x2c000000, 0x41820028, 0x817e0048, 0x813e004c,
    0x896b0000, 0x7d600774, 0x89690000, 0x7d690774, 0x7c004800, 0x4182000c,
    0x48000004, 0x48000020, 0x813e0048, 0x38090001, 0x901e0048, 0x813e004c,
    0x38090001, 0x901e004c, 0x4bffffac, 0x813e0048, 0x89690000, 0x7d600774,
    0x813e004c, 0x89690000, 0x7d690774, 0x7c090050, 0x7c030378, 0x48000004,
    0x80210000, 0xbbc1fff8, 0x4e800020,
};

// Mac OS X 10.1 kernel strcmp (signed chars), 14 words
static const uint32_t kern_strcmp_sig[] = {
    0x88030000, 0x89240000, 0x38630001, 0x7c000774, 0x38840001, 0x7d290774,
    0x7c004800, 0x40820014, 0x2c000000, 0x4082ffdc, 0x38600000, 0x4e800020,
    0x7c690050, 0x4e800020,
};
// Mac OS X 10.1 libSystem strcmp (unsigned chars), 10 words
static const uint32_t libc_strcmp_sig[] = {
    0x7c651b78, 0x88650000, 0x38a50001, 0x2c830000, 0x88040000, 0x38840001,
    0x7c601851, 0x4da60020, 0x41a2ffe4, 0x4e800020,
};

enum : uint8_t { HLE_UNKNOWN = 0, HLE_NONE, HLE_MEMMOVE, HLE_MEMSET, HLE_STRLEN, HLE_STRCMP,
                 HLE_KSTRCMP, HLE_USTRCMP, HLE_QT_YUVS_ARGB32 };

// QuickTime 5 (Mac OS X 10.1) direct-to-screen blitter: scaled YUV 4:2:2 ("yuvs") to ARGB32.
// The whole 365-word leaf function; position independent.
static const uint32_t qt_yuvs_argb32_sig[] = {
    0x7C0802A6, 0xBDA1FFB4, 0x90010008, 0x80030000, 0x39E1FF78, 0x9001FF80, 0xA9030006, 0x9101FF84,
    0x81230008, 0x9121FF88, 0xA8030016, 0x8103000C, 0x9001FF8C, 0x81230028, 0x83030020, 0x81430024,
    0x9121FF90, 0xA963001A, 0x8123001C, 0x5560103A, 0x83830040, 0x8263002C, 0x7D204850, 0x82830030,
    0x2C0B0004, 0x82A30034, 0x82C30038, 0x9121FF98, 0x83C30010, 0x40810038, 0x57D2F7FE, 0x38000000,
    0x2C120000, 0x40810008, 0x20120002, 0x7C120378, 0x7C125850, 0x7C0B0734, 0x7D6E0E70, 0x556007FE,
    0x9001FF94, 0x39CEFFFF, 0x48000014, 0x39200000, 0x7D725B78, 0x9121FF94, 0x39C00000, 0x2C120000,
    0x39600001, 0x41810008, 0x39600000, 0x8001FF94, 0x39200001, 0x9121FF9C, 0x2C000000, 0x4181000C,
    0x38000000, 0x9001FF9C, 0x2C0E0000, 0x39200001, 0x9121FFA0, 0x4081000C, 0x38000000, 0x9001FFA0,
    0x3D380001, 0x3C000002, 0x7C090040, 0x4081000C, 0x7F170E70, 0x48000018, 0x2C180000, 0x3AE08000,
    0x4081000C, 0x3AE00000, 0x62F78000, 0x3D2A0001, 0x3C000002, 0x7C090040, 0x4081000C, 0x7D500E70,
    0x48000018, 0x2C0A0000, 0x3A008000, 0x4081000C, 0x3A000000, 0x62108000, 0x7D114378, 0x39400000,
    0x8101FF8C, 0x7C0A4000, 0x4080043C, 0x8121FF84, 0x2C8B0000, 0x55297820, 0x9121FFA4, 0x8101FF84,
    0x7E208670, 0x7D318214, 0x7D298670, 0x7D6041D6, 0x7C004800, 0x8121FF80, 0x7FA95A14, 0x3B5D0001,
    0x3B7D0003, 0x4082000C, 0x7EF9BB78, 0x48000018, 0x8001FFA4, 0x2C100000, 0x7F20B850, 0x40810008,
    0x7F370214, 0x8121FF90, 0x71480001, 0x8181FF88, 0x7E314A14, 0x40820014, 0x38000000, 0x39A00001,
    0x7C0803A6, 0x48000010, 0x39000001, 0x39A00000, 0x7D0803A6, 0x8121FFA0, 0x394A0001, 0x8001FF9C,
    0x9141FFA8, 0x2F890000, 0x2F000000, 0x418600B0, 0x2C120000, 0x408100A8, 0x7E4903A6, 0x7D6CCA14,
    0x7D808E70, 0x7D698E70, 0x5405103A, 0x5524103A, 0x7CFB28AE, 0x7D5B20AE, 0x7D808670, 0x7CDA28AE,
    0x7D6B8670, 0x7D3A20AE, 0x5405083C, 0x7D075214, 0x5564083C, 0x7C064A14, 0x7D084214, 0x7D200214,
    0x7D68B2AE, 0x7C69A2AE, 0x7D5D28AE, 0x7C1D20AE, 0x7C635A14, 0x7CE8AAAE, 0x7C0A0214, 0x7D099AAE,
    0x7D603A14, 0x7D201A14, 0x7C004214, 0x7CBC58AE, 0x7D3C48AE, 0x7CDC00AE, 0x54A0801E, 0x5529402E,
    0x7C004B78, 0x7C003378, 0x6400FF00, 0x901E0000, 0x3BDE0004, 0x7D8CC214, 0x4200FF64, 0x409E021C,
    0x7D6CCA14, 0x7D808E70, 0x7D698E70, 0x5405103A, 0x5524103A, 0x7D1B28AE, 0x7D5B20AE, 0x7D808670,
    0x7CFA28AE, 0x7D6B8670, 0x7D3A20AE, 0x5405083C, 0x7D085214, 0x5564083C, 0x7C074A14, 0x7D484214,
    0x7D000214, 0x7D3D20AE, 0x7C1D28AE, 0x7D8CC214, 0x7C68A2AE, 0x7D6AB2AE, 0x7C004A14, 0x7D2802A6,
    0x7CEAAAAE, 0x7C004A14, 0x7C635A14, 0x7D089AAE, 0x7D603A14, 0x7D201A14, 0x7CBC58AE, 0x7C004214,
    0x7D3C48AE, 0x7CDC00AE, 0x54A0801E, 0x5529402E, 0x7C004B78, 0x7C003378, 0x6400FF00, 0x900F0000,
    0x7C0CCA14, 0x7D898670, 0x7C008670, 0x5525083C, 0x5404083C, 0x7D3D28AE, 0x7C1D20AE, 0x7D8CC214,
    0x7D290214, 0x7C096A14, 0x7D603A14, 0x7D201A14, 0x7C004214, 0x7CBC58AE, 0x7D3C48AE, 0x7CDC00AE,
    0x54A0801E, 0x5529402E, 0x7C004B78, 0x7C003378, 0x6400FF00, 0x900F0004, 0x2C0E0000, 0x40810110,
    0x7DC903A6, 0x7D4CCA14, 0x7D808E70, 0x7D498E70, 0x5405103A, 0x5524103A, 0x7CFA28AE, 0x7D7B20AE,
    0x7D868670, 0x7D1B28AE, 0x7D4A8670, 0x7C1A20AE, 0x54C5083C, 0x7D085A14, 0xC801FF78, 0x7C070214,
    0x7D284214, 0x7C000214, 0x7D69B2AE, 0x7CE9AAAE, 0x5544083C, 0x7C7402AE, 0x7D8CC214, 0x7D1302AE,
    0xD81E0000, 0x7C635A14, 0x7C1D28AE, 0x3BDE0008, 0x7D3D20AE, 0x7C004A14, 0x7D2802A6, 0x7C004A14,
    0x7D603A14, 0x7D201A14, 0x7C004214, 0x7CBC58AE, 0x7D3C48AE, 0x7CDC00AE, 0x54A0801E, 0x5529402E,
    0x7C004B78, 0x7C003378, 0x6400FF00, 0x900F0000, 0x7C0CCA14, 0x7D898670, 0x7C008670, 0x5525083C,
    0x5404083C, 0x7D3D28AE, 0x7C1D20AE, 0x7D8CC214, 0x7D290214, 0x7C096A14, 0x7D603A14, 0x7D201A14,
    0x7C004214, 0x7CBC58AE, 0x7D3C48AE, 0x7CDC00AE, 0x54A0801E, 0x5529402E, 0x7C004B78, 0x7C003378,
    0x6400FF00, 0x900F0004, 0x4200FEFC, 0xC801FF78, 0xD81E0000, 0x3BDE0008, 0x419A00B4, 0x8001FF94,
    0x2C000000, 0x418200A8, 0x7C0903A6, 0x7D6CCA14, 0x7D808E70, 0x7D698E70, 0x5405103A, 0x5524103A,
    0x7CFB28AE, 0x7D5B20AE, 0x7D808670, 0x7CDA28AE, 0x7D6B8670, 0x7D3A20AE, 0x5405083C, 0x7D075214,
    0x5564083C, 0x7C064A14, 0x7D084214, 0x7D200214, 0x7D68B2AE, 0x7C69A2AE, 0x7D5D28AE, 0x7C1D20AE,
    0x7C635A14, 0x7CE8AAAE, 0x7C0A0214, 0x7D099AAE, 0x7D603A14, 0x7D201A14, 0x7C004214, 0x7CBC58AE,
    0x7D3C48AE, 0x7CDC00AE, 0x54A0801E, 0x5529402E, 0x7C004B78, 0x7C003378, 0x6400FF00, 0x901E0000,
    0x3BDE0004, 0x7D8CC214, 0x4200FF64, 0x8141FFA8, 0x8121FF8C, 0x8101FF98, 0x7C0A4800, 0x7FDE4214,
    0x4180FBDC, 0x80010008, 0x7C0803A6, 0xB9A1FFB4, 0x4E800020,
};

struct HleRoutine {
    uint8_t         kind;
    const uint32_t* sig;
    size_t          words;
};
static const HleRoutine hle_routines[] = {
    {HLE_MEMMOVE, bootx_memmove_sig, std::size(bootx_memmove_sig)},
    {HLE_MEMSET,  bootx_memset_sig,  std::size(bootx_memset_sig)},
    {HLE_STRLEN,  bootx_strlen_sig,  std::size(bootx_strlen_sig)},
    {HLE_STRCMP,  bootx_strcmp_sig,  std::size(bootx_strcmp_sig)},
    {HLE_KSTRCMP, kern_strcmp_sig,   std::size(kern_strcmp_sig)},
    {HLE_USTRCMP, libc_strcmp_sig,   std::size(libc_strcmp_sig)},
    {HLE_QT_YUVS_ARGB32, qt_yuvs_argb32_sig, std::size(qt_yuvs_argb32_sig)},
};

extern TLBEntry* pCurITLB1;   // ppcmmu.cpp
HleCacheEntry hle_cache[HLE_CACHE_SIZE];

// Host pointer for [va, va+len) within a single guest page, or nullptr when
// it is not plain RAM reachable through the current translation context.
static uint8_t* hle_host_ptr(uint32_t va, uint32_t len, bool is_write) {
#if !SUPPORTS_PPC_LITTLE_ENDIAN_MODE && !SUPPORTS_MEMORY_CTRL_ENDIAN_MODE
    // Fast path, as in mmu_read_vmem / mmu_write_vmem: the page is in the
    // primary DTLB (host memory only). The full translation below cost more
    // than short copies and compares themselves.
    const TLBEntry* e = &pCurDTLB1[(va >> PPC_PAGE_SIZE_BITS) & (PPC_TLB1_SIZE - 1)];
    if (e->tag == (va & PPC_PAGE_MASK)) {
        if (!is_write)
            return (uint8_t*)(e->host_va_offs_r + va);
        constexpr uint16_t ok = TLBFlags::PAGE_WRITABLE | TLBFlags::PTE_SET_C;
        // ROM pages redirect writes to a dummy page: leave those to the slow path
        if ((e->flags & ok) == ok && e->host_va_offs_w == e->host_va_offs_r)
            return (uint8_t*)(e->host_va_offs_w + va);
    }
#endif
    uint32_t pa;
    if (!mmu_translate_hle(va, pa, is_write))
        return nullptr;
    MapDmaResult res = mmu_map_dma_mem(pa, len, false, false, true);
    if (!res.host_va || !(res.type & RT_RAM))
        return nullptr;
    return res.host_va;
}

// Host pointer to the code at va up to the end of its page (nullptr when
// not plain RAM); avail receives the number of bytes available.
static const uint8_t* hle_code_ptr(uint32_t va, uint32_t& avail) {
    if (va & 3)
        return nullptr;
    avail = PPC_PAGE_SIZE - (va & (PPC_PAGE_SIZE - 1));
#if !SUPPORTS_PPC_LITTLE_ENDIAN_MODE && !SUPPORTS_MEMORY_CTRL_ENDIAN_MODE
    // code that is being called is normally in the primary ITLB
    const TLBEntry* e = &pCurITLB1[(va >> PPC_PAGE_SIZE_BITS) & (PPC_TLB1_SIZE - 1)];
    if (e->tag == (va & PPC_PAGE_MASK))
        return (const uint8_t*)(e->host_va_offs_r + va);
#endif
    return hle_host_ptr(va, avail, false);
}

static bool hle_sig_matches(const uint8_t* p, uint32_t avail, const HleRoutine& r) {
    if (r.words * 4 > avail)
        return false;
    for (size_t i = 0; i < r.words; i++)
        if (READ_DWORD_BE_A(p + i * 4) != r.sig[i])
            return false;
    return true;
}

static bool hle_memmove() {
    uint32_t dst = ppc_state.gpr[3];
    uint32_t src = ppc_state.gpr[4];
    uint32_t len = ppc_state.gpr[5];

    if (len > 0x10000000)
        return false;
    if (len && dst != src && dst < src + len && src < dst + len)
        return false; // overlapping: leave it to the guest code
    if (uint64_t(dst) + len > 0x100000000ULL || uint64_t(src) + len > 0x100000000ULL)
        return false;

    // Validate every page before touching anything so the copy either
    // happens completely or not at all.
    for (int pass = 0; pass < 2; pass++) {
        for (uint32_t off = 0; off < len;) {
            uint32_t s = src + off, d = dst + off;
            uint32_t chunk = std::min({len - off,
                PPC_PAGE_SIZE - (s & (PPC_PAGE_SIZE - 1)),
                PPC_PAGE_SIZE - (d & (PPC_PAGE_SIZE - 1))});
            uint8_t* hs = hle_host_ptr(s, chunk, false);
            uint8_t* hd = hle_host_ptr(d, chunk, true);
            if (!hs || !hd)
                return false; // only possible in pass 0
            if (pass)
                std::memmove(hd, hs, chunk);
            off += chunk;
        }
    }

    ppc_state.gpr[0] = dst;
    ppc_state.gpr[3] = dst;
    return true;
}

// memset(dst=r3, c=r4, len=r5); this implementation returns dst + len.
static bool hle_memset() {
    uint32_t dst = ppc_state.gpr[3];
    uint8_t  c   = uint8_t(ppc_state.gpr[4]);
    uint32_t len = ppc_state.gpr[5];

    if (len > 0x10000000 || uint64_t(dst) + len > 0x100000000ULL)
        return false;

    for (int pass = 0; pass < 2; pass++) {
        for (uint32_t off = 0; off < len;) {
            uint32_t d = dst + off;
            uint32_t chunk = std::min(len - off, PPC_PAGE_SIZE - (d & (PPC_PAGE_SIZE - 1)));
            uint8_t* hd = hle_host_ptr(d, chunk, true);
            if (!hd)
                return false; // only possible in pass 0
            if (pass)
                std::memset(hd, c, chunk);
            off += chunk;
        }
    }

    ppc_state.gpr[0] = dst + len;
    ppc_state.gpr[3] = dst + len;
    return true;
}

// Maps the guest page holding va (cached in page/page_va). Returns false
// when it is not plain RAM; string routines then bail out with no side
// effects.
static bool hle_string(uint32_t va, const uint8_t*& page, uint32_t& page_va) {
    if ((va & PPC_PAGE_MASK) != page_va || !page) {
        page_va = va & PPC_PAGE_MASK;
        page    = hle_host_ptr(page_va, PPC_PAGE_SIZE, false);
    }
    return page != nullptr;
}

static bool hle_strlen() {
    uint32_t s = ppc_state.gpr[3];
    const uint8_t* page = nullptr;
    uint32_t page_va = 0;
    uint32_t n = 0;
    for (;; n++) {
        if (n > 0x1000000 || !hle_string(s + n, page, page_va))
            return false;
        if (!page[(s + n) & (PPC_PAGE_SIZE - 1)])
            break;
    }
    ppc_state.gpr[0] = n;
    ppc_state.gpr[3] = n;
    return true;
}

// Byte-wise strcmp core: finds the first difference or terminator.
// Returns false (no side effects) if a string leaves plain RAM.
static bool hle_strcmp_scan(uint32_t s1, uint32_t s2, uint32_t& n, uint8_t& c1, uint8_t& c2) {
    const uint8_t *p1 = nullptr, *p2 = nullptr;
    uint32_t pv1 = 0, pv2 = 0;
    for (n = 0;; n++) {
        if (n > 0x1000000 || !hle_string(s1 + n, p1, pv1) || !hle_string(s2 + n, p2, pv2))
            return false;
        c1 = p1[(s1 + n) & (PPC_PAGE_SIZE - 1)];
        c2 = p2[(s2 + n) & (PPC_PAGE_SIZE - 1)];
        if (!c1 || c1 != c2)
            return true;
    }
}

// strcmp with signed char comparison, as compiled in BootX.
static bool hle_strcmp() {
    uint32_t n;
    uint8_t c1, c2;
    if (!hle_strcmp_scan(ppc_state.gpr[3], ppc_state.gpr[4], n, c1, c2))
        return false;
    ppc_state.gpr[0] = uint32_t(int32_t(int8_t(c1)) - int32_t(int8_t(c2)));
    ppc_state.gpr[3] = ppc_state.gpr[0];
    return true;
}

// Kernel strcmp: signed chars; leaves r0/r9 = last chars, r3/r4 advanced.
static bool hle_kstrcmp() {
    uint32_t n;
    uint8_t c1, c2;
    uint32_t s1 = ppc_state.gpr[3], s2 = ppc_state.gpr[4];
    if (!hle_strcmp_scan(s1, s2, n, c1, c2))
        return false;
    int32_t v1 = int8_t(c1), v2 = int8_t(c2);
    ppc_state.gpr[0] = uint32_t(v1);
    ppc_state.gpr[9] = uint32_t(v2);
    ppc_state.gpr[4] = s2 + n + 1;
    ppc_state.gpr[3] = (c1 == c2) ? 0 : uint32_t(v1 - v2);
    return true;
}

// libSystem strcmp: unsigned chars; r5/r4 advanced, r0 = last char of s2,
// cr0 from the subtraction, cr1 from comparing c1 with zero.
static bool hle_ustrcmp() {
    uint32_t n;
    uint8_t c1, c2;
    uint32_t s1 = ppc_state.gpr[3], s2 = ppc_state.gpr[4];
    if (!hle_strcmp_scan(s1, s2, n, c1, c2))
        return false;
    int32_t res = int32_t(c1) - int32_t(c2);
    ppc_state.gpr[0] = c2;
    ppc_state.gpr[3] = uint32_t(res);
    ppc_state.gpr[4] = s2 + n + 1;
    ppc_state.gpr[5] = s1 + n + 1;
    uint32_t so  = (ppc_state.spr[SPR::XER] >> 31) & 1;
    uint32_t cr0 = (res < 0 ? 8 : res > 0 ? 4 : 2) | so;
    uint32_t cr1 = (c1 ? 4 : 2) | so; // cmpwi cr1, c1, 0 (c1 >= 0)
    ppc_state.cr = (ppc_state.cr & 0x00FFFFFF) | (cr0 << 28) | (cr1 << 24);
    return true;
}

// --- QuickTime video blitter -------------------------------------------------
// In Millions of colours QuickTime converts and scales every decoded frame in
// software (the Rage Pro scaler is only used in Thousands); this routine is
// the largest single cost of playing a movie. It is a leaf function with one
// argument, a parameter block:
//   +00 source base (packed Y0 Cb Y1 Cr)   +06 source row bytes (s16)
//   +08 x start, +0C y start (16.16)       +10 destination pointer
//   +16 rows (s16)   +1A pixels per row (s16)   +1C destination row bytes
//   +20 x step, +24 y step (16.16, used for the half-step second tap)
//   +28 y increment per row
//   +2C..+38 four s16 tables indexed by 2 * (sum of two chroma samples):
//            Cb->blue, Cb->green, Cr->red, Cr->green
//   +40 clamp table indexed by (sum of two luma samples + chroma term)
// Each pixel averages two taps half a step apart (the second tap may be on
// the next source row); pixels are stored as 0xFFrrggbb. The implementation
// below performs the same arithmetic as the guest code, so the output is
// identical. Any page that is not plain RAM makes it give up before changing
// guest registers; the guest routine then runs and redraws everything.
namespace {
struct GuestPage {
    uint32_t va = 1;      // page base, 1 = none
    uint8_t* host = nullptr;
};
inline uint8_t* guest_byte(GuestPage& g, uint32_t va, bool is_write) {
    const uint32_t pg = va & PPC_PAGE_MASK;
    if (g.va != pg) [[unlikely]] {
        g.host = hle_host_ptr(pg, PPC_PAGE_SIZE, is_write);
        g.va   = g.host ? pg : 1;
        if (!g.host)
            return nullptr;
    }
    return g.host + (va & (PPC_PAGE_SIZE - 1));
}
bool g_hle_qt_verify = std::getenv("DPPC_HLE_VERIFY") != nullptr;
struct QtVerify { uint32_t dst = 0, rows = 0, width = 0, row_bytes = 0; std::vector<uint32_t> pix; } g_qt_verify;
uint64_t g_qt_calls, g_qt_bail, g_qt_vfy_bad, g_qt_vfy_ok;
}

static bool hle_qt_yuvs_argb32() {
    const uint32_t pb = ppc_state.gpr[3];
    GuestPage pbp;
    uint32_t prm[17];
    for (int i = 0; i < 17; i++) {
        uint32_t v = 0;
        for (int b = 0; b < 4; b++) {
            const uint8_t* p = guest_byte(pbp, pb + i * 4 + b, false);
            if (!p) return false;
            v = (v << 8) | *p;
        }
        prm[i] = v;
    }
    const uint32_t src      = prm[0];
    const int32_t  srb      = int16_t(prm[1]);
    const uint32_t x0       = prm[2];
    uint32_t       y        = prm[3];
    uint32_t       dst      = prm[4];
    const int32_t  rows     = int16_t(prm[5]);
    const int32_t  width    = int16_t(prm[6]);
    const uint32_t dst_rb   = prm[7];
    const uint32_t xstep    = prm[8];
    const uint32_t ystep    = prm[9];
    const uint32_t yinc     = prm[10];
    const uint32_t tab_cb_b = prm[11], tab_cb_g = prm[12], tab_cr_r = prm[13], tab_cr_g = prm[14];
    const uint32_t clamp    = prm[16];

    if (rows > 4096 || width > 4096)
        return false;
    g_qt_calls++;

    if (g_hle_qt_verify && g_qt_verify.dst) {
        // compare what this code produced last time with what the guest
        // routine (which ran afterwards) left in memory
        GuestPage vp; bool bad = false;
        size_t k = 0;
        for (uint32_t r = 0; r < g_qt_verify.rows && !bad; r++)
            for (uint32_t c = 0; c < g_qt_verify.width; c++, k++) {
                uint32_t v = 0;
                for (int b = 0; b < 4; b++) {
                    const uint8_t* p = guest_byte(vp, g_qt_verify.dst + r * g_qt_verify.row_bytes + c * 4 + b, false);
                    v = (v << 8) | (p ? *p : 0);
                }
                if (v != g_qt_verify.pix[k]) {
                    if (g_qt_vfy_bad < 20)
                        fprintf(stderr, "HLE QT verify: mismatch row %u col %u: native %08X guest %08X (%ux%u)\n",
                                r, c, g_qt_verify.pix[k], v, g_qt_verify.width, g_qt_verify.rows);
                    bad = true; break;
                }
            }
        (bad ? g_qt_vfy_bad : g_qt_vfy_ok)++;
        if (((g_qt_vfy_bad + g_qt_vfy_ok) % 200) == 0)
            fprintf(stderr, "HLE QT verify: %llu frames identical, %llu differ\n",
                    (unsigned long long)g_qt_vfy_ok, (unsigned long long)g_qt_vfy_bad);
        g_qt_verify.dst = 0;
    }

    // per-row segment sizes
    int32_t lead, pairs_m1, tail;
    if (width > 4) {
        lead = (dst >> 2) & 1;            // align the pair stores to 8 bytes
        const int32_t w = int16_t(width - lead);
        pairs_m1 = (w >> 1) - 1;
        tail     = w & 1;
    } else {
        lead = width; pairs_m1 = 0; tail = 0;
    }
    const bool do_pairs = pairs_m1 > 0;
    auto half_step = [](uint32_t step) -> uint32_t {
        if (step + 0x10000u > 0x20000u) return uint32_t(int32_t(step) >> 1);
        return int32_t(step) > 0 ? 0x8000u : 0xFFFF8000u;
    };
    const uint32_t xhalf = half_step(xstep), yhalf = half_step(ystep);
    const uint32_t row_skip = dst_rb - (uint32_t(width) << 2);
    const uint32_t next_row = uint32_t(srb) << 15;

    GuestPage pa, pb2, pt[4], pc, pd;   // source tap 1, tap 2, tables, clamp, destination
    bool ok = true;
#define QT_RD(g, va) ({ const uint8_t* p_ = guest_byte(g, (va), false); if (!p_) [[unlikely]] { ok = false; break; } *p_; })
#define QT_S16(g, va) ({ const uint32_t va_ = (va); int32_t(int16_t((uint32_t(QT_RD(g, va_)) << 8) | QT_RD(g, va_ + 1))); })

    std::vector<uint32_t>* vout = nullptr;
    if (g_hle_qt_verify && rows > 0 && width > 0) {
        g_qt_verify.pix.assign(size_t(rows) * width, 0);
        vout = &g_qt_verify.pix;
    }
    size_t vk = 0;

    for (int32_t row = 0; row < rows && ok; row++) {
        const int32_t yi = int32_t(y) >> 16, yj = int32_t(y + yhalf) >> 16;
        const uint32_t line = src + uint32_t(yi * srb);
        const uint32_t tap2 = yi == yj ? xhalf : (int32_t(yhalf) > 0 ? xhalf + next_row : xhalf - next_row);
        y += yinc;
        uint32_t x = x0;
        const uint32_t bias1 = row & 1, bias2 = bias1 ^ 1;
        int32_t cr_r = 0, cg = 0, cb_b = 0;
        uint32_t out = 0;

        // n pixels; pair = true: chroma is taken once for two pixels and the
        // luma sums get the alternating rounding bias
        auto run = [&](int32_t n, bool pair) {
            for (int32_t i = 0; i < n; i++) {
                do {
                    const uint32_t a = x, b = x + tap2;
                    if (!pair || !(i & 1)) {
                        const uint32_t iu = uint32_t(int32_t(a) >> 17) << 2, ju = uint32_t(int32_t(b) >> 17) << 2;
                        const uint32_t cr = (uint32_t(QT_RD(pa, line + 3 + iu)) + QT_RD(pb2, line + 3 + ju)) << 1;
                        const uint32_t cb = (uint32_t(QT_RD(pa, line + 1 + iu)) + QT_RD(pb2, line + 1 + ju)) << 1;
                        cg   = QT_S16(pt[3], tab_cr_g + cr) + QT_S16(pt[1], tab_cb_g + cb);
                        cr_r = QT_S16(pt[2], tab_cr_r + cr);
                        cb_b = QT_S16(pt[0], tab_cb_b + cb);
                    }
                    int32_t ys = int32_t(QT_RD(pa, line + (uint32_t(int32_t(a) >> 16) << 1))) +
                                 QT_RD(pb2, line + (uint32_t(int32_t(b) >> 16) << 1));
                    if (pair) ys += (i & 1) ? bias2 : bias1;
                    const uint32_t r = QT_RD(pc, clamp + uint32_t(ys + cr_r));
                    const uint32_t g = QT_RD(pc, clamp + uint32_t(ys + cg));
                    const uint32_t bl = QT_RD(pc, clamp + uint32_t(ys + cb_b));
                    out = 0xFF000000u | (r << 16) | (g << 8) | bl;
                    for (int k = 0; k < 4; k++) {
                        uint8_t* p = guest_byte(pd, dst + k, true);
                        if (!p) [[unlikely]] { ok = false; break; }
                        *p = uint8_t(out >> (24 - 8 * k));
                    }
                } while (0);
                if (!ok) return;
                if (vout) (*vout)[vk++] = out;
                dst += 4;
                x += xstep;
            }
        };
        if (lead > 0) run(lead, false);
        if (ok && do_pairs) run((pairs_m1 + 1) * 2, true);
        if (ok && tail > 0) run(tail, false);
        dst += row_skip;
    }
#undef QT_RD
#undef QT_S16
    if (!ok) {
        g_qt_bail++;
        g_qt_verify.dst = 0;
        return false;
    }
    if (g_hle_qt_verify) {
        // let the guest routine run as well; compared on the next call
        g_qt_verify.dst = rows > 0 && width > 0 ? prm[4] : 0;
        g_qt_verify.rows = rows; g_qt_verify.width = width; g_qt_verify.row_bytes = dst_rb;
        return false;
    }
    return true;
}

static uint8_t hle_identify(uint32_t target) {
    uint32_t avail;
    const uint8_t* p = hle_code_ptr(target, avail);
    if (!p)
        return HLE_NONE;
    uint32_t first = READ_DWORD_BE_A(p);
    for (const HleRoutine& r : hle_routines)
        if (first == r.sig[0] && hle_sig_matches(p, avail, r))
            return r.kind;
    return HLE_NONE;
}

static bool hle_still_matches(uint32_t target, uint8_t kind) {
    uint32_t avail;
    const uint8_t* p = hle_code_ptr(target, avail);
    if (!p)
        return false;
    for (const HleRoutine& r : hle_routines)
        if (r.kind == kind)
            return hle_sig_matches(p, avail, r);
    return false;
}

// Slow path of hle_call() (ppcemu.h): the target is not cached as "none".
// Returns true when the call was executed natively.
bool hle_try_call(uint32_t target) {
    HleCacheEntry& e = hle_cache[(target >> 2) & (HLE_CACHE_SIZE - 1)];
    if (e.addr != target || e.kind <= HLE_NONE) {
        // new target, or a "none" entry due for re-identification (the
        // memory may have been reused, e.g. a new process image)
        e.addr = target;
        e.kind = hle_identify(target);
        e.recheck = 255;
    } else if (!hle_still_matches(target, e.kind)) {
        // Code changed since the match was cached.
        e.kind = HLE_NONE;
        e.recheck = 255;
    }

    switch (e.kind) {
    case HLE_MEMMOVE: return hle_memmove();
    case HLE_MEMSET:  return hle_memset();
    case HLE_STRLEN:  return hle_strlen();
    case HLE_STRCMP:  return hle_strcmp();
    case HLE_KSTRCMP: return hle_kstrcmp();
    case HLE_USTRCMP: return hle_ustrcmp();
    case HLE_QT_YUVS_ARGB32: return hle_qt_yuvs_argb32();
    default:          return false;
    }
}

// ---------------------------------------------------------------------------
// Loop-level HLE. Two guest loops carry nearly all the work of playing a
// QuickTime movie in Millions of colours on Mac OS X 10.1 (in Thousands the
// guest uses the Rage Pro's scaler instead):
//   - QuickTime's scaled YUV 4:2:0 -> ARGB32 blitter (two pixels a pass)
//   - CoreGraphics' compositor copying four opaque pixels a pass
// The block dispatcher tags a block that starts such a loop (matched by its
// instruction words) and calls hle_loop_run() instead of interpreting it.
// Each pass below performs the same loads, arithmetic and stores as the
// guest instructions and leaves every register, CR field and stack slot as
// the guest code would, and reports the exact number of instructions it
// stands for, so emulated time advances identically. A pass that would touch
// anything but plain mapped RAM is not started: the interpreter runs it.
static const uint32_t qt_movie_loop_sig[] = {   // 85 words
    0x72A00008, 0x560EF0BE, 0x7D598A2E, 0x7C929800, 0x7DF18214, 0x40820028, 0x38110020, 0x7D9870AE,
    0x7C19022C, 0x7C190214, 0x7DB770AE, 0x55EFE8FE, 0x7D7A822E, 0x7DEFB214, 0x48000038, 0x72A00010,
    0x7D9870AE, 0x55EFE8FE, 0x7DB770AE, 0x7DEFB214, 0x7D7A822E, 0x380F0020, 0x40820010, 0x7C17022C,
    0x7C170214, 0x4800000C, 0x7C18022C, 0x7C180214, 0x7DD878AE, 0x7D4A1A14, 0x7DF778AE, 0x7D6B5214,
    0x7D8C7214, 0x41A4001C, 0x8241FF60, 0x80A1FF58, 0x7E522A14, 0x38A50011, 0x70A5007F, 0x90A1FF58,
    0x7D8C6214, 0x7DAD7A14, 0x7C9E62AE, 0x7DAD6A14, 0x7D1C6AAE, 0x7CFB6AAE, 0x7D3D62AE, 0x7D082214,
    0xA2140004, 0x7C8B3A14, 0xA2340006, 0x7CAB4214, 0x7C5F20AE, 0x7CCB4A14, 0x88720001, 0x7CBF28AE,
    0x3C42FF00, 0x7D598A2E, 0x7CDF30AE, 0x50A2442E, 0x7D7A822E, 0x50C2821E, 0x7D4A1A14, 0x9041FFA0,
    0x7D6B5214, 0x7C8B3A14, 0x7CAB4214, 0x7C5F20AE, 0x7CCB4A14, 0x7CBF28AE, 0x3A940008, 0x7CDF30AE,
    0x3C42FF00, 0xA2140000, 0x50A2442E, 0x3A520004, 0x50C2821E, 0x9041FFA4, 0xA2340002, 0xC801FFA0,
    0x88720000, 0x7C0000AE, 0xDC150008, 0x4200FEB4, 0x4BFFFE6C,
};
static const uint32_t cg_copy_head_sig[] = {   // 15 words
    0x80E10018, 0x7CE73B79, 0x90E1FFA4, 0x418209A4, 0x8101FFA4, 0x8168000C, 0x280B000F, 0x41810980,
    0x3D3F0000, 0x556B103A, 0x39290090, 0x7C0B482E, 0x7D204A14, 0x7D2903A6, 0x4E800420,
};
static const uint32_t cg_copy_load_sig[] = {   // 23 words
    0x80C1FFA4, 0x38000030, 0x80E1FF68, 0x81260018, 0x54EB103A, 0x7FC9582E, 0x7D295A14, 0x81A90004,
    0x57CB000E, 0x82490008, 0x51ABC21E, 0x81C9000C, 0x524B842E, 0x51CB463E, 0x7C09022C, 0x2C0B0000,
    0x41820120, 0x81010024, 0x7D6058F8, 0x2C88000C, 0x4086000C, 0x2C000000, 0x41821178,
};
static const uint32_t cg_copy_store_sig[] = {   // 11 words
    0x8161001C, 0x93CB0000, 0x83A1FF68, 0x3BBD0004, 0x93A1FF68, 0x91AB0004, 0x924B0008, 0x91CB000C,
    0x396B0010, 0x9161001C, 0x480007D0,
};
static const uint32_t cg_copy_next_sig[] = {   // 4 words
    0x8121FF68, 0x81410020, 0x7C095000, 0x4180DDF0,
};

extern bool disable_branch_folding;   // ppcopcodes.cpp
static const uint32_t hle_loops_mask = [] {
    if (std::getenv("DPPC_NO_HLE_LOOPS")) return 0UL;
    const char* e = std::getenv("DPPC_HLE_LOOPS");
    return e ? std::strtoul(e, nullptr, 0) : 3UL;
}();
// DPPC_HLE_VERIFY (with --deterministic): predict one pass, let the
// interpreter run it, and compare registers and memory afterwards.
static const bool hle_loop_verify = std::getenv("DPPC_HLE_VERIFY") != nullptr;

static bool hle_words_match(const uint8_t* p, const uint32_t* sig, size_t words) {
    for (size_t i = 0; i < words; i++)
        if (READ_DWORD_BE_A(p + i * 4) != sig[i])
            return false;
    return true;
}
template <size_t N> static bool hle_words_match(const uint8_t* p, const uint32_t (&sig)[N]) {
    return hle_words_match(p, sig, N);
}

// offsets of the compositor loop's other blocks from its head
constexpr uint32_t CG_TABLE = 0x3C, CG_LOAD = 0x83C, CG_STORE = 0x1A0C, CG_NEXT = 0x2204, CG_EXIT = 0x2214;

// Called when a block is decoded; code points at its first instruction.
uint8_t hle_loop_identify(uint32_t pc, const uint8_t* code) {
    if (!g_hle_enabled || !hle_loops_mask)
        return HLE_LOOP_NONE;
    const uint32_t first = READ_DWORD_BE_A(code), room = PPC_PAGE_SIZE - (pc & (PPC_PAGE_SIZE - 1));
    if (first == qt_movie_loop_sig[0] && (hle_loops_mask & 1)) {
        if (sizeof(qt_movie_loop_sig) <= room && hle_words_match(code, qt_movie_loop_sig))
            return HLE_LOOP_QT_MOVIE;
    } else if (first == cg_copy_head_sig[0] && (hle_loops_mask & 2)) {
        // head and load blocks share the page (and so the block's validity)
        if (CG_LOAD + sizeof(cg_copy_load_sig) <= room && hle_words_match(code, cg_copy_head_sig) &&
            hle_words_match(code + CG_LOAD, cg_copy_load_sig))
            return HLE_LOOP_CG_COPY;
    }
    return HLE_LOOP_NONE;
}

namespace {
struct LoopStore { uint32_t va, val; };
struct LoopVerify {
    bool     pending = false;
    uint8_t  kind = 0;
    uint32_t pc = 0, next = 0, count = 0;
    uint64_t t0 = 0;
    uint32_t gpr[32]; uint32_t gmask = 0;
    uint32_t ctr = 0, cr = 0; uint64_t f0 = 0; bool has_f0 = false;
    LoopStore st[8]; unsigned nst = 0;
    uint64_t ok = 0, bad = 0, skipped = 0;
} g_lv;

inline uint32_t cr_cmp(int32_t a, int32_t b) {
    return (a < b ? 8U : a > b ? 4U : 2U) | (ppc_state.spr[SPR::XER] >> 31);
}

void loop_verify_check(uint32_t pc, uint64_t now, uint64_t period) {
    LoopVerify& v = g_lv;
    v.pending = false;
    if (pc != v.next || now - v.t0 != uint64_t(v.count) * period) {
        v.skipped++;   // left the loop, or an exception intervened
        return;
    }
    bool good = true;
    for (unsigned r = 0; r < 32; r++)
        if ((v.gmask >> r & 1) && ppc_state.gpr[r] != v.gpr[r]) {
            good = false;
            if (v.bad < 20) fprintf(stderr, "HLELOOP %u MISMATCH r%u guest=%08X native=%08X\n", v.kind, r, ppc_state.gpr[r], v.gpr[r]);
        }
    if (ppc_state.spr[SPR::CTR] != v.ctr) {
        good = false;
        if (v.bad < 20) fprintf(stderr, "HLELOOP %u MISMATCH ctr guest=%08X native=%08X\n", v.kind, ppc_state.spr[SPR::CTR], v.ctr);
    }
    if ((ppc_state.cr ^ v.cr) & 0xFF000000UL) {
        good = false;
        if (v.bad < 20) fprintf(stderr, "HLELOOP %u MISMATCH cr guest=%08X native=%08X\n", v.kind, ppc_state.cr, v.cr);
    }
    if (v.has_f0 && ppc_state.fpr[0].int64_r != v.f0) {
        good = false;
        if (v.bad < 20) fprintf(stderr, "HLELOOP %u MISMATCH f0\n", v.kind);
    }
    for (unsigned i = 0; i < v.nst; i++) {
        const uint8_t* p = hle_host_ptr(v.st[i].va, 4, false);
        const uint32_t got = p ? READ_DWORD_BE_U(p) : ~v.st[i].val;
        if (got != v.st[i].val) {
            good = false;
            if (v.bad < 20) fprintf(stderr, "HLELOOP %u MISMATCH mem[%08X] guest=%08X native=%08X\n", v.kind, v.st[i].va, got, v.st[i].val);
        }
    }
    (good ? v.ok : v.bad)++;
    if (!((v.ok + v.bad) & 0xFFFFF) || (!good && v.bad < 20))
        fprintf(stderr, "HLELOOP verify: ok=%llu bad=%llu skipped=%llu\n",
            (unsigned long long)v.ok, (unsigned long long)v.bad, (unsigned long long)v.skipped);
}

// A load that is not from the loop's own stack slots: bails out of the pass
// when the address is not plain RAM, straddles a page, or lies in the slots
// whose stores this pass defers (xlo/xlen describe them, widened by 7).
#define LP_PTR(g, va, len) ({ const uint32_t a_ = (va); \
    if (uint32_t(a_ - xlo) < xlen || (a_ & (PPC_PAGE_SIZE - 1)) > PPC_PAGE_SIZE - (len)) [[unlikely]] goto bail; \
    const uint8_t* p_ = guest_byte(g, a_, false); if (!p_) [[unlikely]] goto bail; p_; })
#define LP_U8(g, va)  uint32_t(*LP_PTR(g, va, 1))
#define LP_U16(g, va) uint32_t(READ_WORD_BE_U(LP_PTR(g, va, 2)))
#define LP_S16(g, va) uint32_t(int32_t(int16_t(READ_WORD_BE_U(LP_PTR(g, va, 2)))))
#define LP_U32(g, va) uint32_t(READ_DWORD_BE_U(LP_PTR(g, va, 4)))

// QuickTime: scaled YUV 4:2:0 -> ARGB32, two pixels a pass (bdnz loop).
uint32_t loop_qt_movie(uint32_t pc, uint32_t budget, uint64_t now) {
    if (!(ppc_state.msr & MSR::FP) || !(ppc_state.msr & MSR::DR))
        return 0;   // the pass loads f0: let the guest take its FP-unavailable trap
    const uint32_t* const gpr = ppc_state.gpr;
    const uint32_t r1 = gpr[1], r19 = gpr[19], r22 = gpr[22], r23 = gpr[23], r24 = gpr[24], r25 = gpr[25],
        r26 = gpr[26], r27 = gpr[27], r28 = gpr[28], r29 = gpr[29], r30 = gpr[30], r31 = gpr[31];
    if (r1 & 3)
        return 0;
    // stack slots: -0xA0 dither base, -0xA8 dither phase, -0x60/-0x5C the pixel pair
    const uint8_t* const pA0 = hle_host_ptr(r1 - 0xA0, 4, false);
    uint8_t* const pA8 = hle_host_ptr(r1 - 0xA8, 4, true);
    uint8_t* const p60 = hle_host_ptr(r1 - 0x60, 4, true);
    uint8_t* const p5C = hle_host_ptr(r1 - 0x5C, 4, true);
    if (!pA0 || !pA8 || !p60 || !p5C)
        return 0;
    const uint32_t xlo = r1 - 0xA8 - 7, xlen = 0x50 + 7;

    struct St {
        uint32_t r0, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15, r16, r17, r18, r20, r21;
        uint32_t ctr, cr0v, c1a, c1b;
        uint64_t f0;
    } c;   // state after the last completed pass
    c.r3 = gpr[3]; c.r16 = gpr[16]; c.r17 = gpr[17]; c.r18 = gpr[18]; c.r20 = gpr[20]; c.r21 = gpr[21];
    c.ctr = ppc_state.spr[SPR::CTR];
    GuestPage gy1, gy2, gu, gv, gu2, gv2, g27, g28, g29, g30, gcl, gof, gdi, gtouch, gdst;
    uint32_t used = 0, passes = 0;
    const bool verify = hle_loop_verify;

    while (used + 73 <= budget) {
        St s = c;
        uint32_t n, cr0v, wrap_val = 0;
        bool wrapped = false;
        s.r0 = s.r21 & 8; cr0v = s.r0;
        s.r14 = s.r16 >> 2;
        s.r10 = LP_U16(gy1, r25 + s.r17);
        s.c1a = s.r18; s.c1b = r19;
        s.r15 = s.r17 + s.r16;
        if (!s.r0) {
            s.r0 = s.r17 + 0x20;
            s.r12 = LP_U8(gu, r24 + s.r14);
            s.r0 = r25 + s.r0;
            s.r13 = LP_U8(gv, r23 + s.r14);
            s.r15 >>= 3;
            s.r11 = LP_U16(gy2, r26 + s.r16);
            s.r15 += r22;
            n = 6 + 9;
        } else {
            s.r0 = s.r21 & 0x10; cr0v = s.r0;
            s.r12 = LP_U8(gu, r24 + s.r14);
            s.r15 >>= 3;
            s.r13 = LP_U8(gv, r23 + s.r14);
            s.r15 += r22;
            s.r11 = LP_U16(gy2, r26 + s.r16);
            if (!s.r0) { s.r0 = r23 + s.r15 + 0x20; n = 6 + 8 + 3; }
            else       { s.r0 = r24 + s.r15 + 0x20; n = 6 + 8 + 2; }
        }
        s.r14 = LP_U8(gu2, r24 + s.r15);
        s.r10 += s.r3;
        s.r15 = LP_U8(gv2, r23 + s.r15);
        s.r11 += s.r10;
        s.r12 += s.r14;
        n += 6;
        if (!(int32_t(s.r18) < int32_t(r19))) {
            // end of the dither row: restart it at the next phase
            s.r18 = READ_DWORD_BE_A(pA0);
            s.r5  = READ_DWORD_BE_A(pA8);
            s.r18 += s.r5;
            s.r5 = (s.r5 + 0x11) & 0x7F; cr0v = s.r5;
            wrapped = true; wrap_val = s.r5;
            n += 6;
        }
        s.r12 += s.r12;
        s.r13 += s.r15;
        s.r4 = LP_S16(g30, r30 + s.r12);
        s.r13 += s.r13;
        s.r8 = LP_S16(g28, r28 + s.r13);
        s.r7 = LP_S16(g27, r27 + s.r13);
        s.r9 = LP_S16(g29, r29 + s.r12);
        s.r8 += s.r4;
        s.r16 = LP_U16(gof, s.r20 + 4);
        s.r4 = s.r11 + s.r7;
        s.r17 = LP_U16(gof, s.r20 + 6);
        s.r5 = s.r11 + s.r8;
        s.r2 = LP_U8(gcl, r31 + s.r4);
        s.r6 = s.r11 + s.r9;
        s.r3 = LP_U8(gdi, s.r18 + 1);
        s.r5 = LP_U8(gcl, r31 + s.r5);
        s.r2 += 0xFF000000UL;
        s.r10 = LP_U16(gy1, r25 + s.r17);
        s.r6 = LP_U8(gcl, r31 + s.r6);
        s.r2 = (s.r2 & ~0x0000FF00UL) | ((s.r5 << 8) & 0x0000FF00UL);
        s.r11 = LP_U16(gy2, r26 + s.r16);
        s.r2 = (s.r2 & ~0x00FF0000UL) | ((s.r6 << 16) & 0x00FF0000UL);
        s.r10 += s.r3;
        const uint32_t pix0 = s.r2;
        s.r11 += s.r10;
        s.r4 = s.r11 + s.r7;
        s.r5 = s.r11 + s.r8;
        s.r2 = LP_U8(gcl, r31 + s.r4);
        s.r6 = s.r11 + s.r9;
        s.r5 = LP_U8(gcl, r31 + s.r5);
        s.r20 += 8;
        s.r6 = LP_U8(gcl, r31 + s.r6);
        s.r2 += 0xFF000000UL;
        s.r16 = LP_U16(gof, s.r20);
        s.r2 = (s.r2 & ~0x0000FF00UL) | ((s.r5 << 8) & 0x0000FF00UL);
        s.r18 += 4;
        s.r2 = (s.r2 & ~0x00FF0000UL) | ((s.r6 << 16) & 0x00FF0000UL);
        const uint32_t pix1 = s.r2;
        s.r17 = LP_U16(gof, s.r20 + 2);
        s.f0 = (uint64_t(pix0) << 32) | pix1;
        s.r3 = LP_U8(gdi, s.r18);
        s.r0 = LP_U8(gtouch, s.r0);
        s.r21 += 8;
        {
            const uint32_t a_ = s.r21;
            if (uint32_t(a_ - xlo) < xlen || (a_ & (PPC_PAGE_SIZE - 1)) > PPC_PAGE_SIZE - 8) [[unlikely]] goto bail;
            uint8_t* const d = guest_byte(gdst, a_, true);
            if (!d) [[unlikely]] goto bail;
            s.ctr--;
            s.cr0v = cr0v;
            n += 44;
            // taken conditional branches cost no emulated time (branch folding)
            if (!disable_branch_folding)
                n -= ((s.r21 - 8) & 8 ? ((s.r21 - 8) & 0x10 ? 2 : 1) : 0) + !wrapped + (s.ctr != 0);
            if (verify) {
                LoopVerify& v = g_lv;
                v.pending = true; v.kind = HLE_LOOP_QT_MOVIE; v.pc = pc; v.count = n; v.t0 = now;
                v.next = s.ctr ? pc : pc + 0x150;
                v.gmask = 0x0037FFFD;   // r0, r2-r18, r20, r21
                v.gpr[0] = s.r0; v.gpr[2] = s.r2; v.gpr[3] = s.r3; v.gpr[4] = s.r4; v.gpr[5] = s.r5; v.gpr[6] = s.r6;
                v.gpr[7] = s.r7; v.gpr[8] = s.r8; v.gpr[9] = s.r9; v.gpr[10] = s.r10; v.gpr[11] = s.r11; v.gpr[12] = s.r12;
                v.gpr[13] = s.r13; v.gpr[14] = s.r14; v.gpr[15] = s.r15; v.gpr[16] = s.r16; v.gpr[17] = s.r17;
                v.gpr[18] = s.r18; v.gpr[20] = s.r20; v.gpr[21] = s.r21;
                v.ctr = s.ctr;
                v.cr = ((int32_t(cr0v) < 0 ? 8U : cr0v ? 4U : 2U) | (ppc_state.spr[SPR::XER] >> 31)) << 28 |
                       cr_cmp(int32_t(s.c1a), int32_t(s.c1b)) << 24;
                v.f0 = s.f0; v.has_f0 = true;
                v.nst = 0;
                if (wrapped) v.st[v.nst++] = {r1 - 0xA8, wrap_val};
                v.st[v.nst++] = {r1 - 0x60, pix0};
                v.st[v.nst++] = {r1 - 0x5C, pix1};
                v.st[v.nst++] = {s.r21, pix0};
                v.st[v.nst++] = {s.r21 + 4, pix1};
                return 0;
            }
            if (wrapped) WRITE_DWORD_BE_A(pA8, wrap_val);
            WRITE_DWORD_BE_U(d, pix0);
            WRITE_DWORD_BE_U(d + 4, pix1);
        }
        c = s;
        used += n;
        passes++;
        if (!c.ctr)
            break;
    }
bail:
    if (!passes)
        return 0;
    uint32_t* const w = ppc_state.gpr;
    w[0] = c.r0; w[2] = c.r2; w[3] = c.r3; w[4] = c.r4; w[5] = c.r5; w[6] = c.r6; w[7] = c.r7; w[8] = c.r8;
    w[9] = c.r9; w[10] = c.r10; w[11] = c.r11; w[12] = c.r12; w[13] = c.r13; w[14] = c.r14; w[15] = c.r15;
    w[16] = c.r16; w[17] = c.r17; w[18] = c.r18; w[20] = c.r20; w[21] = c.r21;
    ppc_state.spr[SPR::CTR] = c.ctr;
    ppc_state.cr = (ppc_state.cr & 0x00FFFFFFUL) |
        ((int32_t(c.cr0v) < 0 ? 8U : c.cr0v ? 4U : 2U) | (ppc_state.spr[SPR::XER] >> 31)) << 28 |
        cr_cmp(int32_t(c.c1a), int32_t(c.c1b)) << 24;
    ppc_state.fpr[0].int64_r = c.f0;
    WRITE_DWORD_BE_A(p60, uint32_t(c.f0 >> 32));
    WRITE_DWORD_BE_A(p5C, uint32_t(c.f0));
    ppc_next_instruction_address = c.ctr ? pc : pc + 0x150;
    return used;
}

// CoreGraphics compositor: copy four opaque 32-bit pixels a pass.
uint32_t loop_cg_copy(uint32_t pc, const uint8_t* code, uint32_t budget, uint64_t now) {
    if (!(ppc_state.msr & MSR::DR))
        return 0;
    const uint32_t r1 = ppc_state.gpr[1];
    if ((r1 & 3) || ppc_state.gpr[31] + 0x90 != pc + CG_TABLE)
        return 0;
    {   // the store and loop-end blocks live on other pages: check them each time
        uint32_t avail;
        const uint8_t* p = hle_code_ptr(pc + CG_STORE, avail);
        if (!p || avail < sizeof(cg_copy_store_sig) || !hle_words_match(p, cg_copy_store_sig))
            return 0;
        p = hle_code_ptr(pc + CG_NEXT, avail);
        if (!p || avail < sizeof(cg_copy_next_sig) || !hle_words_match(p, cg_copy_next_sig))
            return 0;
    }
    // stack slots: 0x18 source descriptor, 0x1C destination, 0x20 limit,
    // 0x24 mode, -0x98 pixel index, -0x5C descriptor copy
    const uint8_t* const p18 = hle_host_ptr(r1 + 0x18, 4, false);
    uint8_t* const p1C = hle_host_ptr(r1 + 0x1C, 4, true);
    const uint8_t* const p20 = hle_host_ptr(r1 + 0x20, 4, false);
    const uint8_t* const p24 = hle_host_ptr(r1 + 0x24, 4, false);
    uint8_t* const p98 = hle_host_ptr(r1 - 0x98, 4, true);
    uint8_t* const p5C = hle_host_ptr(r1 - 0x5C, 4, true);
    if (!p18 || !p1C || !p20 || !p24 || !p98 || !p5C)
        return 0;
    const uint32_t xlo = r1 - 0x98 - 7, xlen = 0x98 + 0x28 + 7;

    struct St { uint32_t desc, idx, lim, dst, w0, w1, w2, w3; } c{};
    GuestPage gdesc, gsrc, gdst;
    uint32_t used = 0, passes = 0;
    bool more = true;
    const bool verify = hle_loop_verify;

    while (more && used + 53 <= budget) {
        St s;
        s.desc = READ_DWORD_BE_A(p18);
        if (!s.desc) goto bail;
        const uint32_t type = LP_U32(gdesc, s.desc + 0xC);
        if (type > 15 || READ_DWORD_BE_A(code + CG_TABLE + type * 4) != CG_LOAD - CG_TABLE) goto bail;
        s.idx = READ_DWORD_BE_A(p98);
        const uint32_t sp = LP_U32(gdesc, s.desc + 0x18) + (s.idx << 2);
        s.w0 = LP_U32(gsrc, sp);
        s.w1 = LP_U32(gsrc, sp + 4);
        s.w2 = LP_U32(gsrc, sp + 8);
        s.w3 = LP_U32(gsrc, sp + 12);
        if ((s.w0 & s.w1 & s.w2 & s.w3) < 0xFF000000UL) goto bail;   // not all opaque
        if (READ_DWORD_BE_A(p24) != 0xC) goto bail;
        const uint32_t dst = READ_DWORD_BE_A(p1C);
        if (uint32_t(dst - (xlo - 9)) < xlen + 9 || (dst & 3)) goto bail;
        uint8_t* d[4];
        for (unsigned k = 0; k < 4; k++)
            if (!(d[k] = guest_byte(gdst, dst + 4 * k, true))) goto bail;
        s.lim = READ_DWORD_BE_A(p20);
        s.idx += 4;
        s.dst = dst + 0x10;
        more = int32_t(s.idx) < int32_t(s.lim);
        // 53 instructions; taken conditional branches cost no emulated time
        const uint32_t n = 53 - (disable_branch_folding ? 0 : 1 + more);
        if (verify) {
            LoopVerify& v = g_lv;
            v.pending = true; v.kind = HLE_LOOP_CG_COPY; v.pc = pc; v.count = n; v.t0 = now;
            v.next = more ? pc : pc + CG_EXIT;
            v.gmask = 1U << 0 | 1U << 6 | 1U << 7 | 1U << 8 | 1U << 9 | 1U << 10 | 1U << 11 | 1U << 13 | 1U << 14 |
                      1U << 18 | 1U << 29 | 1U << 30;
            v.gpr[0] = 0; v.gpr[6] = s.desc; v.gpr[7] = s.idx - 4; v.gpr[8] = 0xC; v.gpr[9] = s.idx; v.gpr[10] = s.lim;
            v.gpr[11] = s.dst; v.gpr[13] = s.w1; v.gpr[14] = s.w3; v.gpr[18] = s.w2; v.gpr[29] = s.idx; v.gpr[30] = s.w0;
            v.ctr = pc + CG_LOAD;
            v.cr = cr_cmp(int32_t(s.idx), int32_t(s.lim)) << 28 | (2U | (ppc_state.spr[SPR::XER] >> 31)) << 24;
            v.has_f0 = false;
            v.nst = 0;
            v.st[v.nst++] = {r1 - 0x5C, s.desc};
            v.st[v.nst++] = {r1 - 0x98, s.idx};
            v.st[v.nst++] = {r1 + 0x1C, s.dst};
            v.st[v.nst++] = {dst, s.w0};
            v.st[v.nst++] = {dst + 4, s.w1};
            v.st[v.nst++] = {dst + 8, s.w2};
            v.st[v.nst++] = {dst + 12, s.w3};
            return 0;
        }
        WRITE_DWORD_BE_A(d[0], s.w0);
        WRITE_DWORD_BE_A(d[1], s.w1);
        WRITE_DWORD_BE_A(d[2], s.w2);
        WRITE_DWORD_BE_A(d[3], s.w3);
        WRITE_DWORD_BE_A(p98, s.idx);
        WRITE_DWORD_BE_A(p1C, s.dst);
        c = s;
        used += n;
        passes++;
    }
bail:
    if (!passes)
        return 0;
    uint32_t* const w = ppc_state.gpr;
    w[0] = 0; w[6] = c.desc; w[7] = c.idx - 4; w[8] = 0xC; w[9] = c.idx; w[10] = c.lim; w[11] = c.dst;
    w[13] = c.w1; w[14] = c.w3; w[18] = c.w2; w[29] = c.idx; w[30] = c.w0;
    ppc_state.spr[SPR::CTR] = pc + CG_LOAD;
    ppc_state.cr = (ppc_state.cr & 0x00FFFFFFUL) | cr_cmp(int32_t(c.idx), int32_t(c.lim)) << 28 |
        (2U | (ppc_state.spr[SPR::XER] >> 31)) << 24;
    WRITE_DWORD_BE_A(p5C, c.desc);
    ppc_next_instruction_address = int32_t(c.idx) < int32_t(c.lim) ? pc : pc + CG_EXIT;
    return used;
}
#undef LP_PTR
#undef LP_U8
#undef LP_U16
#undef LP_S16
#undef LP_U32
}

// Run passes of the loop whose head block is at pc (code: its host address)
// for at most `budget` guest instructions. Returns the number of
// instructions the passes stand for, with ppc_next_instruction_address set
// to where the guest continues, or 0 when nothing was done (the caller then
// interprets the block). now/period: emulated time, for DPPC_HLE_VERIFY.
uint32_t hle_loop_run(uint8_t kind, uint32_t pc, const uint8_t* code, uint32_t budget, uint64_t now, uint64_t period) {
    if (hle_loop_verify) [[unlikely]] {
        if (!period)
            return 0;   // verification needs instruction-counted time
        if (g_lv.pending)
            loop_verify_check(pc, now, period);
    }
    switch (kind) {
    case HLE_LOOP_QT_MOVIE: return loop_qt_movie(pc, budget, now);
    case HLE_LOOP_CG_COPY:  return loop_cg_copy(pc, code, budget, now);
    default:                return 0;
    }
}

void hle_reset() {
    std::memset(hle_cache, 0, sizeof(hle_cache));
}
