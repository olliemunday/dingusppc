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

/** @file PowerPC Memory Management Unit definitions. */

#ifndef PPCMMU_H
#define PPCMMU_H

#include <cinttypes>
#include <functional>
#include <core/memaccess.h>

class MMIODevice;

/* Uncomment this to exhaustive MMU integrity checks. */
//#define MMU_INTEGRITY_CHECKS
/* Uncomment this to track changes to MMU mode. */
//#define DBG_MMU_MODE_CHANGE

/** generic PowerPC BAT descriptor (MMU internal state) */
typedef struct PPC_BAT_entry {
    bool        valid;   /* BAT entry valid for MPC601 */
    uint8_t     access;  /* copy of Vs | Vp bits */
    uint8_t     prot;    /* copy of PP bits */
    uint32_t    phys_hi; /* high-order bits for physical address generation */
    uint32_t    hi_mask; /* mask for high-order logical address bits */
    uint32_t    bepi;    /* copy of Block effective page index */
} PPC_BAT_entry;

/** Block address translation types. */
enum BATType : int {
    IBAT,
    DBAT
};

/** TLB types. */
enum TLBType : int {
    ITLB,
    DTLB
};

/** Result of the block address translation. */
typedef struct BATResult {
    bool        hit;
    uint8_t     prot;
    uint32_t    phys;
} BATResult;

/** Result of the page address translation. */
typedef struct PATResult {
    uint32_t    phys;
    uint8_t     prot;
    uint8_t     pte_c_status; // status of the C bit of the PTE
} PATResult;

/** DMA memory mapping result. */
typedef struct MapDmaResult {
    uint32_t    type;
    uint32_t    size;
    bool        is_writable;
    // for memory regions
    uint8_t*    host_va;
    // for MMIO regions
    MMIODevice* dev_obj;
    uint32_t    dev_base;
} MapDmaResult;

constexpr uint32_t PPC_PAGE_SIZE_BITS = 12;
constexpr uint32_t PPC_PAGE_SIZE      = (1 << PPC_PAGE_SIZE_BITS);
constexpr uint32_t PPC_PAGE_MASK      = ~(PPC_PAGE_SIZE - 1);

#if 0
    typedef std::function<void(uint32_t bat_reg)> BatUpdateCallback;
#else
    typedef void (*BatUpdateCallback)(uint32_t bat_reg);
#endif
extern BatUpdateCallback ibat_update;
extern BatUpdateCallback dbat_update;

extern PPC_BAT_entry ibat_array[4];
extern PPC_BAT_entry dbat_array[4];

extern MapDmaResult mmu_map_dma_mem(uint32_t addr, uint32_t size,
    bool allow_mmio = false, bool allow_partial = false, bool is_dbg = false);

extern uint8_t CurITLBMode;
extern uint8_t CurDTLBMode;

extern void mmu_change_mode(void);
extern void mmu_pat_ctx_changed();
extern void tlb_flush_all_pat();
extern void mmu_flush_all_tlbs();
extern void mmu_dcbz(uint32_t opcode, uint32_t guest_va);

extern uint64_t mem_read_dbg(uint32_t virt_addr, uint32_t size);
extern void mem_write_dbg(uint32_t virt_addr, uint64_t value, int size);
uint8_t *mmu_translate_imem(uint32_t vaddr, uint32_t *paddr = nullptr);
bool mmu_translate_dbg(uint32_t guest_va, uint32_t &guest_pa, int is_write = 0);
bool mmu_translate_hle(uint32_t guest_va, uint32_t &guest_pa, bool is_write);

struct AddressMapEntry;

enum TLBFlags : uint16_t {
    PAGE_MEM      = 1 << 0, // memory page backed by host memory
    PAGE_IO       = 1 << 1, // memory mapped I/O page
    PAGE_NOPHYS   = 1 << 2, // no physical storage for this page (unmapped)
    TLBE_FROM_BAT = 1 << 3, // TLB entry has been translated with BAT
    TLBE_FROM_PAT = 1 << 4, // TLB entry has been translated with PAT
    PAGE_WRITABLE = 1 << 5, // page is writable
    PTE_SET_C     = 1 << 6, // tells if C bit of the PTE needs to be updated
    TLBE_CTX_TRACKED = 1 << 7, // entry pointer is in gTrackedIEntries or gTrackedDEntries
};

constexpr uint16_t TLBE_FROM_TRANSLATION =
    TLBFlags::TLBE_FROM_BAT | TLBFlags::TLBE_FROM_PAT;

typedef struct TLBEntry {
    uint32_t    tag;
    uint16_t    flags;
    uint16_t    lru_bits;
    union {
        struct { // for memory pages
            int64_t host_va_offs_r;
            int64_t host_va_offs_w;
        };
        struct { // for MMIO pages
            AddressMapEntry*    rgn_desc;
            int64_t             dev_base_va;
        };
    };
    uint32_t phys_tag;
    uint32_t reserved;
} TLBEntry;

constexpr uint32_t PPC_TLB1_SIZE = 4096;
extern TLBEntry *pCurDTLB1; // current primary DTLB

template <class T>
extern T mmu_read_vmem_slow(uint32_t opcode, uint32_t guest_va);
template <class T>
extern void mmu_write_vmem_slow(uint32_t opcode, uint32_t guest_va, T value);

// Fast-path hit test. Wasm loads/stores take any alignment, so there the
// test is "the access's last byte is in this entry's page" (an access that
// crosses into the next page compares against that page's tag, which this
// direct-mapped entry cannot hold). Elsewhere only aligned accesses hit.
#ifdef __EMSCRIPTEN__
#define MMU_FAST_HIT(e, va, T) ((e)->tag == (((va) + uint32_t(sizeof(T) - 1)) & PPC_PAGE_MASK))
#else
#define MMU_FAST_HIT(e, va, T) ((e)->tag == ((va) & PPC_PAGE_MASK) && !((va) & (sizeof(T) - 1)))
#endif

// Inline fast path: aligned access to a page in the primary DTLB (always
// host memory; MMIO pages are never promoted there). Everything else,
// including the write-protection and PTE.C checks, takes the full path.
template <class T>
inline T mmu_read_vmem(uint32_t opcode, uint32_t guest_va) {
#if !SUPPORTS_PPC_LITTLE_ENDIAN_MODE && !SUPPORTS_MEMORY_CTRL_ENDIAN_MODE
    const TLBEntry *e = &pCurDTLB1[(guest_va >> PPC_PAGE_SIZE_BITS) & (PPC_TLB1_SIZE - 1)];
    if (MMU_FAST_HIT(e, guest_va, T)) [[likely]] {
        const uint8_t *p = (const uint8_t *)(e->host_va_offs_r + guest_va);
        if constexpr (sizeof(T) == 1) return *p;
        else if constexpr (sizeof(T) == 2) return (T)READ_WORD_BE_A(p);
        else if constexpr (sizeof(T) == 4) return (T)READ_DWORD_BE_A(p);
        else return (T)READ_QWORD_BE_A(p);
    }
#endif
    return mmu_read_vmem_slow<T>(opcode, guest_va);
}

template <class T>
inline void mmu_write_vmem(uint32_t opcode, uint32_t guest_va, T value) {
#if !SUPPORTS_PPC_LITTLE_ENDIAN_MODE && !SUPPORTS_MEMORY_CTRL_ENDIAN_MODE
    const TLBEntry *e = &pCurDTLB1[(guest_va >> PPC_PAGE_SIZE_BITS) & (PPC_TLB1_SIZE - 1)];
    constexpr uint16_t ok = TLBFlags::PAGE_WRITABLE | TLBFlags::PTE_SET_C;
    if (MMU_FAST_HIT(e, guest_va, T) && (e->flags & ok) == ok) [[likely]] {
        uint8_t *p = (uint8_t *)(e->host_va_offs_w + guest_va);
        if constexpr (sizeof(T) == 1) *p = (uint8_t)value;
        else if constexpr (sizeof(T) == 2) WRITE_WORD_BE_A(p, (uint16_t)value);
        else if constexpr (sizeof(T) == 4) WRITE_DWORD_BE_A(p, (uint32_t)value);
        else WRITE_QWORD_BE_A(p, (uint64_t)value);
        return;
    }
#endif
    mmu_write_vmem_slow<T>(opcode, guest_va, value);
}

#endif    // PPCMMU_H
