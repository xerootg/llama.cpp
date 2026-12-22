// The alignment that the prefill bank's landing area forces on a group of the expert store's bank, by
// llama_moe_cache_landing_align. With the prefill bank on, the landing area is the tail of the group's region, one more
// stretch of slots after the zero record, and is mapped from a shared file. The kernel takes that mapping only at a
// page-aligned address and rounds its length up to whole pages: so the slot stride, which sets the landing area's
// offset, and the landing area's size have to be multiples of the system page size.
//
// Before the rule both were padded to 4096 alone. On a host whose page size is larger the store then aborted at start
// whenever the prefill bank was on ("failed to allocate ... of host cache: Invalid argument"): the landing area began
// between pages. The stride rows marked regression are that case and fail on the old rule. Had the kernel taken that
// offset, the rounded-up mapping would have covered the pages after the region as well: the size rows fail on the old
// rule too. A size that already is a multiple of the page size gains no padding, a store alignment above the page size
// is kept, and without the prefill bank the page size changes nothing.
//
// CI machines have 4 KiB pages, where the old rule was harmless: hence the page sizes in the rows, not only this
// host's.

#include "ggml.h"
#include "llama-moe-cache.h"

#include <cstdint>
#include <cstdio>
#include <string>
#if defined(__linux__)
#include <unistd.h>
#endif

int main() {
    constexpr size_t KiB4  = 4096;
    constexpr size_t KiB16 = 16384;
    constexpr size_t KiB64 = 65536;
    constexpr size_t MiB2  = 2u << 20;
    size_t checks = 0;
    size_t failed = 0;
    auto check = [&](bool ok, const std::string & what) {
        ++checks;
        if (!ok) {
            ++failed;
            printf("FAILED %s\n", what.c_str());
        }
    };

    // 1. the slot stride: the store pads the record to this alignment
    struct stride_row {
        size_t       store_align;
        bool         prefill_bank;
        size_t       page;
        size_t       record;
        const char * what;
    };
    const stride_row strides[] = {
        { KiB4, true,  KiB64, 331776,   "stride, regression: a 324 KiB record on a 64 KiB-page host" },
        { KiB4, true,  KiB64, 16777232, "stride, regression: a 16 MiB record 16 bytes over, on a 64 KiB-page host" },
        { KiB4, true,  KiB16, 331776,   "stride, regression: a 324 KiB record on a 16 KiB-page host" },
        { KiB4, true,  KiB4,  331776,   "stride, a 4 KiB-page host" },
        { KiB4, true,  KiB64, 16777216, "stride, a record that is a multiple of the page size" },
        { KiB4, true,  KiB64, 2752512,  "stride, a 2-bit part's record, a multiple of 64 KiB" },
        { KiB4, false, KiB64, 331776,   "stride, no prefill bank" },
        { KiB4, false, KiB64, 16777232, "stride, no prefill bank, a 16 MiB record 16 bytes over" },
        { MiB2, true,  KiB64, 331776,   "stride, a bank on huge pages keeps its 2 MiB alignment, a multiple of the page size" },
        { MiB2, false, KiB4,  331776,   "stride, a bank on huge pages without the prefill bank" },
    };
    for (const stride_row & r : strides) {
        const size_t align  = llama_moe_cache_landing_align(r.prefill_bank, r.store_align, r.page);
        const size_t stride = GGML_PAD(r.record, align);
        const std::string what(r.what);
        check(stride >= r.record && stride % align == 0, what + ": a multiple of the alignment, not below the record");
        if (r.prefill_bank) {
            check(stride % r.page == 0, what + ": a multiple of the page size");
            if (r.record % r.page == 0) {
                check(stride == r.record, what + ": gains no padding");
            }
        } else {
            check(align == r.store_align && stride == GGML_PAD(r.record, r.store_align), what + ": the store's alignment alone");
        }
    }

    // 2. the landing area's size: the store pads the prefill slots' strides and 512 bytes to this alignment
    struct size_row {
        size_t       page;
        int32_t      prefill_slots;
        size_t       stride;
        bool         regression;
        const char * what;
    };
    const size_row sizes[] = {
        { KiB64, 64, 393216,   true,  "size, regression: 64 slots of 384 KiB on a 64 KiB-page host" },
        { KiB64, 32, 16777216, true,  "size, regression: 32 slots of 16 MiB on a 64 KiB-page host" },
        { KiB16, 8,  344064,   true,  "size, regression: 8 slots of 336 KiB on a 16 KiB-page host" },
        { KiB4,  64, 331776,   false, "size, a 4 KiB-page host" },
    };
    for (const size_row & r : sizes) {
        const size_t need  = (size_t) r.prefill_slots*r.stride + 512;
        const size_t align = llama_moe_cache_landing_align(true, KiB4, r.page);
        const size_t bytes = GGML_PAD(need, align);
        const std::string what(r.what);
        check(bytes >= need && bytes % r.page == 0 && bytes - need < align, what + ": a whole number of pages, the next one at most");
        if (r.regression) {
            check(GGML_PAD(need, KiB4) % r.page != 0, what + ": the old padding to 4096 alone was not a whole number of pages");
        }
    }

    // 3. the region as the store lays it out: the slots, padded to the store's alignment, then the landing area. The
    //    mapping has to start at a page boundary and, rounded up to whole pages, to end with the region.
    struct region_row {
        size_t  store_align;
        size_t  page;
        size_t  record;
        int32_t n_slots;
        int32_t prefill_slots;
    };
    const region_row regions[] = {
        { KiB4, KiB64, 331776,   64,   32 },
        { KiB4, KiB64, 331776,   28,   32 },
        { KiB4, KiB64, 331776,   12,   32 },
        { KiB4, KiB64, 2752512,  1000, 256 },
        { KiB4, KiB64, 16777232, 2000, 256 },
        { KiB4, KiB16, 331776,   12,   32 },
        { KiB4, KiB4,  331776,   28,   32 },
        { MiB2, KiB64, 331776,   64,   32 },
    };
    for (const region_row & r : regions) {
        const size_t stride        = GGML_PAD(r.record, llama_moe_cache_landing_align(true, r.store_align, r.page));
        const size_t landing_off   = GGML_PAD(stride*((size_t) r.n_slots + 1), r.store_align);
        const size_t landing_bytes = GGML_PAD((size_t) r.prefill_slots*stride + 512, llama_moe_cache_landing_align(true, KiB4, r.page));
        const size_t region        = landing_off + landing_bytes;
        const size_t mapped        = (region - landing_off + r.page - 1)/r.page*r.page;
        const std::string what = "region, page " + std::to_string(r.page) + ", " + std::to_string(r.n_slots) + " slots, record " + std::to_string(r.record) + ": ";
        check(landing_off % r.page == 0, what + "the mapping starts at a page boundary");
        check(landing_off + mapped == region, what + "rounded up to whole pages, the mapping ends with the region");
    }

    // 4. the block size: the store pads the stride further, by whole alignment steps, until it is a multiple of every
    //    part's block size. With the prefill bank on a step is a whole page, so a block size with prime factors that
    //    do not all divide the page size costs pages: on a 64 KiB-page host Q4_K (144-byte blocks) takes the stride to
    //    a multiple of 9 pages, Q6_K (210) of 105 and Q8_K (292) of 73. These rows pin that price of the landing area.
    struct block_row {
        size_t       page;
        size_t       block;
        int64_t      pages; // the stride of a 324 KiB record, in pages
        const char * what;
    };
    const block_row blocks[] = {
        { KiB64, 144, 9,   "block size, Q4_K on a 64 KiB-page host" },
        { KiB64, 210, 105, "block size, Q6_K on a 64 KiB-page host" },
        { KiB64, 292, 73,  "block size, Q8_K on a 64 KiB-page host" },
        { KiB4,  144, 81,  "block size, Q4_K on a 4 KiB-page host: the record needs no step" },
    };
    for (const block_row & r : blocks) {
        const size_t align  = llama_moe_cache_landing_align(true, KiB4, r.page);
        size_t       stride = GGML_PAD((size_t) 331776, align);
        while (stride % r.block != 0) {
            stride += align;
        }
        const std::string what(r.what);
        check(stride % r.page == 0 && stride % r.block == 0, what + ": a multiple of the page size and of the block size");
        check(stride == (size_t) r.pages*r.page, what + ": the stride is " + std::to_string(r.pages) + " pages, got " + std::to_string(stride/r.page));
    }

    // 5. this host's own page size
#if defined(__linux__)
    {
        const long page = sysconf(_SC_PAGESIZE);
        check(page > 0, "this host's page size is known");
        const size_t host = page > 0 ? (size_t) page : KiB4;
        for (const size_t record : { (size_t) 331776, (size_t) 16777232, (size_t) 2752512 }) {
            const size_t stride = GGML_PAD(record, llama_moe_cache_landing_align(true, KiB4, host));
            check(stride % host == 0, "this host: the slot stride is a multiple of its page size");
            const size_t bytes = GGML_PAD(64*stride + 512, llama_moe_cache_landing_align(true, KiB4, host));
            check(bytes % host == 0, "this host: the landing area's size is a multiple of its page size");
        }
    }
#endif

    if (failed == 0) {
        printf("test-moe-landing-align: OK, %zu checks\n", checks);
        return 0;
    }
    printf("test-moe-landing-align: FAILED (%zu of %zu checks)\n", failed, checks);
    return 1;
}
