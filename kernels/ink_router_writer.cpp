// Inkling decode MoE router + routing — writer. Every core: arrive at core 0 once its partial logits (CB 4) exist;
// wait for the final round (core 0 has read every partial). Core 0: the K experts with the largest s + bias (ties:
// lowest id), weights s_i / sum(s) * KSCALE -> IDS (uint16 row-major [1,1,1,K]) and WCOL ([1,K,1,1] bf16, value at
// [0, 0] of tile k).  CT: accessors IDS, WCOL.  RT: 0 ids, 1 wcol, 2 tiles, 3 K, 4 KSCALE (float bits), 5 is core 0,
// 6 core 0 x, 7 core 0 y, 8 T (tokens: rows 0..T-1 -> IDS [1,1,1,T*K] (token t at t*K), WCOL page t*K + k)
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

FORCE_INLINE uint32_t elem_off(uint32_t r, uint32_t c) {
    return ((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15);
}

void kernel_main() {
    constexpr auto aI = TensorAccessorArgs<0>();
    constexpr auto aW = TensorAccessorArgs<aI.next_compile_time_args_offset()>();
    const auto sI = TensorAccessor(aI, get_arg_val<uint32_t>(0));
    const auto sW = TensorAccessor(aW, get_arg_val<uint32_t>(1));
    const uint32_t nt = get_arg_val<uint32_t>(2), K = get_arg_val<uint32_t>(3);
    const uint32_t route = get_arg_val<uint32_t>(5);
    {
        CircularBuffer cpa(4);
        cpa.wait_front(1);
        noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(6), get_arg_val<uint32_t>(7), get_semaphore(0)), 1);
        noc_async_atomic_barrier();
        if (!route) {
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);
            cpa.pop_front(1);
            return;
        }
        cpa.pop_front(1);
    }
    const uint32_t kbits = get_arg_val<uint32_t>(4);
    Noc noc;
    CircularBuffer cs(2), csb(3), cscr(7);
    cs.wait_front(nt);
    csb.wait_front(nt);
    volatile tt_l1_ptr uint32_t* S = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cs.get_read_ptr());
    volatile tt_l1_ptr uint32_t* SB = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(csb.get_read_ptr());
    const uint32_t E = nt * 32;
    const uint32_t T = get_arg_val<uint32_t>(8);  // tokens (rows 0..T-1 of the logits; a verify step)
    float ks;
    __builtin_memcpy(&ks, &kbits, 4);
    cscr.reserve_back(1);
    const uint32_t base = cscr.get_write_ptr();
    volatile tt_l1_ptr uint16_t* ids = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base);
    for (uint32_t t = 0; t < T; ++t) {
        // top K by key, descending, ties: lowest id first (one pass, insertion into the sorted list)
        uint32_t sel[16], sk[16];
        uint32_t n = 0;
        for (uint32_t e = 0; e < E; ++e) {
            const uint32_t b = SB[(e >> 5) * 1024 + elem_off(t, e & 31)];
            const uint32_t k = (b & 0x80000000u) ? ~b : (b | 0x80000000u);  // order-preserving
            if (n == K && k <= sk[K - 1]) continue;
            uint32_t i = n < K ? n++ : K - 1;
            while (i > 0 && sk[i - 1] < k) {  // strictly smaller move down: equal keys keep their (lower id) place
                sk[i] = sk[i - 1];
                sel[i] = sel[i - 1];
                --i;
            }
            sk[i] = k;
            sel[i] = e;
        }
        float sv[16];
        float sum = 0.0f;
        for (uint32_t k = 0; k < K; ++k) {
            uint32_t sbits = S[(sel[k] >> 5) * 1024 + elem_off(t, sel[k] & 31)];
            __builtin_memcpy(&sv[k], &sbits, 4);
            sum += sv[k];
        }
        const float norm = ks / sum;
        for (uint32_t k = 0; k < K; ++k) ids[t * K + k] = (uint16_t)sel[k];
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t off = (T * K * 2 + 63) / 64 * 64 + (t * K + k) * 32;  // after the ids
            volatile tt_l1_ptr uint16_t* row = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + off);
            float w = sv[k] * norm;
            uint32_t wb;
            __builtin_memcpy(&wb, &w, 4);
            wb += 0x7FFFu + ((wb >> 16) & 1u);  // round to nearest even
            row[0] = (uint16_t)(wb >> 16);
            for (uint32_t i = 1; i < 16; ++i) row[i] = 0;
            noc.async_write(cscr, sW, 32, {.offset_bytes = off}, {.page_id = t * K + k});
        }
    }
    noc.async_write(cscr, sI, T * K * 2, {.offset_bytes = 0}, {.page_id = 0});
    noc.async_write_barrier();
    cs.pop_front(nt);
    csb.pop_front(nt);
}
