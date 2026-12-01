// Inkling decode: short conv + residual — writer: out tiles (CB 16) to OUT, new history tiles (CB 17) to HIST.
// CT: accessors OUT (L1), HIST (DRAM).  RT: 0 out, 1 hist, 2 j0, 3 NT, 4 token t, 5 tokens T (> 1: a verify step), 6 column tiles of a history slot, 7 the history bank
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr auto aO = TensorAccessorArgs<0>();
    constexpr auto aH = TensorAccessorArgs<aO.next_compile_time_args_offset()>();
    const auto sO = TensorAccessor(aO, get_arg_val<uint32_t>(0));
    const auto sH = TensorAccessor(aH, get_arg_val<uint32_t>(1));
    const uint32_t j0 = get_arg_val<uint32_t>(2), NT = get_arg_val<uint32_t>(3);
    const uint32_t tok = get_arg_val<uint32_t>(4), ntok = get_arg_val<uint32_t>(5);
    Noc noc;
    CircularBuffer co(16), chn(17);
    if (ntok > 1) {  // per tile j: row 0 of token t's result -> row t of a staged tile (rows >= T zero), written
        // whole (one writer per tile: OUT may be DRAM); each token's new history -> slot (first + t) of the bank
        volatile tt_l1_ptr uint32_t* ws = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
        noc_semaphore_wait_min(ws, 1);
        const uint32_t w0 = *ws - 1, CTA = get_arg_val<uint32_t>(6);  // slots >= 1: the bank's rows 32 (s - 1)..
        const auto sHb = TensorAccessor(aH, get_arg_val<uint32_t>(7));
        CircularBuffer cst(18);
        cst.reserve_back(1);
        const uint32_t st = cst.get_write_ptr();
        for (uint32_t j = 0; j < NT; ++j) {
            volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(st);
            for (uint32_t i = 0; i < 512; ++i) z[i] = 0;
            for (uint32_t t = 0; t < ntok; ++t) {
                co.wait_front(1);
                for (uint32_t f = 0; f < 2; ++f) {
                    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                        st + (((t >> 4) * 2 + f) * 256 + (t & 15) * 16) * 2);
                    volatile tt_l1_ptr uint32_t* src =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(co.get_read_ptr() + f * 512);
                    for (uint32_t i = 0; i < 8; ++i) d[i] = src[i];
                }
                chn.wait_front(1);
                noc.async_write(chn, sHb, 2048, {.offset_bytes = 0}, {.page_id = (w0 + t - 1) * CTA + j0 + j});
                noc.async_write_barrier();
                co.pop_front(1);
                chn.pop_front(1);
            }
            noc_async_write(st, sO.get_noc_addr(j0 + j), 2048);
            noc.async_write_barrier();
        }
        return;
    }
    for (uint32_t j = 0; j < NT; ++j) {
        co.wait_front(1);
        noc.async_write(co, sO, 2048, {.offset_bytes = 0}, {.page_id = j0 + j});
        chn.wait_front(1);
        noc.async_write(chn, sH, 2048, {.offset_bytes = 0}, {.page_id = j0 + j});
        noc.async_write_barrier();
        co.pop_front(1);
        chn.pop_front(1);
    }
}
