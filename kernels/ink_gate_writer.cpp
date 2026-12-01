// Inkling message gate in one program — writer: arrive at core 0 once this core's partials (CB 4) exist; the CPT
// output tiles -> OUT; a final arrival + wait keeps CB 4 alive until every core has read it.
// CT: accessor OUT.  RT: 0 out, 1 j0, 2 CPT, 3 RT, 4 core 0 x, 5 core 0 y, 6 output row (0: whole tiles; else
//     row 0 of the result goes to that row of OUT, L1), 7 NG, 8.. (out, row) of each gate, then T, RSTEP
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr auto aO = TensorAccessorArgs<0>();
    const uint32_t j0 = get_arg_val<uint32_t>(1), CPT = get_arg_val<uint32_t>(2), RT = get_arg_val<uint32_t>(3);
    const uint32_t NG = get_arg_val<uint32_t>(7);
    const uint64_t arrive = get_noc_addr(get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(5), get_semaphore(0));
    volatile tt_l1_ptr uint32_t* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    Noc noc;
    CircularBuffer cpa(4), co(16);
    cpa.wait_front(NG * (RT + 1));
    noc_semaphore_inc(arrive, 1);
    // tokens T (rows 0..T-1): token t of gate g -> row orow_g + t * RSTEP (row mode) or whole tiles (orow 0, step 1)
    const uint32_t T = get_arg_val<uint32_t>(8 + 2 * NG), RSTEP = get_arg_val<uint32_t>(9 + 2 * NG);
    for (uint32_t g = 0; g < NG; ++g) {
        // gate g: output tensor / row (args 8 + 2 g, 9 + 2 g; gate 0 = args 0 / 6)
        const auto sO = TensorAccessor(aO, get_arg_val<uint32_t>(8 + 2 * g));
        const uint32_t orow = get_arg_val<uint32_t>(9 + 2 * g);
        for (uint32_t j = 0; j < CPT; ++j) {
            co.wait_front(1);
            if (orow == 0 && (T == 1 || RSTEP == 1)) {  // rows t of the result are the output rows
                noc.async_write(co, sO, 2048, {.offset_bytes = 0}, {.page_id = j0 + j});
            } else {  // row t of the result -> row orow + t * RSTEP of OUT (L1; q / k / v inputs packed in rows)
                for (uint32_t t = 0; t < T; ++t) {
                    const uint32_t r = orow + t * RSTEP;
                    for (uint32_t f = 0; f < 2; ++f)
                        noc.async_write(co, sO, 32, {.offset_bytes = ((t >> 4) * 2 + f) * 512 + (t & 15) * 32},
                                        {.page_id = j0 + j, .offset_bytes = ((r >> 4) * 2 + f) * 512 + (r & 15) * 32});
                }
            }
            noc.async_write_barrier();
            co.pop_front(1);
        }
    }
    noc_semaphore_inc(arrive, 1);
    noc_semaphore_wait_min(go, 2);
    cpa.pop_front(NG * (RT + 1));
    noc_async_atomic_barrier();
}
