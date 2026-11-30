# ttnn 0.81 notes (Blackhole P150A)

Non-obvious behaviors found while building the Inkling engine.

- Several traces in one process: run every variant once (compile) BEFORE the first begin_trace_capture. Compiling a new op while a trace exists puts its program-owned buffers in that trace's scratch; the other trace then hangs after this one replays (device timeout, needs `tt-smi -r 0`).
- Host writes (copy_host_to_device_tensor) inside a trace capture -> TT_FATAL `!trace_id_.has_value()`.
- scaled_dot_product_attention_decode: attn_mask is multiplied by `scale`; attention_sink must be in DRAM, [heads, 32] with the value / scale in column 0; with b > 1 users only user 0's mask is used (per-user masks ignored), so per-token masks need plain matmuls.
- fp32_dest_acc_en=False (DecodeLinear's default) biases K=1152-2304 matmul outputs by 1-4%; use fp32 accumulation.
- Matmuls with long K and N <= 4 tiles run on 1-2 cores (~0.7 us per tile-mult): 2304x32 ~54 us, 4608x64 ~104 us.
- topk on float32 over a 200k vocabulary costs ~7 ms (bf16 ~0.3 ms).
- sparse_matmul has an indexed mode (`indices=` uint16 [1,1,1,k]) that reads only those experts; topk's uint32 ids need typecast to uint16.
- Benchmarking: repeating one op N times in a trace overstates its cost in a real step (the next program's dispatch overlaps the current one when they use different cores; empty generic_op ~1-2 us, tiny ttnn op ~5 us). Measure savings by ablation of the full traced step (stub returning cached outputs), not isolated micro benches.
- L1 is tight on P150A once Inkling prefill traces exist: big persistent interleaved L1 buffers make prefill matmuls fail with "static dataflow buffers clash with L1 buffers". Keep persistent buffers read as whole tiles in DRAM.
- A kernel reading several tensors with ONE TensorAccessor (built from one tensor) works for interleaved tensors but breaks for width-sharded ones with different shard specs.
- generic_op supports semaphores (ProgramDescriptor(semaphores=[SemaphoreDescriptor(id, core_ranges, initial_value)])).
  P150A worker NoC coords: logical x 0..6 -> 1..7, 7..10 -> 10..13 (two multicast rectangles), y 0..9 -> 2..11.
  In-program global barrier (inc to a coordinator + multicast release): 0.5 us on 24 cores, 1.35 us on 110 cores.
- Custom-kernel DRAM reads (45 MB bfp8): interleaved 1088 B pages max ~350 GB/s; DRAM width-sharded tensor read
  bank-contiguously (get_noc_addr_from_bank_id<true>) with 2-4 cores per bank (spread over the grid, not one row)
  and 8-16 tile chunks ~415 GB/s (sparse_matmul on interleaved experts ~320 GB/s). 
- Matmul in a compute kernel with mixed input formats (bf16 act, bfp8 weights): in0 -> SrcB, in1 -> SrcA, so call
  compute_kernel_hw_startup / reconfig_data_format with (in1_cb, in0_cb); the other order silently gives garbage.
- Multicast from a writer kernel (NOC 1) with the NOC-0 rectangle hangs; send multicasts / releases from the reader
  (NOC 0) or unicast to each core.
- MoE weight streaming (36 cores, 8 experts x 2 halves of 78 KB per core) tops out ~370 GB/s (stride-2 placement,
  halves staggered so both banks of a pair are busy); per-core-per-bank single-core latency does not predict it.
- DecodeLinear on 8 banks: K=2304 best in0_cores 24 / block 3, K=3072 16 / 6 (TUNED in leansonic_tt/ops.py).
