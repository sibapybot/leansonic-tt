# Credits

## tsugumi

- **URL:** https://github.com/niwatori-chicken/tsugumi
- **License:** Apache License 2.0
- **Used:** the Inkling 2 Mini engine (`tsugumi/inkling/`, branch `inkling`), its TT-Metal kernels
  (`kernels/ink_*`, `kv_write*`, `gqa_attn_writer`, `gqa_comb_*`), shared helpers (`ops.py`, `kv_kernel.py`,
  `sampling.py`, `board.py`, `log.py`, `env.py`), the OpenAI-compatible server (`server.py`, reduced to Inkling),
  `run_server.sh`, the web UI and the Inkling scripts in `tools/`. Copied from tsugumi commit `be2c646` and
  modified (package renamed to `leansonic_tt`, `LSTT_*` settings, resource audit hook, circular-buffer helpers
  reading the Lean-emitted tile table).

## LeanSonic

- **URL:** https://github.com/tjm8874/LeanSonic
- **License:** MIT License — Copyright (c) 2026 Toyo Saga
- **Ideas we learned from (no code copied):** the three-layer structure (Lean 4 specification → tuner → runtime),
  the immutable trust core edited only by humans, constants emitted one way from Lean, and the gated autonomous
  improvement loop (immutable-core check, axiom audit, static audit, parity, ABBA statistics, merge queue).
