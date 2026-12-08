# Core runtime invariants

Run Z3 via `pytest packages/core/tests/proofs/test_proofs.py` (uses `z3` on `PATH`). The solver verifies every core proof obligation in [metal_resample.smt2](../tests/proofs/metal_resample.smt2), [nax_conv.smt2](../tests/proofs/nax_conv.smt2), [slab_ring.smt2](../tests/proofs/slab_ring.smt2), [precision_welford.smt2](../tests/proofs/precision_welford.smt2), [transforms_arithmetic.smt2](../tests/proofs/transforms_arithmetic.smt2), [sliding_window_invariants.smt2](../tests/sliding_window_invariants.smt2), and [graph_release_invariants.smt2](../tests/graph_release_invariants.smt2). Hypothesis property tests in [test_properties_core.py](../tests/test_properties_core.py) exercise these contracts across randomized arrays and host boundaries.

## Proof obligations

| Area | Assumptions | Verified property |
| --- | --- | --- |
| Metal crop & index bounds | `extent >= 1` and signed `low` coordinate | `inside[j]` holds only when `0 <= low < extent`, preventing negative-index wrap. |
| Metal affine stencil | Non-negative fixed-point `radius`, `residual`, `unit` | When `radius > 0`, points within `radius` of either grid endpoint (`min(residual, unit - residual) <= radius`) trigger exact fallback (`error = -1`); `radius == 0` never triggers fallback. |
| Metal argmax subnormal & ties | Paired FTZ Metal check & `runner_err` | Any subnormal channel triggers fallback; exact `runner_err == 0` ties are exempted cleanly. |
| Precomputed tile softmax | `softmax` callable active | Halving `max_source_values` bounds source + precomputed softmax memory within `base_budget`. |
| NAX 3x3x3 convolution | `stride > 0`, `batch >= 1` | `upsample=True` admits only unit strides; `plane_bytes` scales by `max(1, batch)`; non-mod-4 NCDHW slabs force `part_split = 1`. |
| Small-channel 3D convolution | Positive dims & `out_channels` | Total output elements remain strictly inside `(0, 2^32)`. |
| Slab depth tiling | `D >= 1`, `slab >= 1`, aligned `start` | Each slab interval `[start, start + depth)` is nonempty, in `[0, D]`, and partitions `[0, D)` without gap or overlap. |
| GroupNorm & Welford tree | `groups \| channels`, `4 \| spatial` | Group partitions are non-empty and mod-4 aligned; merged Welford counts grow strictly; chunk ceiling covers `[0, size)`. |
| Transforms & fused arithmetic | Normalized offset `f in [0, 1]`, positive spacings | Interpolation weights sum to `1` in `[0, 1]`; rescaled extents remain positive; zero-valued `odd` lanes never undergo raw int64 bit decrement. |
