# Lazy stride-2 transpose convolution

`conv_transpose3d_ncdhw` handles float32 kernel-2/stride-2 transpose
convolutions with an ordered FP32 projection instead of MLX's native operation.
This keeps full FP32 products on M5 and avoids a lazy-evaluation error on
MLX 0.32.3 to 0.32.4.

## Dispatch

- **Handled:** float32, kernel 2, stride 2, zero padding and zero output
  padding go to the existing `deconv2x_ncdhw` operator.
- **Method:** it packs eight phases from the original Torch weights into one
  ordered FP32 1x1x1 convolution, interleaves them into the output, then adds
  bias.
- **Other geometries and dtypes:** they use the native MLX operation.
- **Graphs:** no evaluation boundary is added.

## Why FP32 products

An ordinary MLX matrix multiplication can use reduced-precision products even
when its inputs and output are float32 (see the
[MLX numerical precision documentation](https://ml-explore.github.io/mlx/build/html/usage/precision.html#numerical-precision)).
The ordered projection uses explicit FP32 accumulation regardless of
`MLX_ENABLE_TF32`.

The Torch oracle includes the renal decoder's 32- and 64-channel projections.
Run it with `MLX_ENABLE_TF32=1` to exercise this regression on M5.

## MLX lazy-consumer error

On MLX 0.32.3 and an M1 Max, the native path can return corrupted values when a
lazy decoder adds bias and a skip tensor to a large output. Isolated evaluation
of the convolution hides the failure. Reproduce it with the checkpoint-free
NumPy oracle:

```sh
python scripts/reproduce_transpose_consumer.py
```

| MLX version | Native path in the lazy consumer |
| --- | --- |
| 0.32.3 (M1 Max) | Relative L2 error 0.77-0.80 in the final lazy call; the isolated call matched exactly |
| 0.32.4 (pinned floor, M5 Max) | Relative L2 error 0.68 in the final lazy call |
| 0.32.5 | Exact: 9.9e-7 maximum absolute error against a float64 Torch reference over five repeated 48-cubed calls, the same as the ordered path |

With `MLX_ENABLE_TF32=1` on 0.32.5, the native path rises to 3.2e-3 while the
ordered path stays at 9.9e-7, so the dispatch is unchanged.

Setting `MLX_MAX_MB_PER_BUFFER=100000 MLX_MAX_OPS_PER_BUFFER=100000` made all
three calls exact on 0.32.3. These overrides are diagnostic controls only.

The inferred cause is in MLX v0.32.3 (source revision
`64ea011cb65f14d9ce2737e60db9a4ae91ed7441`). Its
[Metal convolution implementation](https://github.com/ml-explore/mlx/blob/64ea011cb65f14d9ce2737e60db9a4ae91ed7441/mlx/backend/metal/conv.cpp#L1001-L1012)
adds `out_phase_view` to `copies`, which are registered as temporaries. Those
views share the public output buffer.
[CommandEncoder::end_encoding](https://github.com/ml-explore/mlx/blob/64ea011cb65f14d9ce2737e60db9a4ae91ed7441/mlx/backend/metal/device.cpp#L445-L471)
removes temporary buffers from the output set before registering cross-encoder
fences. MLX 0.32.5 no longer keeps the phase view as a copy.

## Regression test

The test runs the public core operation followed by a lazy skip addition on
repeated 48-cubed inputs and compares it with Torch at the unchanged `dot`
numerical budget. Released SegResNet checkpoints have a separate full-model
comparison.
