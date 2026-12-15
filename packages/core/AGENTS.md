# medmlx-core

Shared MLX runtime used by the `medmlx` package and the independent model
runtimes.

## Rules

- Inference depends only on MLX and NumPy; never import Torch, TensorFlow,
  Core AI, Core ML or a converter.
- Keep the independent TensorFlow oracle under `tests/oracles/`.

## Checks

- `make qa-core` and `make test-core` from the repository root.
