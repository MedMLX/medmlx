# Run MedGemma with MedMLX

Use `medgemma-2` for MedGemma 2 or `medgemma` for versions 1 and 1.5.
Both accept one local PNG or JPEG and a text prompt through Python, CLI or MCP.

## MedGemma 2

Use `medgemma-2` with one local PNG or JPEG and a 4-bit MLX checkpoint.
Download E4B with the following command.

```sh
uvx --from huggingface_hub hf download Xylolabs/medgemma-2-E4B-it-MLX-4bit \
  --revision 6634632d06be309b9eeb26f85eb953cd475e97fc --local-dir medgemma2
medmlx run medgemma-2 image_path=image.png weights_path=medgemma2 \
  'prompt=Describe the image.' output_dir=report
```

For 26B-A4B, use `Xylolabs/medgemma-2-26B-A4B-it-MLX-4bit` at revision
`f2d75e42a340c20e18e514df6bf127be19fd5a46` in a separate folder.
The Python API and MCP accept the same model ID and arguments. Generation
uses a managed `mlx-vlm==0.8.4` environment and writes `report/report.json`.

## MedGemma 1 and 1.5

Save this as `arguments.json`, replacing the paths with your own:

```json
{
  "image_path": "images/image.png",
  "weights_path": "models/medgemma",
  "prompt": "Describe the visible image features.",
  "output_dir": "results/example",
  "max_new_tokens": 2000,
  "timeout_seconds": 300,
  "overwrite": false
}
```

```sh
medmlx run medgemma --arguments arguments.json --root /path/to/work
```

On first use, MedMLX prepares a separate Python 3.13 environment with
`med-vlm-mlx==0.3.3`. Later runs reuse it. Downloads of MedGemma weights are
manual: pass a local folder as `weights_path`.

The folder must contain nonempty `config.json`, `tokenizer.json`,
`tokenizer_config.json`, `preprocessor_config.json` and safetensors weights,
including every indexed shard. The configuration must declare
`model_type=gemma3`. Inference loads local files in offline mode with strict
tensor matching.

## Options and results

| Option | Accepted values |
| --- | --- |
| `image_path` | One local PNG or JPEG |
| `prompt` | 1–16384 Unicode characters, with nonblank text |
| `max_new_tokens` | 1–2048; 2000 by default, as in Google's model card examples |
| `timeout_seconds` | 1–3600 seconds for helper startup, loading and generation |
| `overwrite` | Set to `true` to replace an existing report |

Generation is greedy, with a prefill chunk of 64 tokens. Environment setup
happens before the generation timeout. The bridge accepts single-image prompts;
volumes, audio, video and conversation history are unsupported.

The output is `report.json`, containing text, token counts, runtime versions and
any known weight revision. Choose an output directory outside the checkpoint
folder. Cancellation and timeouts stop the helper and its child processes.

## Runtime setup

MedMLX installs each provider under `~/.cache/medmlx/.runtimes/`.
`MEDMLX_ASSET_CACHE` changes the cache base directory. Interrupted installs
resume on retry.

| Model ID | Isolated provider | Existing interpreter override |
| --- | --- | --- |
| `medgemma` | `med-vlm-mlx==0.3.3` | `MEDMLX_MEDVLM_PYTHON` |
| `medgemma-2` | `mlx-vlm==0.8.4` | `MEDMLX_MEDGEMMA2_PYTHON` |

Both providers install the Python module `mlx_vlm` and require separate environments.
Readiness checks installed dependency metadata without installing packages or
loading the model. Until execution, `run_ready` from `medmlx check` can remain
unknown.

In a single-image smoke test on an M5 Max, both MedGemma 2 checkpoints identified
a chest radiograph and a gallbladder ultrasound. Clinical accuracy has not been evaluated.
