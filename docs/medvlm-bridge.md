# Run MedGemma with MedMLX

Install [`med-vlm-mlx>=0.5.0`](https://github.com/MedMLX/med-vlm-mlx) in the same
environment as `medmlx` to register `medgemma` (versions 1 and 1.5) and
`medgemma-2` (E4B and 26B-A4B) natively through Python, CLI, and MCP:

```sh
uv tool install --python 3.13 "medmlx[mcp]" --with "med-vlm-mlx>=0.5.0"
```

Install `med-vlm-mlx` with `medmlx[mcp]` rather than `medmlx[all,mcp]`. Its
`transformers==5.19.0` pin requires `tokenizers>=0.23.1`, whereas
`biomedparse-mlx` and `mlx-reason-ct` currently pin `tokenizers 0.22`.

Both models import from `med_vlm_mlx`, declare `load_model` for `medmlx cohort`
and `medmlx.start_cohort`, and run inside MedMLX's standard supervised worker
with unified memory admission.

## MedGemma 2

Download a 4-bit MLX checkpoint for E4B (or substitute
`Xylolabs/medgemma-2-26B-A4B-it-MLX-4bit` at revision
`f2d75e42a340c20e18e514df6bf127be19fd5a46`):

```sh
uvx --from huggingface_hub hf download Xylolabs/medgemma-2-E4B-it-MLX-4bit \
  --revision 6634632d06be309b9eeb26f85eb953cd475e97fc --local-dir medgemma2
medmlx run medgemma-2 image_path=image.png weights_path=medgemma2 \
  'prompt=Describe the image.' output_dir=report
```

For multi-turn conversations and MedGemma 2 tool calling with KV and vision
cache reuse, open a resident `med_vlm_mlx.Session`:

```python
import json
from PIL import Image
from med_vlm_mlx import Session

image = "image.png"
prompt = "What are the exact width and height in pixels? Use the image header."
tools = [{"type": "function", "function": {
    "name": "image_dimensions",
    "description": "Read the width and height from the attached image header.",
    "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
}}]

with Session("medgemma2", local_files_only=True) as session:
    messages = [{"role": "user", "content": prompt}]
    first = session.chat(messages, tools=tools, tool_choice="required", image=image)
    call, = first.tool_calls
    with Image.open(image) as source:
        result = {"width": source.width, "height": source.height}
    messages += [first.message, {"role": "tool", "tool_call_id": call["id"],
                                 "content": json.dumps(result)}]
    print(session.chat(messages, tools=tools, image=image).text)
```

## MedGemma 1 and 1.5

Download a pinned Gemma 3 checkpoint (for example
`mlx-community/medgemma-1.5-4b-it-4bit` at revision
`762746b7a72b0b68dd8fa3f9aea5dc3980674d23`), then run:

```sh
medmlx run medgemma image_path=image.png weights_path=medgemma \
  'prompt=Describe the visible image features.' output_dir=results/example
```

## Options and results

| Option | Accepted values |
| --- | --- |
| `image_path` | One local PNG or JPEG |
| `weights_path` | Local MLX safetensors folder matching `gemma3` (`medgemma`) or `gemma4` (`medgemma-2`) |
| `prompt` | 1–16384 Unicode characters with nonblank text |
| `output_dir` | Directory for `report.json`, outside `weights_path` |
| `max_new_tokens` | 1–2048; 2000 by default |
| `overwrite` | Set to `true` to replace an existing `report.json` |

Generation is greedy with a 64-token prefill chunk on Metal. Outputs include
`outputs["report"]` (`report.json`) and its `report` artifact metadata.
Clinical accuracy has not been evaluated.
