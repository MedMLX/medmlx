"""Load the image detector from the pinned SAM 3 video checkpoint."""

from pathlib import Path
from typing import cast

import torch
from transformers import Sam3Model, Sam3VideoModel
from transformers.modeling_outputs import BaseModelOutputWithPooling

from medmlx_convert.boundary import (
    as_module,
    as_sequence,
    as_str_dict,
    as_tensor,
    as_tensors,
)

OUTPUTS = ("pred_masks", "pred_boxes", "pred_logits", "presence_logits", "semantic_seg")


def load_detector(snapshot: Path) -> Sam3Model:
    """Require a fully loaded video checkpoint and return its image detector.

    The official snapshot contains a video model with detector and tracker
    submodels. Loading it directly as `Sam3Model` leaves detector parameters
    uninitialized, so reject every incomplete loading report before export.
    """
    loaded = as_sequence(
        Sam3VideoModel.from_pretrained(
            str(snapshot), local_files_only=True, output_loading_info=True,
        ),
        "SAM 3 video model and loading report",
    )
    if len(loaded) != 2:
        raise ValueError("Expected a SAM 3 video model and loading report")
    video = as_module(loaded[0], "Sam3VideoModel")
    info = as_str_dict(loaded[1], "SAM 3 loading report")
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        entries = info[key]
        if not isinstance(entries, (list, set, tuple)) or entries:
            raise RuntimeError(f"SAM 3 checkpoint loading {key}: {entries}")
    detector = as_module(cast(Sam3VideoModel, video).detector_model, "detector_model")
    return cast(Sam3Model, detector)


class Sam3TextWithGeometry(torch.nn.Module):
    """Match the original SAM 3 text path's empty-geometry CLS token.

    Transformers skips geometry for a text-only call, whereas the original
    image model encodes a geometry CLS token even when there are no boxes.
    Reproduce that single token without ROI pooling; the recipe checks it
    against the Transformers path with a fully masked box before export.
    """

    def __init__(self, detector: Sam3Model) -> None:
        """Keep the loaded image detector for feature and geometry access."""
        super().__init__()
        self.detector = detector

    def forward(
        self, pixel_values: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Encode an image and text prompt with the text path's empty-geometry token."""
        vision = self.detector.get_vision_features(pixel_values=pixel_values)
        text = self.detector.get_text_features(
            input_ids=input_ids, attention_mask=attention_mask,
        )
        feature = as_tensors(vision.fpn_hidden_states)[-2].flatten(2).transpose(1, 2)
        position = as_tensors(vision.fpn_position_encoding)[-2].flatten(2).transpose(1, 2)
        geometry = self.detector.geometry_encoder
        cls = geometry.cls_embed.weight.reshape(1, 1, -1)
        cls = cls.expand(pixel_values.shape[0], -1, -1)
        cls = as_tensor(geometry.final_proj(cls))
        cls = as_tensor(geometry.prompt_layer_norm(cls))
        for layer in geometry.layers.children():
            cls = as_tensor(layer(
                prompt_feats=cls, vision_feats=feature,
                vision_pos_encoding=position, prompt_mask=None,
            ))
        cls = as_tensor(geometry.output_layer_norm(cls))
        text_features = as_tensor(text.pooler_output)
        prompt = BaseModelOutputWithPooling()
        prompt["pooler_output"] = torch.cat((text_features, cls), dim=1)
        mask = torch.cat((attention_mask, torch.ones_like(attention_mask[:, :1])), dim=1)
        result = self.detector(vision_embeds=vision, text_embeds=prompt, attention_mask=mask)
        return (
            result.pred_masks,
            result.pred_boxes,
            result.pred_logits,
            result.presence_logits,
            result.semantic_seg,
        )
