"""Transformers 5.25 SAM 3 surface used by medmlx-convert."""

from os import PathLike
from typing import Literal, overload

import torch
from transformers.modeling_outputs import BaseModelOutputWithPooling

class Sam3VisionEncoderOutput:
    fpn_hidden_states: tuple[torch.Tensor, ...] | None
    fpn_position_encoding: tuple[torch.Tensor, ...] | None

class Sam3GeometryEncoder(torch.nn.Module):
    cls_embed: torch.nn.Embedding
    final_proj: torch.nn.Module
    prompt_layer_norm: torch.nn.Module
    layers: torch.nn.ModuleList
    output_layer_norm: torch.nn.Module

class Sam3ImageSegmentationOutput:
    pred_masks: torch.Tensor
    pred_boxes: torch.Tensor
    pred_logits: torch.Tensor
    presence_logits: torch.Tensor
    semantic_seg: torch.Tensor

class Sam3Config:
    def __init__(
        self,
        *,
        vision_config: dict[str, object] | None = None,
        text_config: dict[str, object] | None = None,
        geometry_encoder_config: dict[str, object] | None = None,
        detr_encoder_config: dict[str, object] | None = None,
        detr_decoder_config: dict[str, object] | None = None,
        mask_decoder_config: dict[str, object] | None = None,
    ) -> None: ...

class Sam3Model(torch.nn.Module):
    geometry_encoder: Sam3GeometryEncoder
    detr_decoder: torch.nn.Module
    def __init__(self, config: Sam3Config) -> None: ...
    def get_vision_features(self, pixel_values: torch.Tensor) -> Sam3VisionEncoderOutput: ...
    def get_text_features(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None,
    ) -> BaseModelOutputWithPooling: ...
    def __call__(
        self,
        *,
        pixel_values: torch.Tensor | None = None,
        vision_embeds: Sam3VisionEncoderOutput | None = None,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        text_embeds: BaseModelOutputWithPooling | torch.Tensor | None = None,
        input_boxes: torch.Tensor | None = None,
        input_boxes_labels: torch.Tensor | None = None,
    ) -> Sam3ImageSegmentationOutput: ...

class Sam3VideoModel(torch.nn.Module):
    detector_model: Sam3Model
    @overload
    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | PathLike[str],
        *,
        local_files_only: bool = False,
        output_loading_info: Literal[True],
    ) -> tuple[Sam3VideoModel, dict[str, object]]: ...
    @overload
    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | PathLike[str],
        *,
        local_files_only: bool = False,
        output_loading_info: Literal[False] = False,
    ) -> Sam3VideoModel: ...

class CLIPTokenizer:
    def __call__(
        self,
        text: list[str],
        *,
        return_tensors: str = ...,
        padding: bool | str = ...,
        max_length: int | None = None,
        truncation: bool = False,
    ) -> dict[str, torch.Tensor]: ...

class Sam3Processor:
    tokenizer: CLIPTokenizer
    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | PathLike[str],
        *,
        local_files_only: bool = False,
    ) -> Sam3Processor: ...
