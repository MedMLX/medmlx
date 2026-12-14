"""dynamic-network-architectures PlainConvUNet used by native conversion tests."""

from collections.abc import Mapping, Sequence

import torch

class PlainConvUNet(torch.nn.Module):
    def __init__(
        self,
        input_channels: int,
        n_stages: int,
        features_per_stage: int | Sequence[int],
        conv_op: type[torch.nn.Module],
        kernel_sizes: int | Sequence[int],
        strides: int | Sequence[int],
        n_conv_per_stage: int | Sequence[int],
        num_classes: int,
        n_conv_per_stage_decoder: int | Sequence[int],
        conv_bias: bool = False,
        norm_op: type[torch.nn.Module] | None = None,
        norm_op_kwargs: Mapping[str, object] | None = None,
        dropout_op: type[torch.nn.Module] | None = None,
        dropout_op_kwargs: Mapping[str, object] | None = None,
        nonlin: type[torch.nn.Module] | None = None,
        nonlin_kwargs: Mapping[str, object] | None = None,
        deep_supervision: bool = False,
        nonlin_first: bool = False,
    ) -> None: ...
