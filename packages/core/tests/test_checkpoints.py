"""Checkpoint payload admission keeps only validated host arrays."""

import numpy as np
import pytest

from medmlx_core.checkpoints import mapping_from_pairs, tensor_mapping_from_payload
from medmlx_core.errors import InvalidInputError


class _HostTensorLike:
    def __init__(self, array: np.ndarray) -> None:
        self._array = array

    def detach(self) -> "_HostTensorLike":
        return self

    def cpu(self) -> "_HostTensorLike":
        return self

    def numpy(self) -> np.ndarray:
        return self._array


def test_checkpoint_payload_keeps_host_arrays_only() -> None:
    host = np.arange(12, dtype=np.float64).reshape(3, 4)
    state: dict[str, object] = {
        "module.weight": _HostTensorLike(host.copy()),
        "array": host,
        "epoch": 4,
        "description": "ignored",
    }
    actual = tensor_mapping_from_payload(state, what="synthetic")
    assert list(actual) == ["module.weight", "array"]
    for value in actual.values():
        assert value.dtype == host.dtype and np.array_equal(value, host)


class _MalformedTensor:
    def numpy(self) -> list[int]:
        return [1, 2]


def test_duplicate_malformed_and_non_mapping_checkpoints_are_rejected() -> None:
    array = np.ones((2,), dtype=np.float32)
    with pytest.raises(InvalidInputError):
        mapping_from_pairs([("same", array), ("same", array)], what="synthetic")
    with pytest.raises(InvalidInputError):
        tensor_mapping_from_payload({1: array, "1": array}, what="synthetic")
    with pytest.raises(InvalidInputError):
        tensor_mapping_from_payload({"weight": _MalformedTensor()}, what="synthetic")
    with pytest.raises(InvalidInputError):
        tensor_mapping_from_payload([1, 2], what="synthetic")
