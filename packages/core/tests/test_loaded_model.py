"""Models that stay loaded between runs release their network once and refuse later use."""

from types import SimpleNamespace
from typing import cast

import pytest

from medmlx_core.loaded_model import LoadedModel
from medmlx_core.typing import MlxRuntime


def test_closing_a_model_frees_the_network_once() -> None:
    cleared: list[bool] = []
    mx = cast(MlxRuntime, SimpleNamespace(clear_cache=lambda: cleared.append(True)))

    class Segmenter(LoadedModel[str]):
        label = "Segmenter"

    with Segmenter("network", mx) as model:
        assert model.network == "network"
    model.close()
    assert cleared == [True]
    with pytest.raises(RuntimeError, match="Segmenter is closed"):
        _ = model.network
    with pytest.raises(RuntimeError, match="Segmenter is closed"), model:
        pass
