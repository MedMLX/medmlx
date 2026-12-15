"""Portable graph serialization and saved Metal execution without a converter."""

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from medmlx_convert.graph._mlx import invoke
from medmlx_convert.graph.codec import dumps, loads
from medmlx_convert.graph.runtime import Session
from medmlx_convert.graph.schema import (
    Argument,
    Call,
    DType,
    Graph,
    Op,
    Producer,
    Ref,
    Role,
    Tensor,
)


def _graph(channels: int) -> Graph:
    return Graph((Tensor("x", "image", Role.INPUT, (1, channels), DType.FLOAT32),
                  Tensor("offset", "buffer", Role.BUFFER, (channels,), DType.FLOAT32)),
                 (Call("sum", Op.ADD, (Argument("input", Ref("x")),
                                       Argument("other", Ref("offset")), Argument("alpha", 1))),),
                 (Ref("sum"),), Producer("independent-test", "1"))


@pytest.mark.parametrize("use_scale", [False, True])
def test_bilinear_obeys_the_session_byte_limit(use_scale: bool) -> None:
    """The same 4 x 4 output can be admitted or rejected without large allocations."""
    call = Call("up", Op.BILINEAR, (
        Argument("input", Ref("x")), Argument("align_corners", False),
        Argument("scale_factors", (2.0, 2.0) if use_scale else None),
        Argument("output_size", None if use_scale else (4, 4)),
    ))
    graph = Graph((Tensor("x", "image", Role.INPUT, (1, 1, 2, 2), DType.FLOAT32),),
                  (call,), (Ref("up"),), Producer("independent-test", "1"))
    image = mx.ones((1, 1, 2, 2))
    with pytest.raises(ValueError, match="max_tensor_bytes"):
        Session(graph, {}, max_tensor_bytes=63)(image)
    output, = Session(graph, {}, max_tensor_bytes=64)(image)
    np.testing.assert_array_equal(np.asarray(output, dtype=np.float32), np.ones((1, 1, 4, 4)))


def test_graph_roundtrip_rejects_source_operations() -> None:
    graph = _graph(3)
    assert loads(dumps(graph)) == graph
    with pytest.raises(ValueError):
        loads(dumps(graph).replace('"add"', '"aten.add.Tensor"'))


def test_saved_graph_runs_from_core_and_checks_inputs_and_state(tmp_path: Path) -> None:
    graph = _graph(3)
    (tmp_path / "graph.json").write_text(dumps(graph))
    invoke(mx, "save_safetensors", tmp_path / "weights.safetensors",
           {"offset": mx.array([100, 101, 102], dtype=mx.float32)})
    session = Session.load(tmp_path)
    output, = session(mx.array([[1, 2, 3]], dtype=mx.float32))
    np.testing.assert_array_equal(np.asarray(output, dtype=np.float32), [[101, 103, 105]])
    with pytest.raises(ValueError):
        session(mx.ones((2, 3)))
    with pytest.raises(ValueError):
        Session(graph, {})


@pytest.mark.parametrize("dtype", ["float64", None, 3, ["float32"]])
def test_cast_dtype_is_parsed_before_runtime(dtype: object) -> None:
    """Reject malformed cast artifacts before weights or Metal execution are needed."""
    base = _graph(3)
    call = Call("sum", Op.CAST, (Argument("input", Ref("x")), Argument("dtype", DType.FLOAT32)))
    graph = Graph(base.tensors, (call,), base.outputs, base.producer)
    assert loads(dumps(graph)) == graph
    with pytest.raises(ValueError):
        loads(dumps(graph).replace('"value": "float32"', f'"value": {json.dumps(dtype)}'))


@given(width=st.integers(1, 12), order=st.permutations(("joined", "sum", "first", "residual")))
@settings(max_examples=20, deadline=None)
def test_branched_tuple_graph_retains_outputs_and_reuses_session(
    width: int, order: list[str],
) -> None:
    """Final-use release preserves branches, repeated tuple edges and saved state."""
    channels = 2 * width
    base = _graph(channels)
    calls = (*base.calls,
             Call("parts", Op.SPLIT, (Argument("input", Ref("sum")),
                                      Argument("chunk_size", width), Argument("axis", 1))),
             Call("first", Op.GETITEM, (Argument("value", Ref("parts")), Argument("index", 0))),
             Call("second", Op.GETITEM, (Argument("value", Ref("parts")), Argument("index", 1))),
             Call("joined", Op.CAT, (Argument("tensors", (Ref("first"), Ref("second"),
                                                         Ref("first"))), Argument("axis", 1))),
             Call("residual", Op.ADD, (Argument("input", Ref("first")),
                                       Argument("other", Ref("second")), Argument("alpha", 1))))
    outputs = tuple(Ref(name) for name in order)
    graph = Graph(base.tensors, calls, outputs, base.producer)
    offset = np.arange(channels, dtype=np.float32)
    session = Session(graph, {"offset": mx.array(offset)})
    for shift in (2, 7):
        source = np.arange(channels, dtype=np.float32)[None, :] + shift
        summed = source + offset
        first, second = np.split(summed, 2, axis=1)
        expected = {"joined": np.concatenate((first, second, first), axis=1), "sum": summed,
                    "first": first, "residual": first + second}
        actual = session(mx.array(source))
        for result, name in zip(actual, order, strict=True):
            np.testing.assert_array_equal(np.asarray(result, dtype=np.float32), expected[name])


@given(count=st.integers(16, 48))
@settings(max_examples=8, deadline=None)
def test_long_graph_chain_has_bounded_metal_intermediate_memory(count: int) -> None:
    """A long lazy chain must not pin every completed node's Metal buffer."""
    shape = (1024, 1024)
    calls = tuple(Call(f"n{i}", Op.ADD,
                       (Argument("input", Ref("x" if i == 0 else f"n{i - 1}")),
                        Argument("other", 1), Argument("alpha", 1))) for i in range(count))
    graph = Graph((Tensor("x", "image", Role.INPUT, shape, DType.FLOAT32),), calls,
                  (Ref(f"n{count - 1}"),), Producer("independent-test", "1"))
    source = mx.ones(shape, dtype=mx.float32)
    invoke(mx, "eval", source)
    invoke(mx, "clear_cache")
    invoke(mx, "reset_peak_memory")
    output, = Session(graph, {})(source)
    peak = invoke(mx, "get_peak_memory")
    assert isinstance(peak, int)
    np.testing.assert_array_equal(np.asarray(output, dtype=np.float32),
                                  np.full(shape, count + 1, dtype=np.float32))
    # Input, output and bounded scheduling scratch fit comfortably below eight
    # full arrays. Retaining every node result exceeds this envelope.
    assert peak < 8 * source.nbytes
