"""Verify Z3 proof obligations and witnesses for ``medmlx-core``."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent

_PROOF_EXPECTATIONS: list[tuple[Path, list[str]]] = [
    (_ROOT / "graph_release_invariants.smt2", ["unsat", "unsat"]),
    (_ROOT / "sliding_window_invariants.smt2", ["unsat"] * 5 + ["sat"]),
    (_ROOT / "proofs" / "metal_resample.smt2", ["unsat"] * 5),
    (_ROOT / "proofs" / "nax_conv.smt2", ["unsat"] * 4),
    (_ROOT / "proofs" / "slab_ring.smt2", ["unsat"] * 3),
    (_ROOT / "proofs" / "precision_welford.smt2", ["unsat"] * 3),
    (_ROOT / "proofs" / "transforms_arithmetic.smt2", ["unsat"] * 3),
]


@pytest.mark.parametrize(
    ("proof_file", "expected"),
    _PROOF_EXPECTATIONS,
    ids=[path.name for path, _ in _PROOF_EXPECTATIONS],
)
def test_z3_proof_obligations(proof_file: Path, expected: list[str]) -> None:
    """Verify every core SMT2 proof obligation or counterexample witness under Z3."""
    executable = shutil.which("z3")
    if executable is None:
        pytest.skip("install Z3 to run the formal proofs")
    output = subprocess.run(
        [executable, str(proof_file)],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    ).stdout
    results = [line for line in output.splitlines() if line in {"unsat", "sat", "unknown"}]
    assert results == expected, f"{proof_file.name}: {output}"
