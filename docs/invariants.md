# MedMLX control-plane and bridge invariants

Property tests in [test_properties_medmlx.py](../tests/test_properties_medmlx.py) enforce the control-plane boundaries alongside core Z3 proofs in [packages/core/docs/invariants.md](../packages/core/docs/invariants.md).

## Runtime contracts

| Component | Contract | Property / Guard |
| --- | --- | --- |
| `registry` | Peak memory and label maps | Non-finite or negative peaks raise `ValueError`; labels require non-negative ASCII digits and reject duplicate integer values (`"1"` vs `"01"`). |
| `registry.discover` | Entry-point cache invalidation | Changes to `.dist-info`/`entry_points.txt` or `METADATA` mtimes invalidate cached discovery immediately. |
| `outputs` | Volume rank, summary, preview zoom | Volumes below 2D and non-positive or non-finite preview zooms raise `ValueError`; non-finite summary extrema omit `value_range`. |
| `api.nifti_shape` | NIfTI-1/2 header admission | Malformed headers without valid NIfTI-1 (`n+1`/`ni1`) or NIfTI-2 (`n+2`/`ni2`) magic bytes fail cleanly. |
| `api.paths_outside` | Root confinement | Recursive containers (`list`, `dict`), unsuffixed sibling paths (`root2`), and whitespace-padded paths cannot bypass root containment. |
| `jobs` | Worker response packet handling | Truncated or invalid `response.json` transitions the job to `"failed"` rather than leaving it `"running"`. |
| `probe` | Runtime probe cache | Changes to `PYTHONPATH`, `MLX_ENABLE_TF32`, `sys.path`, or explicit `clear_cache()` invalidate cached probe results. |
