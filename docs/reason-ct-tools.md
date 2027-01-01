# Review CT nodules with Reason-CT

`reason-ct-tools` combines Reason-CT, lung-nodule detection and MedSAM2
segmentation. Give it a chest CT to get masks, measurements and a text
report.

## Run

Install the `reason-tools` group, or use `medmlx[all]`:

```sh
uv tool install --python 3.13 "medmlx[reason-tools,mcp]"
medmlx setup reason-ct-tools --progress
```

Setup downloads three sets of weights: `mlx-reason-ct-bf16`, `lung-nodule` and `medsam2`.
Runs also download missing weights automatically. To use local copies instead,
pass `reason_weights_path`, `detector_weights_path` and `medsam_weights_path`;
each takes the model's folder, not a weights file.

Save this as `arguments.json`, with paths relative to your working directory:

```json
{
  "image_path": "chest.nii.gz",
  "output_dir": "outputs/nodule-review",
  "score_threshold": 0.25,
  "max_candidates": 5,
  "max_segments": 2
}
```

```sh
medmlx check reason-ct-tools --arguments arguments.json
medmlx run reason-ct-tools --arguments arguments.json
cat outputs/nodule-review/report.txt
```

Use a new output directory for each run. The same model ID and arguments work
with Python `medmlx.run` and MCP `run_model`. Poll MCP jobs with `get_job`.

## What happens

1. The detector finds candidates above `score_threshold`, up to `max_candidates`.
2. Reason-CT chooses which returned candidates to segment with MedSAM2.
3. After one segmentation, it can finish or continue up to `max_segments`.
   It finishes immediately if no candidate passes the cutoff.
4. MedMLX writes the tool results to the report.

The controller requires detection first and at least one segmentation when
candidates exist. `max_segments` sets an upper limit. Tool calls are constrained
to the allowed actions and returned candidate IDs; the model cannot supply
coordinates, paths or executable code. Calls and results feed into its next
decision. This uses the checkpoint's chat template and LLGuidance. An optional
`prompt` guides the choice of candidates; the workflow does not generate a
free-text interpretation of the scan.

## Inputs and geometry

Use a finite, scalar 3D chest CT in Hounsfield units, saved as NIfTI with
consistent coded geometry. Set `assume_mm=true` only if its spatial units are
unknown and you know they are millimeters. `check` does not test the units, so
a run with unknown units stops at the start.

All three models use the same CT in RAS orientation. Orthogonal images are
reoriented by flips and axis permutations. Oblique or sheared images are
resampled linearly to an orthogonal grid at the input voxel sizes.

Detector boxes use RAS millimetres. The workflow transforms all eight corners
to voxel coordinates and derives MedSAM2's seed box and propagation interval.
Out-of-field boxes are excluded; clipped boxes are flagged. Candidate IDs keep
the original detector row. MedSAM2 tracks in both directions. Accepted masks
are nonempty, binary, on the working grid, within the interval and intersect
the seed prompt.

Masks return to the original storage grid by inverse orientation, or
nearest-neighbor resampling for oblique CT. Outputs keep the source affine
and spatial units. Volume and centroid are measured from source voxels using
the affine in millimeters, including anisotropy and shear.

## Results

`report.txt` lists the candidate IDs, detector scores and source-grid mask
measurements. Each segmented candidate's mask is in
`<candidate-id>/mask.nii.gz`; open it over the CT in any NIfTI viewer. No
candidates offered at the configured cutoff does not rule out disease.
Detections and masks require human review. `run.json` records the steps, grids, resampling and tool
conversation. Provider failures stop the run and leave partial results. After
cancellation, check the job state: `run.json` may still show the interrupted
step as running.

Scores express detector confidence. The cutoff defaults to 0.25. Diameter is
calculated from mask volume as an equivalent sphere. Tied detector scores
keep their original order, which can select different overlapping boxes from
upstream MONAI. Detection accuracy, segmentation accuracy and tool-agent
performance have not been established for this combined workflow.

## Development checks

From a source checkout:

```sh
make qa
make test TESTS='tests/test_reason_tools.py tests/test_api_cli.py tests/test_server.py'
```
