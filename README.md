# STL to B-rep STEP

`scan_to_step.py` takes a binary or ASCII STL and writes a validated STEP file.
The default target is one closed solid with a 0.5 mm sampled deviation limit.
All reconstruction choices are based on the supplied mesh. The program keeps
the input position, assumes millimetres by default, and writes STEP in millimetres.

## Install and run

Use 64-bit Python 3.12. From this directory, create an environment, install the
dependencies, and run the controller.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scan_to_step.py inputs/gg.stl --output runs/reproduced --preview --preview-view 12 -72 180
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. Use
`requirements-tested.txt` to install the versions used for validation.

The same command accepts other STL files. Useful options include `--units`,
`--tolerance`, `--target shell`, `--max-faces`, and `--surface curved` when at
least one curved CAD face is required. `--surface planar` uses the planar
reconstruction route directly. `--prepare-only` writes the indexed input NPZ
without running reconstruction. Run `python scan_to_step.py --help` for all
options. A JSON file supplied with `--config` can provide defaults by option
name using underscores. Existing run directories require `--overwrite` to
replace known outputs.

Use `--post-pass-budget MM` (JSON `post_pass_budget`) to set the maximum added
sampled deviation the simplification can spend relative to the reconstructed
CAD model. The default is 10% of `--tolerance`, capped at 0.05 mm. A positive
value also sets the upper end of the three initial fit budgets. Zero keeps the
default fit budgets and permits no increase in measured deviation. All
candidates must still meet `--tolerance`, including after STEP readback.

```sh
python scan_to_step.py mod.stl --output runs/mod-tight --post-pass-budget 0.005
```

## Reconstruction and checks

1. Read the STL facets, index exact XYZ coordinates and convert units. Save
   numeric `vertices` and `faces` arrays and JSON metadata in `scan.npz`. The
   NPZ loads with `allow_pickle=False`.
2. Check topology, orient shell normals, and cap eligible small planar convex
   holes. In solid mode, touching or overlapping closed shells are Boolean
   united when they form a single connected body. Disconnected shells and
   ambiguous nested shells cause a diagnostic failure. `cleaned.npz` contains
   the exterior used for qualification, and `report.json` records the cleanup.
3. Try analytic primitives, then inspect the unsimplified solid for sections
   along global axes. Fit lines, circular arcs, and circles to section profiles
   to recover planar and cylindrical faces. The section pass can also handle
   circular tapers. It retries with tighter profile budgets if validation fails.
   Near-axis line runs can be snapped to exact global alignment within the
   fit budget. Planar mode uses straight profile segments.
4. If a section fit is unsuitable, try curved Bézier patches when enabled. The
   planar fallback simplifies within decreasing geometric budgets and tries
   to snap supported near-axis faces to planes measured on the original mesh
   before sewing. The accepted intermediate mesh is in `coarse.npz` when this
   step uses mesh simplification.
5. After reconstruction, try three increasingly permissive surface fits and
   two refinements around the best fit. The post-pass can merge adjacent CAD
   faces, refit near-coplanar triangles to a shared plane, and refit adjacent
   line or circular spans in axial sections. It checks the lowest face-count
   proposals first and uses sampled deviation to break ties. An accepted
   model must pass all validation and stay within the post-pass budget. If
   the post-pass finds no qualifying reduction, the original reconstruction
   is exported.
6. Compare the reconstructed surface to the cleanup reference in both
   directions. The default check includes all vertices and triangle centres
   plus deterministic area-weighted samples. Require the sampled maximum plus
   twice the nominal CAD tessellation deflection to fit within the tolerance.
7. Verify CAD topology and self-interference. Reimport the STEP and repeat
   topology, self-interference, and bidirectional deviation checks using
   different interior samples. Publish `model.step` and `model.brep` after the
   checks pass. Optional `preview.png` shows the reference and exported STEP
   using the same camera and scale.

The result is a boundary representation. A successful planar reconstruction
can approximate rounded regions with many faces. Curved patch joins may have
a tangent discontinuity. Open, noisy, or complex inputs can fail, and a
sampled deviation measures the compared points rather than certifying a
continuous maximum. See `report.json` for the chosen representation, checks,
sample counts and failure diagnostics. `post_pass` records all five passes, the
original face count and deviation, the effective budget and accuracy limit,
and the selected fit when a reduction was accepted. Exit codes are `0` for
success, `2` for an input or acceptance failure, and `3` for an unexpected error.

## Packaged example

`inputs/gg.stl` is the original input. `runs/gg_final/` contains the STEP,
native B-rep, intermediate arrays, side-by-side preview and validation report.
The STL is the dimensional reference. The supplied image is a qualitative
reference for the rounded perimeter, the two central rounded projections and
the two long side members.

Run the generic regression tests with the following commands.

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q tests
```
