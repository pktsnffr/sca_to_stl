# Verification of `gg.stl`

The 48,672 input triangles describe three closed shells. The exterior Boolean
union joins them into one connected body and removes the hidden contact faces.
The union volume is 156,159.076 mm³. The measured sum of the three input volumes
agrees to within 0.001 mm³. Coordinates were interpreted as millimetres.

| Check | Result |
|---|---:|
| STEP solids / closed shells | 1 / 1 |
| CAD faces | 2,737 planar faces |
| Free / non-manifold edges | 0 / 0 |
| STEP self-interferences | 0 |
| STEP volume | 156,100.558 mm³ |
| Reference to STEP maximum, 93,020 samples | 0.06383 mm |
| STEP to reference maximum, 8,350 samples | 0.04448 mm |
| Sampled maximum plus allowance | 0.09383 mm |
| Requested tolerance | 0.50000 mm |

The preview compares the exterior STL and the reimported STEP at a shared
viewpoint. The rounded outer perimeter, the two central rounded projections
and both long side members appear in the reconstruction. The source STL
controls the dimensions, while the supplied image is a visual reference.

The planar face representation retains the rounded outlines to the measured
tolerance. Its rounded areas are faceted. Full settings, intermediate checks,
and both directional distance distributions are summarized in `runs/gg_final/report.json`.
