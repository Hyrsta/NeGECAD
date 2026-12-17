# Surface IoU and the curved / prismatic split

`scripts/evaluate.py` computes the volumetric IoU, the Chamfer distance and the invalidity ratio. Two further analyses of the paper are computed from its outputs:

| Script | Output | Used for |
|---|---|---|
| `scripts/surface_iou.py` | surface IoU (SIoU) of each mesh, CADBench protocol | the SIoU columns |
| `scripts/summarize_surface_iou.py` | the table numbers of a per-mesh SIoU file | the same |
| `scripts/feature_type_split.py` | curved / prismatic label of each ground-truth mesh | the curved / prismatic analysis |

## Commands

The SIoU is computed on the meshes that `evaluate.py` writes when it executes the programs, so run the evaluation first.

```bash
OUT=work_dirs/eval/negecad_mesh/deepcad_test_mesh/draw0

# 1. Programs and their IoU / CD / IR (writes $OUT/meshes/*.stl).
python scripts/evaluate.py --gt-mesh-path $DATA/deepcad_test_mesh --pred-py-path $OUT/py --seed-eval 42

# 2. Surface IoU of the same executed meshes.
python scripts/surface_iou.py --gt-dir $DATA/deepcad_test_mesh \
    --pred-mesh-dir $OUT/meshes --out-csv $OUT/siou.csv

# 3. Curved / prismatic labels. They depend only on the ground truth, so compute them once per test set.
python scripts/feature_type_split.py --mesh-dir $DATA/deepcad_test_mesh --out-csv work_dirs/ft_deepcad.csv

# 4. Table numbers, for all meshes and for each subset.
python scripts/summarize_surface_iou.py --siou-csv $OUT/siou.csv --ft-csv work_dirs/ft_deepcad.csv
```

## Surface IoU

For each mesh, with a tolerance tau of 1% of the diagonal of the ground-truth bounding box:

* precision is the share of predicted surface samples within tau of a ground-truth sample;
* recall is the share of ground-truth surface samples within tau of a predicted sample;
* SIoU is the mean of precision and recall.

Each surface gets 100,000 samples. A missing prediction scores 0. Predictions are mapped to the frame of the test meshes in the same way as for the volumetric IoU, so no alignment step is necessary.

A failed program scores 0 in the per-mesh file, and the median over the meshes depends on how these zeros are treated:

* **valid-only median** (over the meshes with SIoU > 0): the convention of the main tables, because the IoU and CD next to it also use only the executed programs;
* **failures-as-zero median** (over all meshes): the CADBench convention.

`summarize_surface_iou.py` prints both. The number of zero rows also gives the invalidity ratio again, which is a consistency check against `evaluate.py`.

The surface sampling is not seeded, as in the CADBench reference code, so two runs differ by about 1e-3. Pass `--seed` for a bit-reproducible run.

## Curved / prismatic classification

A mesh is **curved** when it has a primary curved feature (a hole, a boss, a cylindrical or revolved wall). It is **prismatic** when it is planar or curved only by blends (fillets and chamfers). The rule uses the boundary of each curved region rather than its area, because a small through-hole is a curved feature with a small area, while a large fillet is a blend with a large area.

1. A face is curved when it touches an edge with a dihedral angle between 0.5 and 30 degrees.
2. Curved faces form patches that connect across all edges below 30 degrees.
3. For each patch, `sharp_frac` is the share of its boundary edges at 30 degrees or more. A blend meets its neighbours tangentially and has a low `sharp_frac`. A wall ends at a sharp rim and has a high `sharp_frac`.
4. A mesh is curved when it has a patch with `sharp_frac >= 0.5`.

The paper uses the column `curved_sf0.5_ma0.0`. The script also writes other thresholds for a sensitivity check. The classification is deterministic.

In the paper, the gain on a subset is the mean per-mesh IoU gain over cadrille, over the meshes where both programs execute. The contrast is the curved gain minus the prismatic gain, with a percentile bootstrap 95% confidence interval from 10,000 resamples. `per_mesh_metrics.csv` of the two runs and the labels above contain all the data for this computation.
