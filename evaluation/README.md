# Building3D++ · Reconstruction evaluation

[Project page](https://yjlcv.github.io/Building3D-Plus-Plus/) · [Example inputs](example/) · [Metric tests](test_metrics.py)

Compare reconstructed and reference meshes in a shared, normalized coordinate frame. The evaluator implements the **December 2026 leaderboard** protocol for LoD3.0 and LoD3.3. It scores geometry and semantic labels projected between sampled surfaces. It does **not** compute the paper's triangle-level segmentation scores or run a reconstruction model.

## Quick start

Run the commands from this directory, using Python 3.11 and an NVIDIA GPU. The tested configuration uses CUDA Toolkit 13.0 with NVRTC and CuPy 14.2.0. Install only one CuPy package, matching your CUDA installation. No checkpoints or private data are required for the example.

```sh
python -m pip install -r requirements.txt
python -m pip install cupy-cuda13x==14.2.0
python evaluate.py --manifest example/pairs.csv --lod 3.3 --output results/toy
```

The example uses two synthetic boxes. The prediction has a lower roof and misses the window label on one triangle. Expect approximately **0.00734 CD**, **0.8910 OA** and **0.6031 mIoU**. These are smoke-test values, not model results.

- `results/toy/summary.json` contains the aggregate scores, class order, valid counts and evaluation settings.
- `results/toy/per_building.jsonl` has one record per building, with geometry scores, semantic scores, confusion matrix and counts.

Choose a **new output directory** for each run. The evaluator stops on invalid input and only writes the summary after the entire manifest succeeds. It uses one process, one thread per numerical library and exact nearest-neighbor queries on CUDA. There is no silent CPU fallback.

## Evaluate your predictions

Use one CSV per method, split and input domain. Replace the sample paths with your own. Paths are relative to the CSV or absolute. The UID is an exact string, including leading zeros; it determines the random seed.

```csv
uid,pred,gt,success
0001,pred/0001.obj,reference/0001.ply,1
0002,pred/0002.ply,reference/0002.ply,0
```

```sh
python evaluate.py --manifest pairs.csv --lod 3.0 --output results/my-run
```

Set `success` to 1 for a successful decode, or 0 if the decoder failed but still exported a usable mesh. **Both rows are scored.** Missing meshes are errors, not zero scores. Use the same UID set and GT meshes across methods. Manifest completeness is the caller's responsibility.

Both meshes must already be aligned in the same normalized GT frame. When starting from world coordinates, subtract the GT bounding-box center and divide by the GT bounding-box diagonal for **both** meshes. Do not normalize predictions independently. The evaluator fixes normals but does not align, rescale, weld or simplify either mesh.

### Face labels

| LoD | Raw IDs in confusion-matrix order |
| --- | --- |
| 3.0 | 0 Wall · 1 Window · 2 Door · 3 Roof · 6 Balcony |
| 3.3 | 0 Wall · 1 Window · 2 Door · 3 Roof · 4 Railing · 5 Steps · 6 Balcony · 7 Air Conditioner |

**0 means Wall.** Use `-100` for an ambiguous GT face or unknown prediction. Other out-of-scope IDs are rejected. For each mesh use either:

- **PLY + NPZ:** pair `name.ply` with `name.semantic.npz` containing `vertices` (V × 3), `faces` (F × 3, zero-based) and `face_labels` (F integers). Vertices and face order must match the PLY. RGB is not used as a class ID.
- **Labelled OBJ:** positive, one-based triangle indices. Each face needs a `# face_semantic_id` comment and a matching active material. Use `semantic_unknown` with `-100` for unknown faces. See [prediction.obj](example/prediction.obj).

```obj
usemtl semantic_3
# face_semantic_id 3
f 5 6 7
```

## Scoring details

For each UID we use CRC32 of its UTF-8 bytes as the seed. The prediction is sampled first, then the reference. Surface sampling draws 100,000 points per mesh proportional to triangle area. Geometry and semantics share the same samples and exact bidirectional correspondences. Ties use the smallest original sample index.

| Output | Definition |
| --- | --- |
| `cd`, `hd` ↓ | **Sum** of the two directed mean Euclidean distances, and maximum distance in either direction. Distances are not squared. |
| `nc` ↑ | Mean of the two directional mean absolute normal dot products. |
| `ecd` ↓ | Same sum as CD on 100,000 length-weighted samples per sharp-edge set. Seed offset 1,000,000. Adjacent-face angle ≥ 30°, excluding boundaries. |
| `edge_f1` ↑ | Harmonic mean of edge precision and recall at distance ≤ 0.005 × GT bounding-box diagonal. |
| `oa`, `miou` ↑ | Pooled accuracy and mean class IoU from projecting each valid GT sample to its nearest predicted sample. No distance cutoff. |
| `shape_miou`, `mean_building_oa` ↑ | Equal-weight means of defined per-building mIoU and accuracy. |
| `precision_002`, `recall_002`, `f1_002` ↑ | Bidirectional semantic matching. A match requires the same label and distance ≤ 0.02 in normalized coordinates. Pool counts before computing F1. |

Geometry scores average over buildings with defined values. If either mesh lacks sharp edges, its edge scores are `null`, not zero. See `geometry_valid_counts`. The CD/ECD convention here is the leaderboard's directional **sum**, not the directional average in the paper supplement.

Confusion rows are GT classes. The final extra column counts unknown predictions as errors. Ambiguous GT regions are ignored in both directions. Classes with zero union have `null` IoU and are excluded from mIoU; a predicted-only class has zero IoU. Mean class accuracy averages recall over classes with GT support. Rates are fractions, not percentages.

## Tests

Run `python -m unittest -v` for metric checks. Set `BUILDING3D_TEST_GPU=1` to include the CUDA tie-breaking test. The synthetic example above exercises the complete pipeline.
