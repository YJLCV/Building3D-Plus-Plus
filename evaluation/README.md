# Building3D++ evaluation

Evaluate the geometry and semantic labels of reconstructed building meshes for [Building3D++](https://yjlcv.github.io/Building3D-Plus-Plus/). Semantic scores use labels projected between sampled surface points.

## 1. Install

Run these commands in `evaluation/` with Python 3.11, an NVIDIA GPU and CUDA Toolkit 13.0:

```sh
python -m pip install -r requirements.txt
python -m pip install cupy-cuda13x==14.2.0
```

## 2. Organize your files

```text
evaluation/
├── evaluate.py
└── data/
    ├── pairs.csv
    ├── pred/
    │   ├── 0001.ply
    │   └── 0001.semantic.npz
    └── gt/
        ├── 0001.ply
        └── 0001.semantic.npz
```

Save `data/pairs.csv` as UTF-8, with one row per building. Use unique IDs and paths relative to the CSV file.

```csv
uid,pred,gt
0001,pred/0001.ply,gt/0001.ply
```

## 3. Save meshes and labels

Use the same normalized frame for both meshes. For world coordinates, subtract the ground-truth bounding-box center from both meshes and divide both by the ground-truth bounding-box diagonal.

Save each triangle mesh as `.ply` with a matching `.semantic.npz` file. Keep vertex and face order identical in both files.

```python
import numpy as np

np.savez("data/pred/0001.semantic.npz",
         vertices=vertices,        # (V, 3) coordinates
         faces=faces,              # (F, 3) zero-based vertex indices
         face_labels=face_labels)  # (F,) one integer per triangle
```

| LoD | Class IDs |
| --- | --- |
| 3.0 | 0 Wall, 1 Window, 2 Door, 3 Roof, 6 Balcony |
| 3.3 | 0 Wall, 1 Window, 2 Door, 3 Roof, 4 Railing, 5 Stairs, 6 Balcony, 7 Air Conditioner |

Use `-100` for ignored ground-truth faces or unknown predictions. Unknown predictions on valid ground truth count as errors.

Alternatively, specify a labelled OBJ directly in the CSV. Use one-based triangle indices, a `usemtl semantic_<ID>` material and a matching `# face_semantic_id <ID>` comment before each face. For `-100`, use `semantic_unknown`.

## 4. Run

```sh
python evaluate.py --manifest data/pairs.csv --lod 3.3 --output results/run1
```

For LoD3.0, use `--lod 3.0`. Choose a new output directory for each run. It will contain `summary.json` for the full set and `per_building.jsonl` for individual buildings.
