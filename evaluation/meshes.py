"""Load normalized, face-labelled triangle meshes without welding or reordering."""

from pathlib import Path

import numpy as np
import trimesh

from semantic import UNKNOWN


def _obj(path):
    vertices, faces, labels = [], [], []
    label = material = None
    with path.open(encoding="utf-8-sig") as lines:
        for number, line in enumerate(lines, 1):
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "v":
                vertices.append([float(x) for x in fields[1:4]])
            elif fields[0] == "usemtl":
                if not fields[1].startswith("semantic_"):
                    raise ValueError(f"{path.name}:{number}: expected semantic material")
                suffix = fields[1].split("_")[-1]
                material = UNKNOWN if suffix == "unknown" else int(suffix)
            elif fields[:2] == ["#", "face_semantic_id"]:
                label = int(fields[-1])
            elif fields[0] == "f":
                if len(fields) != 4 or label is None or label != material:
                    raise ValueError(f"{path.name}:{number}: expected a triangle with matching label and material")
                faces.append([int(v.split("/")[0]) - 1 for v in fields[1:]])
                labels.append(label)
                label = None
    if not faces or np.min(faces) < 0 or np.max(faces) >= len(vertices):
        raise ValueError(f"{path.name}: missing triangles or invalid 1-based face indices")
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False), np.asarray(labels)


def _ply(path):
    with np.load(path.with_suffix(".semantic.npz"), allow_pickle=False) as z:
        v, f, labels = z["vertices"], z["faces"], z["face_labels"]
    mesh = trimesh.load(path, process=False, force="mesh")
    if not isinstance(mesh, trimesh.Trimesh) or not np.array_equal(f, mesh.faces):
        raise ValueError(f"{path.name}: NPZ/PLY triangle order mismatch")
    if v.shape != mesh.vertices.shape or not np.allclose(v, mesh.vertices, atol=1e-7):
        raise ValueError(f"{path.name}: NPZ/PLY vertex mismatch")
    return mesh, labels


def load(path, classes):
    path = Path(path)
    reader = {".ply": _ply, ".obj": _obj}.get(path.suffix.lower())
    if reader is None:
        raise ValueError(f"{path.name}: expected a labelled PLY or OBJ mesh")
    mesh, labels = reader(path)
    if (labels.shape != (len(mesh.faces),) or labels.dtype.kind not in "iu"
            or not np.isin(labels, (*classes, UNKNOWN)).all()):
        raise ValueError(f"{path.name}: expected one integer label per face in {(*classes, UNKNOWN)}")
    if (not len(mesh.faces) or not np.isfinite(mesh.vertices).all()
            or not np.isfinite(mesh.area) or mesh.area <= 0):
        raise ValueError(f"{path.name}: invalid surface")
    mesh.fix_normals()
    return mesh, labels
