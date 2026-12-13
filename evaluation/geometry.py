"""Building3D++ leaderboard geometry metrics for meshes in a shared normalized frame."""

import numpy as np


SURFACE_POINTS = 100_000
EDGE_POINTS = 100_000
SHARP_ANGLE_DEG = 30.0
TOLERANCE_RATIO = 0.005


def _sample_surface(mesh, rng):
    """Draw area-weighted triangles and fold a unit square onto each triangle."""
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    ids = rng.choice(len(areas), size=SURFACE_POINTS, p=areas / areas.sum())
    uv = rng.random((SURFACE_POINTS, 2))
    reflected = uv.sum(axis=1) > 1
    uv[reflected] = 1 - uv[reflected]
    triangles = np.asarray(mesh.triangles)[ids]
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    return a + uv[:, :1] * (b - a) + uv[:, 1:] * (c - a), ids


def _sample_edges(mesh, rng):
    """Sample by length, excluding boundary edges and preserving the edge order."""
    adjacent = np.asarray(mesh.face_adjacency_edges, dtype=np.int64)
    angles = np.asarray(mesh.face_adjacency_angles, dtype=np.float64)
    sharp = adjacent[np.degrees(angles) >= SHARP_ANGLE_DEG]
    if not len(sharp):
        return np.empty((0, 3), dtype=np.float32), 0
    edges = np.unique(np.sort(sharp, axis=1), axis=0)
    segments = np.asarray(mesh.vertices, dtype=np.float64)[edges]
    lengths = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)
    valid = np.isfinite(lengths) & (lengths > 0)
    if not valid.any():
        return np.empty((0, 3), dtype=np.float32), len(edges)
    segments, lengths = segments[valid], lengths[valid]
    ids = rng.choice(len(segments), size=EDGE_POINTS, p=lengths / float(lengths.sum()))
    t = rng.random(EDGE_POINTS)[:, None]
    points = segments[ids, 0] * (1.0 - t) + segments[ids, 1] * t
    # Only edge samples are rounded to float32 before nearest-neighbor search.
    return points.astype(np.float32), len(edges)


def _metrics(name, forward, backward, tolerance):
    """CD is the sum of directed means; MDE is the GT-to-prediction mean."""
    if len(forward) and len(backward):
        precision = float(np.mean(forward <= tolerance))
        recall = float(np.mean(backward <= tolerance))
        total = precision + recall
        f1 = 2.0 * precision * recall / total if total else 0.0
        mde = float(backward.mean())
        cd = float(forward.mean()) + mde
        hd = float(max(forward.max(), backward.max()))
    else:
        # No bidirectional distances exist if either mesh has no sharp edges.
        precision = recall = f1 = mde = cd = hd = np.nan
    return {
        f"{name}_cd": cd,
        f"{name}_hd": hd,
        f"{name}_mde": mde,
        f"{name}_precision": precision,
        f"{name}_recall": recall,
        f"{name}_f1": f1,
    }


def evaluate(pred, gt, seed, nearest):
    """Evaluate two normal-corrected meshes, returning shared semantic correspondences.

    The caller supplies the CRC32 of the building ID and a nearest(a, b) function
    returning distances and indices from a to b, then distances and indices from
    b to a. Sample the prediction first in each random stream.
    """
    rng = np.random.default_rng(seed)
    pred_points, pred_ids = _sample_surface(pred, rng)
    gt_points, gt_ids = _sample_surface(gt, rng)
    pairs = nearest(pred_points, gt_points)
    dp, ip, dg, ig = pairs
    bounds = np.asarray(gt.bounds, dtype=np.float64)
    diagonal = float(np.linalg.norm(bounds[1] - bounds[0]))
    tolerance = TOLERANCE_RATIO * diagonal if np.isfinite(diagonal) else np.nan
    scores = _metrics("surface", dp, dg, tolerance)

    pn = np.asarray(pred.face_normals)[pred_ids]
    gn = np.asarray(gt.face_normals)[gt_ids]
    forward = np.abs(np.einsum("ij,ij->i", pn, gn[ip])).mean()
    backward = np.abs(np.einsum("ij,ij->i", gn, pn[ig])).mean()

    edge_rng = np.random.default_rng(seed + 1_000_000)
    pred_edges, pred_count = _sample_edges(pred, edge_rng)
    gt_edges, gt_count = _sample_edges(gt, edge_rng)
    if len(pred_edges) and len(gt_edges):
        ep, _, eg, _ = nearest(pred_edges, gt_edges)
    else:
        ep = eg = np.empty(0, dtype=np.float64)
    scores.update(_metrics("edge", ep, eg, tolerance))

    vp, _, vg, _ = nearest(
        np.asarray(pred.vertices, dtype=np.float64), np.asarray(gt.vertices, dtype=np.float64)
    )
    scores.update(_metrics("vertex", vp, vg, tolerance))
    nv, nf = len(pred.vertices), len(pred.faces)
    gv, gf = len(gt.vertices), len(gt.faces)
    scores.update(
        cd=scores["surface_cd"],
        hd=scores["surface_hd"],
        mde=scores["surface_mde"],
        ecd=scores["edge_cd"],
        nc=float((forward + backward) / 2),
        num_vertices=nv,
        num_faces=nf,
        gt_num_vertices=gv,
        gt_num_faces=gf,
        num_vertices_abs_error=abs(nv - gv),
        num_faces_abs_error=abs(nf - gf),
        v_ratio=nv / max(gv, 1),
        f_ratio=nf / max(gf, 1),
        gt_bbox_diag=diagonal,
        surface_f1_tolerance=tolerance,
        vertex_f1_tolerance=tolerance,
        edge_f1_tolerance=tolerance,
        pred_sharp_edges=pred_count,
        gt_sharp_edges=gt_count,
    )
    return scores, pred_ids, gt_ids, pairs
