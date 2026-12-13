"""Projected-point scores for the Building3D++ reconstruction leaderboard."""

import numpy as np

NAMES = ("Wall", "Window", "Door", "Roof", "Railing", "Steps", "Balcony", "Air Conditioner")
CLASSES = {"3.0": (0, 1, 2, 3, 6), "3.3": tuple(range(8))}
UNKNOWN = -100
THRESHOLD = 0.02


def confusion_metrics(cm):
    """Last column: unknown predictions. Rows are valid reference labels."""
    tp = np.diag(cm)
    gt = cm.sum(axis=1)
    union = gt + cm[:, :-1].sum(axis=0) - tp
    present = union > 0
    iou = np.divide(tp, union, out=np.zeros(len(tp)), where=present)
    seen = gt > 0
    return {
        "confusion": cm.tolist(),
        "oa": float(tp.sum() / gt.sum()) if seen.any() else None,
        "miou": float(iou[present].mean()) if present.any() else None,
        "mean_class_accuracy": float((tp[seen] / gt[seen]).mean()) if seen.any() else None,
        "class_iou": [float(x) if ok else None for x, ok in zip(iou, present)],
    }


def gated_scores(counts):
    p = counts["pred_correct"] / counts["pred_total"] if counts["pred_total"] else 0.0
    r = counts["gt_correct"] / counts["gt_total"] if counts["gt_total"] else 0.0
    return dict(precision_002=p, recall_002=r, f1_002=2*p*r/(p+r) if p+r else 0.0)


def evaluate(pred, gt, classes, pairs):
    """Score labels on the very same surface samples used for geometry."""
    dp, ip, dg, ig = pairs  # pred -> GT, then GT -> pred
    valid_gt = np.isin(gt, classes)
    valid_pred = valid_gt[ip]
    n = len(classes)
    # Keep an extra column for unknown predictions. No distance gate for IoU/OA.
    dense_gt = np.full(len(gt), n, dtype=np.int16)
    dense_pred = np.full(len(pred), n, dtype=np.int16)
    for i, raw in enumerate(classes):
        dense_gt[gt == raw] = i
        dense_pred[pred == raw] = i
    cells = dense_gt[valid_gt] * (n+1) + dense_pred[ig[valid_gt]]
    cm = np.bincount(cells, minlength=n*(n+1)).reshape(n, n+1)
    good_pred = valid_pred & (dp <= THRESHOLD) & (pred == gt[ip])
    good_gt = valid_gt & (dg <= THRESHOLD) & (gt == pred[ig])
    counts = dict(
        gt_total=int(valid_gt.sum()), gt_correct=int(good_gt.sum()),
        pred_total=int(valid_pred.sum()), pred_correct=int(good_pred.sum()),
        gt_class_total=[int(np.sum(gt == c)) for c in classes],
        gt_class_correct=[int(np.sum(good_gt & (gt == c))) for c in classes],
        pred_class_total=[int(np.sum(valid_pred & (pred == c))) for c in classes],
        pred_class_correct=[int(np.sum(good_pred & (pred == c))) for c in classes],
        ignored_gt_samples=int((~valid_gt).sum()),
        unknown_pred_samples=int((dense_pred == n).sum()),
    )
    return {**confusion_metrics(cm), **counts, **gated_scores(counts)}


def aggregate(scores):
    """Pool point counts first; also report equal-weight per-building means."""
    cm = np.sum([s["confusion"] for s in scores], axis=0)
    result = confusion_metrics(cm)
    for key in ("gt_total", "gt_correct", "pred_total", "pred_correct",
                "ignored_gt_samples", "unknown_pred_samples",
                "gt_class_total", "gt_class_correct", "pred_class_total", "pred_class_correct"):
        result[key] = np.sum([s[key] for s in scores], axis=0).tolist()
    for name, key in (("shape_miou", "miou"), ("mean_building_oa", "oa")):
        values = [s[key] for s in scores if s[key] is not None]
        result[name] = float(np.mean(values)) if values else None
    return {**result, **gated_scores(result)}
