"""Exact bidirectional nearest neighbors for the Building3D++ CUDA evaluator.

SciPy builds the spatial index on the CPU. Traversal and all point-to-point
distances run in double precision on the current CUDA device.
"""

import hashlib
from collections import OrderedDict
from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree


_KERNEL = r"""
__device__ inline double box_distance_sq(const double* b, double x, double y, double z) {
    double dx = fmax(fmax(b[0] - x, 0.), x - b[3]);
    double dy = fmax(fmax(b[1] - y, 0.), y - b[4]);
    double dz = fmax(fmax(b[2] - z, 0.), z - b[5]);
    return dx*dx + dy*dy + dz*dz;
}

extern "C" __global__ void exact_query(
    const double* q, const double* data, const long long* ids,
    const int* left, const int* right, const int* start, const int* end,
    const double* boxes, int nq, double* out, long long* arg
) {
    int t = blockDim.x * blockIdx.x + threadIdx.x;
    if (t >= nq) return;

    const double* p = q + 3LL*t;
    double x = p[0], y = p[1], z = p[2];
    double best = 1.7976931348623157e308;
    long long hit = 0;
    int stack[64], sp = 0;
    stack[sp++] = 0;

    while (sp) {
        int node = stack[--sp];
        // Keep boxes close to the pruning boundary to avoid roundoff errors.
        double limit = best * (1. + 1e-14);
        if (box_distance_sq(boxes + 6LL*node, x, y, z) > limit) continue;

        if (left[node] < 0) {
            for (int i = start[node]; i < end[node]; ++i) {
                long long k = ids[i];
                double ax = x - data[3*k], ay = y - data[3*k+1], az = z - data[3*k+2];
                double d = ax*ax + ay*ay + az*az;
                // Break exact ties by original row index, not traversal order.
                if (d < best || (d == best && k < hit)) {
                    best = d;
                    hit = k;
                }
            }
        } else {
            int a = left[node], b = right[node];
            double da = box_distance_sq(boxes + 6LL*a, x, y, z);
            double db = box_distance_sq(boxes + 6LL*b, x, y, z);
            // Push the farther child first to visit the closer child next.
            if (da < db) {
                if (db <= limit) stack[sp++] = b;
                if (da <= limit) stack[sp++] = a;
            } else {
                if (da <= limit) stack[sp++] = a;
                if (db <= limit) stack[sp++] = b;
            }
        }
    }
    out[t] = sqrt(best);
    arg[t] = hit;
}
"""


@lru_cache(maxsize=1)
def _cuda():
    # Keep help, input validation and metric-only imports usable without CUDA.
    try:
        import cupy as cp
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "Install one CuPy wheel matching your CUDA toolkit (cupy-cuda12x "
            "or cupy-cuda13x) and make sure the CUDA libraries are available."
        ) from exc

    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("No visible CUDA device")
    except cp.cuda.runtime.CUDARuntimeError as exc:
        raise RuntimeError("Cannot initialize CUDA. Check the NVIDIA driver and CUDA runtime.") from exc

    # Disable fused multiply-add to reproduce the benchmark's distance comparisons.
    kernel = cp.RawKernel(_KERNEL, "exact_query", options=("--fmad=false",))
    return cp, kernel


def gpu_name() -> str:
    """Return the device used for queries, raising if CUDA is unavailable."""
    cp, _ = _cuda()
    name = cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())["name"]
    return name.decode() if isinstance(name, bytes) else str(name)


@lru_cache(maxsize=None)
def _pool(device):
    # Use a dedicated pool so the evaluator does not change other CuPy users' limits.
    cp, _ = _cuda()
    with cp.cuda.Device(device):
        pool = cp.cuda.MemoryPool()
        pool.set_limit(size=3 * 1024**3)
        return pool


def _flatten_tree(data):
    """Pack a balanced kd-tree and the tight bounding box of each subtree."""
    tree = cKDTree(data, leafsize=32, compact_nodes=True, balanced_tree=True)
    nodes = [tree.tree]
    depths = [0]
    left, right, start, end = [], [], [], []
    for i, node in enumerate(nodes):
        start.append(node.start_idx)
        end.append(node.end_idx)
        if node.split_dim < 0:
            left.append(-1)
            right.append(-1)
        else:
            left.append(len(nodes))
            right.append(len(nodes) + 1)
            nodes.extend((node.lesser, node.greater))
            depths.extend((depths[i] + 1, depths[i] + 1))

    depth = np.asarray(depths)
    if depth.max() >= 63:
        raise ValueError("Spatial tree exceeds CUDA traversal stack capacity")
    left, right, start, end = (np.asarray(a, dtype=np.int32) for a in (left, right, start, end))
    boxes = np.empty((len(nodes), 6), dtype=np.float64)
    leaves = np.flatnonzero(left < 0)
    leaves = leaves[np.argsort(start[leaves])]
    ordered = data[tree.indices]
    boxes[leaves, :3] = np.minimum.reduceat(ordered, start[leaves], axis=0)
    boxes[leaves, 3:] = np.maximum.reduceat(ordered, start[leaves], axis=0)
    for level in range(int(depth.max()) - 1, -1, -1):
        i = np.flatnonzero((depth == level) & (left >= 0))
        boxes[i, :3] = np.minimum(boxes[left[i], :3], boxes[right[i], :3])
        boxes[i, 3:] = np.maximum(boxes[left[i], 3:], boxes[right[i], 3:])
    return data, tree.indices.astype(np.int64, copy=False), left, right, start, end, boxes


# Multiple predictions can share identical sampled ground truth. Cache by content
# rather than array identity so reusing a mutable input buffer is safe.
_indexes = OrderedDict()


def _index_gpu(data):
    cp, _ = _cuda()
    digest = hashlib.blake2b(data.view(np.uint8), digest_size=16).digest()
    key = (cp.cuda.runtime.getDevice(), data.shape, digest)
    if key in _indexes:
        _indexes.move_to_end(key)
    else:
        _indexes[key] = tuple(cp.asarray(a) for a in _flatten_tree(data))
        if len(_indexes) > 24:
            _indexes.popitem(last=False)
    return _indexes[key]


def _query(points, data):
    cp, kernel = _cuda()
    index = _index_gpu(data)
    distances = cp.empty(len(points), dtype=cp.float64)
    indices = cp.empty(len(points), dtype=cp.int64)
    args = (cp.asarray(points), *index, np.int32(len(points)), distances, indices)
    kernel(((len(points) + 127) // 128,), (128,), args)
    return cp.asnumpy(distances), cp.asnumpy(indices)


def _points(values):
    points = np.ascontiguousarray(values, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not 0 < len(points) <= np.iinfo(np.int32).max:
        raise ValueError("Expected a non-empty (N, 3) point array with N fitting int32")
    if not np.isfinite(points).all():
        raise ValueError("Point coordinates must be finite")
    return points


def nearest(a, b):
    """Return (dist_a_to_b, index_in_b, dist_b_to_a, index_in_a) as NumPy arrays."""
    a, b = _points(a), _points(b)
    cp, _ = _cuda()
    pool = _pool(cp.cuda.runtime.getDevice())
    with cp.cuda.using_allocator(pool.malloc):
        da, ia = _query(a, b)
        db, ib = _query(b, a)
    return da, ia, db, ib
