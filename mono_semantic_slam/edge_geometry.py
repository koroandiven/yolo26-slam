"""Pure 3-D edge geometry shared by sequential tracking and GT audits."""
import numpy as np


def point_line(p, a, b):
    ab = b - a
    t = np.clip(float((p - a) @ ab / max(float(ab @ ab), 1e-12)), 0., 1.)
    return float(np.linalg.norm(p - (a + t * ab)))


def transform_edge(p0, p1, T):
    return (T[:3, :3] @ np.asarray(p0) + T[:3, 3],
            T[:3, :3] @ np.asarray(p1) + T[:3, 3])


def edge_metric(a, b):
    """Segment identity: clamped endpoint-to-segment distance and |direction cosine|.

    Partial visibility is common: a shorter collinear observation of the same
    edge still matches because distances are measured to the other segment.
    Disjoint collinear segments (no endpoint overlap) are not treated as the
    same observation; map promotion checks support intervals separately.
    """
    da = a[1] - a[0]
    db = b[1] - b[0]
    na, nb = np.linalg.norm(da), np.linalg.norm(db)
    if na < 1e-9 or nb < 1e-9:
        return float("inf"), 0.0
    cos = abs(float(da @ db / (na * nb)))
    dist = max(point_line(a[0], b[0], b[1]), point_line(a[1], b[0], b[1]),
               point_line(b[0], a[0], a[1]), point_line(b[1], a[0], a[1]))
    return dist, cos