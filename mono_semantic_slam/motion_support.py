"""Pure background selection and camera-local motion diagnostics.

Semantic surface labels are selection priors, not certification of static motion.
No pose is estimated, promoted, or added to an optimizer here. The caller owns
source timestamp synchronization and supplies model-specific class IDs from cfg.
"""
from numbers import Integral

import cv2
import numpy as np

from mono_semantic_slam.instance_tracking import decode_mask_rle


def build_background_mask(instances, shape, allowed_class_ids, margin_px=3, *,
                          extra_exclude=(), allow_unknown=False):
    """Return (bool mask, pixel/count diagnostics) from raw detection RLEs.

    Union explicitly allowed surface masks, subtract EVERY other detection and
    every mask in extra_exclude (caller-selected eligible tracked instances),
    then erode all boundaries including the image boundary. No area/score gate
    removes stuff masks. Unknown pixels are excluded unless explicitly enabled.
    Class IDs have no defaults: this model's YAML uses wall=92, floor=102,
    ceiling-merged=98; other models must supply their own IDs.
    Invalid RLE/shape raises ValueError instead of exposing unknown background.
    """
    def integer(value):
        if not isinstance(value, Integral) or isinstance(value, (bool, np.bool_)) or value < 0:
            raise ValueError("dimensions, class IDs and margin must be nonnegative integers")
        return int(value)

    if len(shape) != 2:
        raise ValueError("shape must be (height, width)")
    shape = tuple(integer(v) for v in shape)
    if min(shape) < 1 or shape[0] * shape[1] > 16_777_216:
        raise ValueError("invalid image shape or size limit")
    margin_px = integer(margin_px)
    if not isinstance(allow_unknown, (bool, np.bool_)):
        raise ValueError("allow_unknown must be bool")
    allowed_ids = {integer(v) for v in allowed_class_ids}
    allowed, excluded, observed = (np.zeros(shape, bool) for _ in range(3))
    n_allowed = n_excluded = n_extra = 0
    for record in instances:
        mask = decode_mask_rle(record["mask_rle"], shape)
        class_id = integer(record["class_id"])
        observed |= mask
        if class_id in allowed_ids:
            allowed |= mask
            n_allowed += 1
        else:
            excluded |= mask
            n_excluded += 1
    tracked = np.zeros(shape, bool)
    for mask in extra_exclude:
        mask = np.asarray(mask)
        if mask.shape != shape or mask.dtype.kind not in "biu" or np.any((mask != 0) & (mask != 1)):
            raise ValueError("extra_exclude must contain same-shape binary masks")
        tracked |= mask.astype(bool)
        n_extra += 1
    unknown = ~observed
    candidate = (allowed | (unknown if allow_unknown else False)) & ~excluded & ~tracked
    result = candidate.copy()
    if margin_px:
        result = cv2.erode(result.astype(np.uint8), np.ones((3, 3), np.uint8),
                           iterations=margin_px, borderType=cv2.BORDER_CONSTANT,
                           borderValue=0).astype(bool)
    return result, {
        "n_allowed": n_allowed, "n_excluded": n_excluded, "n_extra_exclude": n_extra,
        "allowed_pixels": int(allowed.sum()), "unknown_pixels": int(unknown.sum()),
        "excluded_pixels": int(excluded.sum()), "tracked_excluded_pixels": int(tracked.sum()),
        "candidate_pixels": int(candidate.sum()), "background_pixels": int(result.sum()),
        "eroded_pixels": int(candidate.sum() - result.sum()),
    }


def assess_motion_support(previous_scan, current_scan, T_previous_current, cfg=None):
    """Diagnose a supplied current-camera -> previous-camera transform, no GT.

    Only same-class planes with bidirectional point-to-plane RMS/median and
    finite sampled-support overlap can match. Matches must be mutual unique
    best candidates with a score gap. Edges and corners are never pseudo point
    features. Full 6DOF information rank AND three independent normals are
    required; two nonparallel planes still leave translation unobservable.
    This diagnostic neither validates PnP nor enables any single-object fallback.

    cfg defaults: min_support=12, max_points=256, max_normal_deg=12,
    max_rms_m=.05, max_median_m=.03, support_distance_m=.15,
    min_overlap=.5, ambiguity_margin=.1, length_scale_m=1., eigen_ratio=.005.
    Support overlap uses nearest sampled 3D points in BOTH directions, so
    coplanar patches separated along their tangent cannot support each other.
    """
    cfg = {} if cfg is None else cfg
    limits = {k: float(cfg.get(k, v)) for k, v in {
        "max_normal_deg": 12., "max_rms_m": .05, "max_median_m": .03,
        "support_distance_m": .15, "min_overlap": .5, "ambiguity_margin": .1,
        "length_scale_m": 1., "eigen_ratio": .005}.items()}
    if any(not np.isfinite(v) or v <= 0 for v in limits.values()) or \
            limits["min_overlap"] > 1 or limits["eigen_ratio"] >= 1 or limits["max_normal_deg"] >= 90:
        raise ValueError("invalid motion support thresholds")
    minimum, cap = cfg.get("min_support", 12), cfg.get("max_points", 256)
    if any(not isinstance(v, Integral) or isinstance(v, (bool, np.bool_)) for v in (minimum, cap)) \
            or minimum < 3 or cap < minimum:
        raise ValueError("require 3 <= min_support <= max_points")
    result = dict(eligible=False, reason="invalid_transform", n_matches=0,
                  normal_rank=0, rms=None, median=None, info_rank=0, eigenvalues=[])
    T = np.asarray(T_previous_current, dtype=float)
    if T.shape != (4, 4) or not np.isfinite(T).all() or \
            not np.allclose(T[3], [0, 0, 0, 1], atol=1e-8, rtol=0) or \
            not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-6, rtol=0) or \
            not np.isclose(np.linalg.det(T[:3, :3]), 1., atol=1e-6, rtol=0):
        return result
    R, t = T[:3, :3], T[:3, 3]

    def planes(scan):
        out = []
        for patch in scan.planes:
            p, n, d = np.asarray(patch.points, float), np.asarray(patch.normal, float), float(patch.d)
            if p.ndim != 2 or p.shape[1] != 3 or n.shape != (3,) or \
                    not np.isfinite(p).all() or not np.isfinite(n).all() or \
                    not np.isfinite(d) or not np.isclose(np.linalg.norm(n), 1., atol=1e-6):
                raise ValueError("invalid plane geometry")
            if len(p) >= minimum:
                p = p[np.linspace(0, len(p) - 1, min(cap, len(p)), dtype=int)]
                out.append((patch.class_id, p, n, d))
        return out

    try:
        previous, current = planes(previous_scan), planes(current_scan)
    except (ValueError, TypeError, AttributeError):
        result["reason"] = "invalid_geometry"
        return result
    costs = np.full((len(previous), len(current)), np.inf)
    evidence = {}
    for i, (cls_a, a, na, da) in enumerate(previous):
        for j, (cls_b, b, nb, db) in enumerate(current):
            if cls_a != cls_b:
                continue
            rotated, nb_rot = b @ R.T, R @ nb
            angle = np.degrees(np.arccos(np.clip(abs(na @ nb_rot), 0, 1)))
            if angle > limits["max_normal_deg"]:
                continue
            forward = (rotated + t) @ na - da
            reverse = ((a - t) @ R) @ nb - db
            rms = max(float(np.sqrt(np.mean(r * r))) for r in (forward, reverse))
            median = max(float(np.median(np.abs(r))) for r in (forward, reverse))
            if rms > limits["max_rms_m"] or median > limits["max_median_m"]:
                continue
            distances = np.sum((a[:, None, :] - (rotated + t)[None, :, :]) ** 2, axis=2)
            support_b, support_a = (distances.min(axis=axis) <= limits["support_distance_m"] ** 2
                                    for axis in (0, 1))
            overlap = min(float(support_a.mean()), float(support_b.mean()))
            if overlap < limits["min_overlap"] or min(support_a.sum(), support_b.sum()) < minimum:
                continue
            costs[i, j] = rms / limits["max_rms_m"] + angle / limits["max_normal_deg"] + 1 - overlap
            evidence[i, j] = (rms, median, rotated[support_b], nb_rot, a[support_a] - t)

    def unique_best(values, index):
        ordered = np.sort(values)
        return np.isfinite(values[index]) and int(np.argmin(values)) == index and \
            (len(ordered) == 1 or ordered[1] - ordered[0] >= limits["ambiguity_margin"])

    H, normals, errors, medians = np.zeros((6, 6)), [], [], []
    for (i, j), (rms, median, rotated, nb_rot, reverse_points) in evidence.items():
        if not unique_best(costs[i], j) or not unique_best(costs[:, j], i):
            continue
        na = previous[i][2]
        # Both Jacobians describe the same [translation, rotation] perturbation.
        for points, n, sign in ((rotated, na, 1.), (reverse_points, nb_rot, -1.)):
            J = sign * np.column_stack((np.broadcast_to(n, points.shape),
                                        np.cross(points, n) / limits["length_scale_m"]))
            H += .5 * (J.T @ J) / len(J)
        normals.append(na)
        errors.append(rms)
        medians.append(median)
    result["n_matches"] = len(normals)
    if not normals:
        result["reason"] = "ambiguous_matches" if evidence else "no_geometric_matches"
        return result
    eigenvalues = np.linalg.eigvalsh(H / len(normals))
    s = np.linalg.svd(normals, compute_uv=False)
    result.update(rms=max(errors), median=max(medians), eigenvalues=eigenvalues.tolist(),
                  normal_rank=int(np.sum(s > s[0] * np.sqrt(limits["eigen_ratio"]))),
                  info_rank=int(np.sum(eigenvalues > max(1e-12, eigenvalues[-1] * limits["eigen_ratio"]))))
    result["reason"] = ("insufficient_normal_rank" if result["normal_rank"] < 3 else
                        "insufficient_information_rank" if result["info_rank"] < 6 else "supported")
    result["eligible"] = result["reason"] == "supported"
    return result
