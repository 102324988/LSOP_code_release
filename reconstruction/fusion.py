"""Point fusion, witness generation, and coverage-aware selection."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from .selection import apply_actions, pick, protection_samples, replace, voxel_order
from .stereo import angular_links


TOLERANCE = .02
REPLACEMENT = {"maximum_fraction": .05, "maximum_swaps": 12, "victim_tail_fraction": .25}


def query(points, view, depths):
    y, x, z, inside = view.project(points)
    depth, quality = depths
    valid = inside & np.isfinite(depth[y, x])
    return np.where(valid, z - depth[y, x], np.inf), np.where(valid, quality[y, x], 0.)


def anchor_cloud(views, depths, links):
    chunks = []
    for i, sources in links.items():
        xyz, _, _ = views[i].backproject(depths[i][0])
        consistent = [np.abs(query(xyz, views[j], depths[j])[0]) <= .075 for j in sources]
        chunks.append(xyz[np.any(consistent, axis=0)])
    anchor = np.concatenate(chunks)
    if not len(anchor):
        raise ValueError("Four-view stereo produced no consistent anchor points")
    return anchor


def joint_cloud(views, maps):
    points = np.concatenate([view.backproject(maps[i][0])[0] for i, view in enumerate(views)])
    support, free = [], []
    for i, view in enumerate(views):
        error, quality = query(points, view, maps[i])
        good = quality >= .10
        support.append(np.where(good & (np.abs(error) <= .030),
                                quality * np.exp(-.5 * (error / .015)**2), 0.))
        free.append(good & (error < -.040) & (quality >= .25))
    support = np.asarray(support)
    best = np.partition(support, -2, axis=0)[-2:]
    keep = (best[0] >= .10) & (np.sum(free, axis=0) < 2)
    strength = .85 * np.sqrt(np.prod(best, axis=0)) + .15 * np.minimum((support >= .10).sum(0) / 4., 1.)
    points, strength = points[keep], strength[keep].astype(np.float32)
    dedup = voxel_order(points, np.argsort(-strength, kind="stable"), .015)
    return points[dedup], strength[dedup]


def rgb_witness(views, stereo, pairs, anchor):
    links = {i: [j] for a, b in pairs for i, j in ((a, b), (b, a))}
    depths = stereo.depths(views, links)
    groups = []
    for a, b in pairs:
        both, scores = [], []
        for i, j in ((a, b), (b, a)):
            depth, quality = depths[i]
            xyz, y, x = views[i].backproject(depth)
            error, other_quality = query(xyz, views[j], depths[j])
            strength = np.minimum(quality[y, x], other_quality)
            keep = ((np.abs(error) <= .035) & (strength >= .10)
                    & (anchor.query(xyz)[0] > .04))
            both.append(xyz[keep])
            scores.append(strength[keep])
        groups.append((np.concatenate(both), np.concatenate(scores)))
    trees = [cKDTree(points) for points, _ in groups]
    samples, weights = [], []
    for i, (points, confidence) in enumerate(groups):
        support = np.zeros(len(points), dtype=np.float32)
        for j, (tree, (_, other)) in enumerate(zip(trees, groups, strict=True)):
            if i == j or not len(other):
                continue
            distance, neighbor = tree.query(points)
            quality = np.where(distance <= TOLERANCE, np.sqrt(confidence * other[neighbor]) *
                               np.exp(-.5 * (distance / TOLERANCE)**2), 0.)
            support = np.maximum(support, quality)
        keep = support > 0
        samples.append(points[keep])
        weights.append(support[keep])
    points, weight = np.concatenate(samples), np.concatenate(weights)
    selected = voxel_order(points, np.argsort(-weight, kind="stable"), .015)
    return points[selected], weight[selected]


def reconstruct(views, stereo, arm, pairs=(), radial=None, match_paths=False):
    joined = angular_links(views, 3, 8., 65., 24., strict=False)
    if arm == "geomvsnet":
        points, _ = joint_cloud(views, stereo.depths(views, joined))
        return points, {"anchors": 0, "optional": len(points), "views": joined, "swaps": 0}
    anchor_links = angular_links(views[:4], 2, 5., 95., 35., strict=True)
    anchor = anchor_cloud(views[:4], stereo.depths(views[:4], anchor_links), anchor_links)
    prefix = anchor[voxel_order(anchor, np.arange(len(anchor)), .02)]
    points, geometry = joint_cloud(views, stereo.depths(views, joined))
    anchor_tree = cKDTree(anchor)
    distance = anchor_tree.query(points)[0]
    valid = (distance > .02) & (cKDTree(prefix).query(points)[0] >= .02)
    points, geometry, distance = points[valid], geometry[valid], distance[valid]
    budget = int(np.ceil(len(prefix) * .05))
    rank = .9 * geometry + .1 * np.minimum(distance / .14, 1.)
    ids = pick(points, np.column_stack((rank, geometry)), prefix, budget, TOLERANCE)
    baseline = points[ids]
    info = {"anchors": len(prefix), "optional": budget, "eligible_candidates": len(points),
            "views": joined, "swaps": 0}
    stereo_output = np.vstack((prefix, baseline))
    if arm == "joint":
        return stereo_output, info
    witness, weight = rgb_witness(views, stereo, pairs, anchor_tree)
    unused = np.ones(len(points), dtype=bool)
    unused[ids] = False
    proposals = points[unused]
    protected = protection_samples(prefix, baseline, proposals, geometry[unused], .35, TOLERANCE)
    scores = {"guarded": geometry}
    if callable(radial):
        for name, mass in radial(views, points, anchor).items():
            scores[name] = .9 * geometry + .1 * ((rankdata(mass) - 1.) / max(len(mass) - 1, 1))
    paths = {}
    for name, signal in scores.items():
        _, paths[name] = replace(prefix, baseline, signal[ids], proposals,
                                 np.column_stack((signal[unused], geometry[unused])),
                                 witness, weight, REPLACEMENT, TOLERANCE, protected)
    common = min(map(len, paths.values()))
    outputs = {"joint": (stereo_output, info)}
    combined = arm in ("comparison", "geometry_pair")
    for name in paths if combined else (arm,):
        count = common if match_paths or arm == "comparison" else len(paths[name])
        actions = paths[name][:count]
        cloud = np.vstack((prefix, apply_actions(baseline, proposals, actions)))
        if (cKDTree(cloud).query(protected)[0] > TOLERANCE + 1e-8).any():
            raise RuntimeError("A protected proxy lost coverage")
        outputs[name] = (cloud, {**info, "swaps": count, "witnesses": len(witness),
                                "protected_proxies": len(protected),
                                "available_swaps": {key: len(path) for key, path in paths.items()},
                                "actions": actions})
    return outputs if combined else outputs[arm]
