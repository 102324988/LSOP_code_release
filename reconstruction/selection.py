"""Deterministic equal-budget selection from calibrated stereo candidates."""
import numpy as np
from scipy.spatial import cKDTree


def candidate_order(score):
    return np.lexsort((np.arange(len(score)), -score[:, 1], -score[:, 0]))


def voxel_order(points, order, voxel):
    keys = np.floor(points[order] / voxel).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    return order[np.sort(first)]


def pick(points, score, prefix, budget, spacing):
    """Prefer separated points and retain the requested budget on crowded surfaces."""
    order = candidate_order(score)
    if len(order) < budget:
        raise ValueError("Candidate pool is smaller than the budget")
    if budget == 0 or spacing == 0:
        return order[:budget]
    cloud = points[order]
    candidates = cKDTree(cloud)
    deferred = cKDTree(prefix).query(cloud)[0] < spacing
    choices = []
    for i in range(len(order)):
        if not deferred[i]:
            choices.append(i)
            deferred[candidates.query_ball_point(cloud[i], spacing)] = True
            if len(choices) == budget:
                break
    chosen = np.asarray(choices, dtype=np.intp)
    if len(chosen) < budget:
        free = np.ones(len(order), dtype=bool)
        free[chosen] = False
        chosen = np.r_[chosen, np.flatnonzero(free)[:budget - len(chosen)]]
    return order[chosen]


def protection_samples(prefix, baseline, proposals, geometry, threshold, tolerance):
    """Use independent locations from the unused stereo pool as coverage proxies."""
    samples = proposals[geometry >= threshold]
    covered = (cKDTree(baseline).query(samples)[0] <= tolerance
               ) & (cKDTree(prefix).query(samples)[0] > tolerance)
    return samples[covered]


def apply_actions(baseline, proposals, actions):
    selected = baseline.copy()
    for action in actions:
        selected[action["original_index"]] = proposals[action["candidate_index"]]
    return selected


def replace(prefix, baseline, base_quality, proposals, score, witness, weight, rule, tolerance,
            protected=None):
    """Keep the original witness rule and optionally preserve old stereo coverage."""
    selected = baseline.copy()
    if not len(baseline) or not len(witness) or not len(proposals):
        return selected, []
    if protected is None:
        protected = np.empty((0, 3), dtype=np.float32)
    n_witness = len(witness)
    n = len(baseline)
    limit = min(rule["maximum_swaps"], max(1, int(n * rule["maximum_fraction"])))
    first_victim = n - max(1, int(np.ceil(n * rule["victim_tail_fraction"])))
    destination = np.arange(first_victim, n)
    destination = destination[np.argsort(base_quality[destination], kind="stable")]
    tree = cKDTree(np.concatenate((witness, protected)))
    fixed, initial, candidates = [
        [np.asarray(indices, dtype=np.intp) for indices in tree.query_ball_point(points, tolerance)]
        for points in (prefix, baseline, proposals)
    ]
    counts = np.zeros(len(tree.data), dtype=np.int32)
    for ids in (*fixed, *initial):
        counts[ids] += 1
    active = cKDTree(prefix).query(proposals)[0] >= tolerance
    rank = candidate_order(score)
    actions, used = [], set()
    target_ids = [ids[ids < n_witness] for ids in candidates]
    for _ in range(limit):
        gain = np.asarray([weight[ids][counts[ids] == 0].sum() for ids in target_ids])
        gain[~active] = 0.
        source_order = rank[np.argsort(-gain[rank], kind="stable")]
        choice = None
        for k in source_order:
            if gain[k] <= 0:
                break
            for j in destination:
                if j in used or score[k, 0] < base_quality[j]:
                    continue
                unique = initial[j][counts[initial[j]] == 1]
                if (unique < n_witness).any() or not np.isin(unique, candidates[k]).all():
                    continue
                distances = np.linalg.norm(selected - proposals[k], axis=1)
                distances[j] = np.inf
                if distances.min() >= tolerance:
                    choice = int(k), int(j)
                    break
            if choice is not None:
                break
        if choice is None:
            break
        k, j = choice
        counts[initial[j]] -= 1
        counts[candidates[k]] += 1
        selected[j] = proposals[k]
        used.add(j)
        active[k] = False
        actions.append({"original_index": j, "candidate_index": k,
                        "incoming_quality": float(score[k, 0]), "outgoing_quality": float(base_quality[j]),
                        "new_witness_weight": float(gain[k])})
    return selected, actions
