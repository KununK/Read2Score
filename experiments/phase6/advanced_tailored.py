"""TailoredBench for single-target inductive evaluation with a charged probe set."""
import numpy as np
from scipy.spatial.distance import cdist, pdist, squareform


def _distance(sources):
    x = sources.T
    std = x.std(0)
    return squareform(pdist(x / np.where(std > 0, std, 1), 'cityblock'))


def _pam(distance, k, rng, probes=()):
    """PAM swaps with frozen probe medoids, full in-memory sampling.

    For each proposed incoming medoid, replacing an existing medoid only
    affects its own cell beyond the common gain from adding the new point.
    """
    n = len(distance)
    fixed = len(probes)
    unused = np.setdiff1d(np.arange(n), probes)
    selected = np.r_[np.asarray(probes, int), rng.choice(unused, k-fixed, replace=False)]
    if k == 1 and not fixed:
        selected[0] = distance.sum(0).argmin()
    elif k > fixed:
        for _ in range(5000):
            sub = distance[selected]
            assignment = sub.argmin(axis=0)
            first, second = np.partition(sub, 1, axis=0)[:2]
            improvement = np.maximum(first-distance, 0).sum(axis=1)
            # Reduction from adding a medoid minus cost of removing the old one.
            residual = np.clip(distance-first, 0, second-first)
            order = np.argsort(assignment, kind='stable')
            cells, starts = np.unique(assignment[order], return_index=True)
            penalty = np.zeros((n, k))
            penalty[:, cells] = np.add.reduceat(residual[:, order], starts, axis=1)
            gain = improvement[:, None] - penalty[:, fixed:]
            gain[selected] = -np.inf
            incoming, leaving = np.unravel_index(gain.argmax(), gain.shape)
            if gain[incoming, leaving] <= 1e-9:
                break
            selected[leaving + fixed] = incoming
    allocation = distance[selected].argmin(axis=0)
    allocation[selected] = np.arange(k)
    return selected, allocation


def tailored(train, test, k, seed):
    # Probe selection and source-count calibration use historical rows only.
    rng = np.random.default_rng(seed)
    probes, _ = _pam(_distance(train), (k + 1)//2, rng)
    probe_std = train[:, probes].std(0)
    scale = np.where(probe_std > 0, probe_std, 1.)
    source = train[:, probes] / scale
    pairs = pdist(source, 'cityblock')
    match_count = max(1, int(2 * np.count_nonzero(pairs <= pairs.mean()) / len(train)))
    distances = cdist(test[:, probes]/scale, source, 'cityblock')
    matches = np.argsort(distances, kind='stable')[:, :match_count]
    cache = {}
    selections, predictions = [], []
    for row, neighbors in enumerate(matches):
        key = tuple(sorted(map(int, neighbors)))
        if key not in cache:
            # Substream tied only to the historical subgroup, invariant to target order.
            local_rng = np.random.default_rng([seed, *key])
            hist = train[list(key)]
            chosen, assignment = _pam(_distance(hist), k, local_rng, probes)
            cache[key] = chosen, assignment, hist.mean(axis=0) + .5
        chosen, assignment, shifted_means = cache[key]
        correction = (test[row, chosen] + .5) / shifted_means[chosen]
        per_item = np.minimum(shifted_means * correction[assignment] - .5, 1.)
        predictions.append(np.clip(per_item.mean(), 0., 1.))
        selections.append(chosen)
    return np.asarray(predictions), np.stack(selections)
