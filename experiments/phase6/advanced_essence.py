"""Train-fold EssenceBench: redundant-item filter, spline GA, additive attribution."""
import numpy as np
from scipy.interpolate import BSpline


def _filter(fit, text_dist, k):
    center = fit - fit.mean(0)
    unit = center / np.maximum(np.linalg.norm(center, axis=0), 1e-12)
    totals = center.mean(1)
    rpbis = np.abs(unit.T @ totals) / max(np.linalg.norm(totals), 1e-12)
    valid = (fit.mean(0) <= .95) & (fit.std(0) >= .001) & (rpbis >= .05)
    redundant = np.triu((text_dist < .1) | ((unit.T @ unit) > .9), 1).any(1)
    keep = np.flatnonzero(valid & ~redundant)
    if len(keep) < k:
        # Re-admit lower-priority columns only to satisfy the common, exact K.
        other = np.setdiff1d(np.arange(fit.shape[1]), keep)
        order = np.lexsort((other, -rpbis[other], ~valid[other]))
        keep = np.r_[keep, other[order[:k-len(keep)]]]
    return keep


def _gam(scores, target):
    """The author's 25 cubic spline basis functions and D2 penalty, lambda=5."""
    if np.ptp(scores) < 1e-12:
        return lambda x: np.full_like(x, target.mean(), dtype=float)
    knots = np.r_[np.zeros(3), np.linspace(0., 1., 23), np.ones(3)]
    x = (scores - scores.min()) / np.ptp(scores)
    design = BSpline.design_matrix(x, knots, 3).toarray()
    d2 = np.diff(np.eye(25), 2, axis=0)
    # A free constant is already in the spline basis (partition of unity).
    coeff = np.linalg.lstsq(np.vstack([design, np.sqrt(5)*d2]),
                            np.r_[target, np.zeros(23)], rcond=None)[0]
    return BSpline(knots, coeff, 3)



def _ga(fit, valid, y_fit, y_valid, k, rng, group=False):
    size, elite, generations = (66, 6, 500) if group else (200, 20, 1000)
    d = fit.shape[1]
    gam = _gam(fit.mean(1), y_fit)
    def repair(bits):
        # Prioritize accepted bits, then tie-break uniformly within each class.
        noise = rng.random(bits.shape, dtype=np.float32)
        ids = np.argpartition(noise - bits, k-1, axis=1)[:, :k]
        return ids

    def fitness(population):
        x = fit @ population.T
        z = valid @ population.T
        lo = x.min(0)
        span = x.max(0) - lo
        normalized = np.divide(z-lo, span, out=np.zeros_like(z), where=span > 0)
        error = gam(np.clip(normalized, 0, 1)) - y_valid[:, None]
        return np.sqrt((error**2).mean(0))

    if d == k:
        pop = np.ones((1, d), dtype=bool)
        return fitness(pop)[0], np.arange(d), pop
    pop = np.zeros((size, d), bool)
    np.put_along_axis(pop, repair(pop), True, axis=1)
    best, stale = np.inf, 0
    for generation in range(generations+1):
        loss = fitness(pop)
        ordered = np.argsort(loss, kind='stable')
        if loss[ordered[0]] < best - 1e-12:
            best, stale = loss[ordered[0]], 0
        else:
            stale += 1
        if stale >= 40 or generation == generations:
            break
        parent_count = 2*(size-elite)
        # Three contestants sampled without replacement in every tournament.
        pairs = rng.integers(size, size=(parent_count, 3))
        for col in (1, 2):
            conflict = (pairs[:, :col] == pairs[:, [col]]).any(1)
            while np.any(conflict):
                pairs[conflict, col] = rng.integers(size, size=conflict.sum())
                conflict = (pairs[:, :col] == pairs[:, [col]]).any(1)
        parents = pop[pairs[np.arange(parent_count), loss[pairs].argmin(1)]]
        child = np.where(rng.random((size-elite,d), dtype=np.float32) < .5,
                         parents[::2], parents[1::2])
        child ^= rng.random(child.shape, dtype=np.float32) < 1/k
        pop[:elite] = pop[ordered[:elite]]
        pop[elite:] = False
        np.put_along_axis(pop[elite:], repair(child), True, axis=1)
    return float(loss[ordered[0]]), np.flatnonzero(pop[ordered[0]]), pop[ordered]


def _importance(fit, target, masks):
    """Binary main-effect boosting. Each 0/1 term has only two possible bins."""
    ids = np.stack([np.flatnonzero(mask) for mask in masks])
    cols = fit.T[ids].transpose(1, 0, 2).copy()
    cols -= cols.mean(axis=2, keepdims=True)
    norms = np.maximum((cols**2).sum(2), 1e-12)
    residual = np.tile(target - target.mean(), (len(ids), 1))
    effect = np.zeros_like(norms)
    for _ in range(25):
        for j, column in enumerate(cols):
            step = .05 * np.einsum('ij,ij->i', column, residual) / norms[j]
            effect[j] += step
            residual -= column * step[:, None]
    terms = np.abs(effect) * np.abs(cols).mean(2)
    counts = masks.sum(0)
    sums = np.bincount(ids.ravel(), weights=terms.T.ravel(), minlength=fit.shape[1])
    return sums / np.maximum(counts, 1)


def essence(fit, valid, test, text_dist, k, seed):
    rng = np.random.default_rng(seed)
    y_fit, y_valid = fit.mean(1), valid.mean(1)
    active = _filter(fit, text_dist, k)
    best = np.inf
    for _ in range(2):
        loss, ids, masks = _ga(fit[:, active], valid[:, active], y_fit, y_valid, k, rng)
        if loss < best:
            best, anchors = loss, active[ids]
        keep = max(k, (len(active)//4)*3)
        if keep >= len(active):
            break
        importance = _importance(fit[:, active], y_fit, masks)
        ranked = active[np.argsort(-importance, kind='stable')]
        group_best = np.inf
        for group in (ranked[:keep], ranked[-keep:], rng.choice(active, keep, replace=False)):
            loss, ids, _ = _ga(fit[:, group], valid[:, group], y_fit, y_valid, k, rng, True)
            if loss < group_best:
                group_best, active = loss, group
            if loss < best:
                best, anchors = loss, group[ids]

    # The upstream repository exports masks. Calibrate the selected fraction
    # against the original whole-benchmark score using all outer-training rows.
    x = np.r_[fit[:, anchors], valid[:, anchors]].mean(axis=1)
    y = np.r_[y_fit, y_valid]
    gam = _gam(x, y)
    test_fraction = test[:, anchors].mean(1)
    normalized = (test_fraction - x.min()) / max(1e-12, np.ptp(x))
    pred = np.clip(gam(np.clip(normalized, 0, 1)), 0, 1)
    return pred, np.tile(anchors, (len(test), 1))
