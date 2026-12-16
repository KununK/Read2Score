"""SparseEval MLP, using only inner-fit rows for anchor search.

CPU adaptation of SparseEval/methods/gd_cluster_mlp.py. The input gradient
and residual correlation scores match generate_anchors_mlp_high.
"""
import numpy as np
from scipy.special import expit, ndtr
from scipy.spatial.distance import cdist
from scipy.stats import kendalltau


def _initial(train, k, rng):
    # L2-normalized signed response vectors, K-means++ and actual nearest items.
    x = (2 * train.T - 1) / np.sqrt(len(train))
    centers = [rng.integers(len(x))]
    loss = np.full(len(x), np.inf)
    for _ in range(k - 1):
        loss = np.minimum(loss, ((x - x[centers[-1]]) ** 2).sum(1))
        if not loss.sum():
            break
        centers.append(rng.choice(len(x), p=loss / loss.sum()))
    c = x[centers].copy()
    for _ in range(50):
        assignment = cdist(x, c, 'sqeuclidean').argmin(1)
        sums = np.zeros_like(c)
        np.add.at(sums, assignment, x)
        count = np.bincount(assignment, minlength=len(c))
        updated = np.divide(sums, count[:, None], out=c.copy(), where=count[:, None] > 0)
        if np.array_equal(c, updated):
            break
        c = updated
    chosen = np.unique(cdist(c, x, 'sqeuclidean').argmin(1))
    if len(chosen) < k:
        unused = np.setdiff1d(np.arange(len(x)), chosen)
        chosen = np.r_[chosen, rng.choice(unused, k - len(chosen), replace=False)]
    return chosen


def _forward(params, x, rng=None):
    layers = []
    for j in range(0, len(params) - 2, 2):
        z = x @ params[j] + params[j+1]
        mask = (rng.random(z.shape, dtype=np.float32) >= .1) / np.float32(.9) if rng else 1.
        cdf = ndtr(z)
        layers.append((x, z, cdf, mask))
        x = z * cdf * mask
    pred = expit(x @ params[-2] + params[-1])
    return pred, x, layers


def _gradient(params, x, target, rng=None):
    pred, hidden, layers = _forward(params, x, rng)
    delta = (2 / len(x)) * (pred - target) * pred * (1 - pred)
    grads = [hidden.T @ delta, delta.sum(0)]
    delta = delta @ params[-2].T
    for j in reversed(range(len(layers))):
        prev, z, cdf, mask = layers[j]
        delta *= mask * (cdf + z * np.exp(-.5 * z*z) / np.sqrt(np.float32(2*np.pi)))
        grads[:0] = [prev.T @ delta, delta.sum(0)]
        delta = delta @ params[2*j].T
    return pred, grads, delta


def _train(x, target, rng, validation=None):
    # One full batch per step. Small data makes a short validation interval necessary.
    dims = (x.shape[1], 128, 64, 32, 1)
    params = []
    for left, right in zip(dims, dims[1:]):
        scale = np.sqrt(1 / left)
        params.extend([rng.uniform(-scale, scale, (left, right)).astype('f'),
                       rng.uniform(-scale, scale, right).astype('f')])
    m = [np.zeros_like(w) for w in params]
    v = [np.zeros_like(w) for w in params]
    best_loss, best_tau, stale = np.inf, -np.inf, 0
    best = None
    for step in range(1, (1000 if validation else 100) + 1):
        _, grad, _ = _gradient(params, x, target, rng)
        eta = np.float32(5e-4 * np.sqrt(1 - .999 ** step) / (1 - .9 ** step))
        for u, a, b, g in zip(params, m, v, grad):
            a *= .9
            a += .1 * g
            b *= .999
            b += .001 * (g * g)
            u -= eta * a / (np.sqrt(b) + 1e-8)
        if validation and step % 10 == 0:
            val_x, val_y = validation
            pred = _forward(params, val_x)[0].ravel()
            loss = np.mean((pred - val_y) ** 2)
            tau = kendalltau(pred, val_y).statistic if np.ptp(val_y) and np.ptp(pred) else 0.
            if loss <= best_loss and tau >= best_tau:
                best_loss, best_tau, stale = loss, tau, 0
                best = [w.copy() for w in params]
            else:
                stale += 1
                if stale == 15:
                    break
    return best if best is not None else params


def sparse_eval(fit, valid, test, k, seed):
    rng = np.random.default_rng(seed)
    fit = np.asarray(fit, dtype='f')
    valid = np.asarray(valid, dtype='f')
    sel = _initial(fit, k, rng)
    target = fit.mean(axis=1, keepdims=True)
    for _ in range(10 if k < fit.shape[1] else 0):
        x = fit[:, sel]
        params = _train(x, target, rng)
        pred, _, input_grad = _gradient(params, x, target)
        weakest = np.abs(input_grad).mean(axis=0).argmin()
        candidates = np.abs((fit - .5).T @ (pred - target)).ravel()
        candidates[sel] = -1
        sel[weakest] = candidates.argmax()
    params = _train(fit[:, sel], target, rng, (valid[:, sel], valid.mean(1)))
    preds = _forward(params, np.asarray(test[:, sel], dtype='f'))[0].ravel()
    return preds.astype(float), np.tile(sel, (len(test), 1))
