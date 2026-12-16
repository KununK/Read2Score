"""Advanced history-dependent baselines, fitted independently in each held-out fold."""
import numpy as np

if __package__:
    from .advanced_sparse import sparse_eval
    from .advanced_essence import essence
    from .advanced_tailored import tailored
else:
    from advanced_sparse import sparse_eval
    from advanced_essence import essence
    from advanced_tailored import tailored


def fit_predict(train, test, text_dist, k, seed):
    """Return {method: (estimates, selected item indices)} in the target's original order."""
    train = np.asarray(train, dtype=float)
    if len(train) < 2 or not 1 <= k <= train.shape[1] or train.shape[1] != test.shape[1]:
        raise ValueError('Need at least two historical systems and a feasible item budget.')
    perm = np.random.default_rng(seed).permutation(len(train))
    split = int(np.ceil(.2 * len(train)))
    fit, validation = train[perm[split:]], train[perm[:split]]
    results = {
        'SparseEval': sparse_eval(fit, validation, test, k, seed),
        'EssenceBench': essence(fit, validation, test, np.asarray(text_dist), k, seed),
        'TailoredBench': tailored(train, test, k, seed),
    }
    for method, (pred, items) in results.items():
        if pred.shape != (len(test),) or not np.all((pred >= 0) & (pred <= 1)):
            raise RuntimeError(f'{method} returned an invalid prediction')
        if items.shape != (len(test), k) or np.any(np.diff(np.sort(items, axis=1)) == 0):
            raise RuntimeError(f'{method} violated the fixed budget')
    return results
