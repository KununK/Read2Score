"""Unsupervised question maps, controls and fixed-budget two-stage estimation."""
from collections import Counter
import re

import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist
from scipy.special import expit
from scipy.stats import rankdata


def medoids(distance, k, valid=None):
    """Deterministic BUILD initialization and within-cell medoid updates."""
    n = len(distance)
    valid = np.ones(n, bool) if valid is None else np.asarray(valid, bool)
    ids = np.arange(n)
    chosen = []
    nearest = np.full(n, np.inf)
    for _ in range(k):
        allowed = valid.copy()
        allowed[chosen] = False
        if not allowed.any():
            allowed[:] = True
            allowed[chosen] = False
        loss = np.minimum(distance[allowed], nearest).sum(axis=1)
        j = ids[allowed][np.argmin(loss)]
        chosen.append(j)
        nearest = np.minimum(nearest, distance[j])
    chosen = np.array(chosen)
    for _ in range(40):
        allocation = distance[:, chosen].argmin(axis=1)
        allocation[chosen] = np.arange(k)
        updated = chosen.copy()
        for j in range(k):
            cell = ids[allocation == j]
            candidates = cell[valid[cell]]
            if not candidates.size:
                continue
            losses = distance[np.ix_(candidates, cell)].sum(axis=1)
            updated[j] = candidates[losses.argmin()]
        if np.array_equal(updated, chosen):
            break
        chosen = updated
    allocation = distance[:, chosen].argmin(axis=1)
    allocation[chosen] = np.arange(k)
    return chosen, allocation


def issue_distance(statements):
    """Sparse sublinear word and bigram TF-IDF embedding, cosine dissimilarity."""
    vocab, indices, values, indptr = {}, [], [], [0]
    for s in statements:
        words = re.findall(r'\w+', s.lower())
        counts = Counter(words + [a+' '+b for a, b in zip(words, words[1:])])
        for term, count in counts.items():
            indices.append(vocab.setdefault(term, len(vocab)))
            values.append(1 + np.log(count))
        indptr.append(len(indices))
    x = sparse.csr_matrix((values, indices, indptr), shape=(len(statements),len(vocab)))
    x = x.multiply(1 + np.log((1+x.shape[0]) / (1+np.bincount(indices))))
    norm = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
    x = x.multiply(1 / np.maximum(norm[:,None], 1e-12))
    dist = np.maximum(0., 1 - (x @ x.T).toarray())
    np.fill_diagonal(dist, 0)
    return dist


def cells(group):
    return [np.flatnonzero(group == g) for g in np.unique(group)]


def quota(sizes, k, minimum=0):
    sizes = np.asarray(sizes)
    target = sizes * k / sizes.sum()
    out = np.minimum(sizes, minimum)
    assert out.sum() <= k <= sizes.sum()
    for _ in range(k-out.sum()):
        out[np.where(out < sizes, target-out, -np.inf).argmax()] += 1
    return out


def draw_stratified(groups, k, n, repeats, rng):
    """Merge smallest cells when necessary. Equal inclusion probability within cells."""
    groups = sorted(groups, key=len)
    if len(groups) > k:
        stop = len(groups)-k+1
        groups = [np.concatenate(groups[:stop])] + groups[stop:]
    weights = np.zeros((repeats, n))
    counts = quota([len(g) for g in groups], k, minimum=1)
    for g, count in zip(groups, counts):
        sample = rng.random((repeats, len(g))).argsort(axis=1)[:, :count]
        weights[np.arange(repeats)[:,None], g[sample]] = len(g) / (n*count)
    assert ((weights > 0).sum(axis=1)==k).all() and np.allclose(weights.sum(axis=1), 1)
    return weights


def ability(y, offset, slope=1., ridge=.25):
    """Unique MAP root. Supports batch-specific offsets."""
    lo, hi = np.full((len(y),1),-30.), np.full((len(y),1),30.)
    for _ in range(48):
        mid = (lo+hi)/2
        grad = ((y-expit(mid*slope-offset))*slope).sum(axis=1,keepdims=True)-ridge*mid
        lo = np.where(grad>0, mid, lo)
        hi = np.where(grad>0, hi, mid)
    return (lo+hi)/2


class Map:
    """Each view has bounded distance. Discount rare module differences within a repo."""
    def __init__(self, rows, omit=''):
        self.n = n = len(rows)
        def col(k):
            return np.array([r[k] for r in rows])
        self.repo = col('repo')
        self.valid = col('valid').astype(bool)
        self.b = col('b') if omit != 'difficulty' else np.zeros(n)
        self.domain = omit != 'domain'
        self.cache = {}

        def ranks(names):
            x = np.column_stack([col(k) for k in names])
            return (rankdata(x, axis=0)-.5)/n

        issue = ranks(['issue_length','traceback','code_block'])
        process = ranks(['model_calls','files','directories','search_share','forced_final_call'])
        module = col('main_module')
        components = {
            'domain': (.6*(self.repo[:,None] != self.repo) + .2*(module[:,None] != module)
                       + .2*cdist(issue,issue, 'cityblock')/issue.shape[1]),
            'interaction': cdist(process,process,'cityblock')/process.shape[1],
            'difficulty': abs(expit(self.b)[:,None] - expit(self.b))
        }
        self.dist = np.mean([v for k,v in components.items() if k != omit],axis=0)
        self.strata = cells(self.repo) if self.domain else [np.arange(n)]
        self.strata = [g for g in self.strata if len(g)]
        self.valid_counts = [self.valid[g].sum() for g in self.strata]

    def core(self, count):
        if count in self.cache:
            return self.cache[count]
        # Reallocate quotas away from invalid tasks before selecting representatives.
        counts = quota([len(g) for g in self.strata], count)
        counts = np.minimum(counts, self.valid_counts)
        while counts.sum() < count:
            deficit = np.array([len(g) for g in self.strata])*count/self.n-counts
            free = counts < self.valid_counts
            if not free.any():
                raise ValueError("Insufficient valid readings for requested core")
            counts[np.where(free,deficit,-np.inf).argmax()] += 1
        selected = []
        for g, m in zip(self.strata, counts):
            if m:
                chosen, _ = medoids(self.dist[np.ix_(g,g)], m, self.valid[g])
                selected.extend(g[chosen])
        selected = np.array(selected)
        self.cache[count] = selected
        return selected

    def route(self, shared, theta, k, alpha, diversity):
        p = expit(theta - alpha*self.b)
        info = 4*p*(1-p)
        selected = list(shared)
        # Cap each domain by its expected share among the routed items, rounded up.
        cap = {self.repo[g[0]]:int(np.ceil((k-len(shared))*len(g)/self.n)) for g in self.strata}
        count = Counter()
        available = self.valid.copy()
        available[shared] = False
        nearest = self.dist[shared].min(axis=0)
        while len(selected) < k:
            if self.domain:
                eligible = available & np.array([count[r] < cap[r] for r in self.repo])
                if not eligible.any():
                    eligible = available
            else:
                eligible = available
            assert eligible.any()
            score = info + diversity * nearest
            j = np.where(eligible,score,-np.inf).argmax()
            count[self.repo[j]] += 1
            available[j] = False
            selected.append(j)
            nearest = np.minimum(nearest, self.dist[j])
        return np.array(selected)

    def estimate(self, y, k, alpha, shared, diversity):
        core = self.core(int(np.ceil(k * shared)))
        offsets = self.b * alpha
        first = y[:,core]
        levels = ability(first, offsets[core])[:,0]
        routes = {level:self.route(core, level, k, alpha, diversity) for level in np.unique(levels)}
        selected = np.stack([routes[t] for t in levels])
        observed = np.take_along_axis(y,selected,axis=1)
        assert all(len(set(row)) == k for row in selected) and self.valid[selected].all()
        theta = ability(observed, offsets[selected])
        full = expit(theta - offsets)
        rasch = full.mean(axis=1)
        # Nearest-selected poststrata give a generalized regression correction.
        corrected, weighted = [], []
        for ids, responses, pred in zip(selected, observed, full):
            assigned = self.dist[:,ids].argmin(axis=1)
            assigned[ids] = np.arange(k)
            weights = np.bincount(assigned,minlength=k) / self.n
            corrected.append(pred.mean()+weights@(responses-pred[ids]))
            weighted.append(weights@responses)
        return dict(rasch=rasch, greg=np.clip(corrected,0,1), mean=observed.mean(axis=1),
                    weighted=np.array(weighted), selected=selected, core=core, levels=levels, theta=theta[:,0])
