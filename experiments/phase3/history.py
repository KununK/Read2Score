"""History-dependent controls. Each instance sees only the corresponding train agents."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.spatial.distance import cdist

from methods import ability, medoids


def fit_2pl(train):
    """Single latent skill. Gaussian priors on ability, slope around 1, and intercept."""
    m, n = train.shape

    def objective(z):
        theta, a, d = z[:m,None], z[m:m+n], z[m+n:]
        logits = theta*a-d
        residual = expit(logits)-train
        loss = (np.logaddexp(0,logits)-train*logits).sum()
        loss += .5*(np.sum(theta**2)+np.sum((a-1)**2)+.25*np.sum(d**2))
        grad = np.r_[(residual@a)+theta[:,0], (residual*theta).sum(axis=0)+a-1,
                     -residual.sum(axis=0)+.25*d]
        return loss, grad

    bounds = [(None,None)]*m + [(.01,None)]*n + [(None,None)]*n
    init = np.r_[np.zeros(m),np.ones(n),np.zeros(n)]
    fit = minimize(objective,init,jac=True,bounds=bounds,method='L-BFGS-B',options={'maxiter':800})
    if not fit.success:
        raise ValueError(fit.message)
    return fit.x[:m,None], fit.x[m:m+n], fit.x[m+n:]


def krr_order(train, k):
    """Greedy variance conditioned on previous anchors via pivoted Cholesky."""
    x = train - train.mean(axis=0)
    gram = x.T@x/len(train)
    selected = []
    for _ in range(k):
        score = gram.diagonal().copy()
        score[selected] = -np.inf
        j = score.argmax()
        selected.append(j)
        gram -= np.outer(gram[:,j],gram[j])/(gram[j,j]+.01)
    return np.array(selected)


class Historical:
    def __init__(self, train, maxk):
        self.train = train
        self.truth = train.mean(axis=1)
        rate = train.mean(axis=0)
        self.mid = np.flatnonzero((rate >= .30) & (rate <= .70))
        self.extra = np.flatnonzero((rate < .30) | (rate > .70))
        self.extra = self.extra[np.argsort(abs(rate[self.extra]-.5),kind='stable')]
        self.krr = krr_order(train, maxk)
        theta, self.a, self.d = fit_2pl(train)
        curves = expit(theta*self.a-self.d)
        self.distance = cdist(curves.T, curves.T, 'euclidean')
        self.variance = train.var(axis=0,ddof=1).mean()
        # Nested, deterministic split of history to estimate the gp-IRT bias term.
        left, right = train[::2], train[1::2]
        _, a, d = fit_2pl(left)
        fit_theta = ability(right[:,::2],d[::2],a[::2],ridge=1.)
        fit = expit(fit_theta*a[1::2]-d[1::2]).mean(axis=1)
        self.bias2 = np.mean(abs(fit-right[:,1::2].mean(axis=1)))**2

    def deterministic(self, test, k):
        selected, cluster = medoids(self.distance,k)
        y = test[:,selected]
        theta = ability(y, self.d[selected], self.a[selected], ridge=1.)
        prob = expit(theta*self.a-self.d)
        prob[:,selected] = y
        p_irt = prob.mean(axis=1)
        weight = self.bias2 / max(self.bias2+self.variance/k,1e-12)
        gp_irt = weight * (y @ (np.bincount(cluster)/self.train.shape[1])) + (1-weight)*p_irt

        anchors = self.krr[:k]
        x, t = self.train[:,anchors], test[:,anchors]
        kernel = np.exp(-cdist(x,x,'hamming'))
        dual = np.linalg.solve(kernel+.01*np.eye(len(x)), self.truth-self.truth.mean())
        krr = np.exp(-cdist(t,x,'hamming')) @ dual + self.truth.mean()
        return {'p-IRT':p_irt, 'gp-IRT':gp_irt, 'Outcome-KRR':krr.clip(0,1)}, selected, anchors, weight

    def midrange(self, test, k, repeats, rng):
        m = len(self.mid)
        index = self.mid[rng.random((repeats,m)).argsort(axis=1)[:,:k]]
        if m < k:
            index = np.column_stack([index,np.tile(self.extra[:k-m],(repeats,1))])
        assert index.shape == (repeats,k)
        scores = self.train[:,index].mean(axis=-1).T
        xmean = scores.mean(axis=1,keepdims=True)
        centered = scores-xmean
        denom = (centered**2).sum(axis=1)
        slope = centered @ (self.truth-self.truth.mean()) / np.maximum(denom,1e-12)
        raw = test[:,index].mean(axis=-1).T
        adjusted = self.truth.mean()+slope[:,None]*(raw-xmean)
        return {'Mid-raw':raw,'Mid-linear':adjusted.clip(0,1)}
