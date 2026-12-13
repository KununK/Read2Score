"""Unsupervised task map. Labels are not an input to the reader, ranking or distance."""
import sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from scipy.spatial.distance import cdist
from scipy.special import expit
sys.path.insert(1,str(Path(__file__).resolve().parents[1]/'phase3'))
from methods import Map, cells, issue_distance, medoids
from profiles import rank_difficulty
class UniversalMap(Map):
    def __init__(self, tasks, ratings):
        assert len(tasks)==len(ratings)==len({t['id'] for t in tasks})
        records=[dict(ratings[t['id']]) for t in tasks]
        rank_difficulty(records)
        self.n=n=len(tasks);self.valid=np.array([r['valid'] for r in records],bool)
        self.b=np.array([r['b'] for r in records]);self.cache={};self.domain=True
        text=[t['text'] for t in tasks];self.text_distance=T=issue_distance(text)
        cats=[t.get('category') for t in tasks]
        if not all(cats):
            _,labels=medoids(T,max(1,round(n**.5)))
            cats=[c or 'topic-'+str(i) for c,i in zip(cats,labels)]
        self.repo=np.array(cats)
        sets=[set(t.get('tools') or t.get('subdomain') or []) for t in tasks]
        sub=T.copy()
        for i in range(n):
            for j in range(i):
                if sets[i] and sets[j]:
                    sub[i,j]=sub[j,i]=1-len(sets[i]&sets[j])/len(sets[i]|sets[j])
        structure=np.array([[len(t['text']),t.get('turns',1),int('```' in t['text'])] for t in tasks])
        ranks=(rankdata(structure,axis=0)-.5)/n
        self.domain_distance=.6*(self.repo[:,None]!=self.repo)+.2*sub+.2*cdist(ranks,ranks,'cityblock')/ranks.shape[1]
        self.dist=.5*self.domain_distance+.5*abs(expit(self.b)[:,None]-expit(self.b))
        self.strata=cells(self.repo);self.valid_counts=[self.valid[g].sum() for g in self.strata]
