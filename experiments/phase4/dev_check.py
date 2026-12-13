from analysis import *
rs=jsonl(ev.PROFILE)[:100];ids=[r['instance_id'] for r in rs];_,y=ev.matrix('development',ids);dist=squareform(pdist(y.T,'hamming'))
out=[]
for ranking,rows in [('pool',ev.features(ids)),('global',rs)]:
    maps=[Map(rows,k).dist for k in ('interaction','')]
    for vec,mask in [('offdiag',np.triu_indices(100,1)),('incldiag',np.triu_indices(100)),('all',np.indices((100,100)))]:
        res=[]
        for dx in maps:
            x=dx[tuple(mask)].ravel();z=dist[tuple(mask)].ravel()
            res.append((pearsonr(x,z).statistic,spearmanr(x,z).statistic))
        out.append(dict(rank=ranking,pairs=vec,pearson_two=res[0][0],pearson_three=res[1][0],spearman_two=res[0][1],spearman_three=res[1][1]))
dump('development_conventions.csv',out)
