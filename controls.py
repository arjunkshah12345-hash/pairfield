import neural as n
import numpy as np
import json
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from scipy.sparse import triu
from pathlib import Path

def scramble(w,seed):
    u=triu(w,1).tocsr()
    ratios=triu(n.topology(w),1).tocsr().data/u.data
    u.data*=np.random.default_rng(seed).permutation(ratios)
    return u+u.T

def run():
    rows=[]
    gallery={}
    for seed in range(5):
        t,h,q=n.split(seed)
        x,g=n.views(t)
        def pca(v):
            return normalize(PCA(32,svd_solver='full').fit(v[t].numpy()).transform(v.numpy()))
        rows.append(dict(seed=seed,method='pca',**n.score(pca(x),pca(g),h,q)))
        n.EPOCHS=0
        a,b=[n.learn(v,t,n.build_knn_graph(v[t].numpy()),s+seed) for v,s in [(x,100),(g,200)]]
        rows.append(dict(seed=seed,method='untrained',**n.score(a,b,h,q)))
        n.EPOCHS=80
        a=n.learn(x,t,n.build_knn_graph(x[t].numpy()),100+seed)
        w=n.corrupt_graph_edge_swaps(n.build_knn_graph(g[t].numpy()),.5,np.random.default_rng(900+seed))
        b=n.learn(g,t,scramble(w,seed),200+seed)
        rows.append(dict(seed=seed,method='scrambled',**n.score(a,b,h,q)))
        if seed==0:
            gallery['images']=n.load_digits().images[q].astype(int).reshape(-1,64).tolist()
            for name,graph in [('raw',w),('topology',n.topology(w))]:
                b=n.learn(g,t,graph,200)
                r=n.orthogonal_procrustes(b[h],a[h])[0]
                gallery[name]=(b[q]@r@a[q].T).argmax(1).tolist()
    Path('controls.json').write_text(json.dumps(rows,indent=2))
    Path('gallery.json').write_text(json.dumps(gallery,separators=(',',':')))
if __name__=='__main__':
    run()
