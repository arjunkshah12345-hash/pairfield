"""Inductive positive-pair learning. No labels, shared weights, or test-time fitting."""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn.functional import normalize
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from scipy.linalg import orthogonal_procrustes
from experiment import build_knn_graph, corrupt_graph_edge_swaps

torch.set_num_threads(1)
EPOCHS = 80

def split(seed):
    ids = np.random.default_rng(700+seed).permutation(1797)
    return ids[:1100], ids[1100:1397], ids[1397:]

def views(train):
    x = load_digits().images
    gy,gx = np.gradient(x,axis=(1,2))
    g = np.stack([gx,gy,np.hypot(gx,gy)],axis=1)
    for v in (x,g):
        v = v.reshape(len(x),-1)
        yield torch.tensor(StandardScaler().fit(v[train]).transform(v),dtype=torch.float32)

def topology(w):
    b = w.sign()
    return (w + w.multiply(b @ b)).tocsr()

def learn(x,train,w,seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(x.shape[1],128),nn.GELU(),nn.Linear(128,32))
    opt = torch.optim.AdamW(net.parameters(),lr=.003)
    # Exact expectation over positive pairs, plus VICReg-style variance and covariance.
    p = torch.tensor(w.toarray(),dtype=torch.float32)
    p /= p.sum()
    lap = torch.diag(p.sum(1))-p
    xt = x[train]
    for _ in range(EPOCHS):
        z = net(xt)
        inv = 2*(z*(lap@z)).sum()/z.shape[1]
        z = z-z.mean(0)
        cov = z.T@z/(len(train)-1)
        var = torch.relu(1-(cov.diag()+1e-4).sqrt()).mean()
        off = (cov-torch.diag(cov.diag())).square().sum()/z.shape[1]
        loss = 25*inv+25*var+off
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return normalize(net(x)).numpy().astype(float)

def score(a,b,anchors,test):
    r,_ = orthogonal_procrustes(b[anchors],a[anchors])
    sim = (b[test]@r)@a[test].T
    ranks = (sim>sim.diagonal()[:,None]).sum(1)+1
    return dict(top1=float((ranks==1).mean()),top5=float((ranks<=5).mean()),
                mrr=float((1/ranks).mean()))

def run():
    rows=[]
    for seed in range(5):
        train,anchors,test=split(seed)
        x,g=views(train)
        a=learn(x,train,build_knn_graph(x[train].numpy()),100+seed)
        clean=build_knn_graph(g[train].numpy())
        for noise in [0,.25,.5,.75]:
            w=corrupt_graph_edge_swaps(clean,noise,np.random.default_rng(900+seed))
            for method,graph in [('raw',w),('topology',topology(w))]:
                b=learn(g,train,graph,200+seed)
                m=score(a,b,anchors,test)
                shuffled=orthogonal_procrustes(b[anchors],a[np.random.default_rng(seed).permutation(anchors)])[0]
                null=float(((b[test]@shuffled@a[test].T).argmax(1)==np.arange(len(test))).mean())
                rows.append(dict(seed=seed,noise=noise,method=method,shuffled=null,**m))
        print(seed,[r['top1'] for r in rows[-8:]],flush=True)
    Path('neural.json').write_text(json.dumps(dict(rows=rows,epochs=EPOCHS),indent=2))

if __name__=='__main__':
    run()
