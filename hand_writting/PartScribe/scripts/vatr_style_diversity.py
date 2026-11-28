"""Sanity check (plan 01 §5.9): do VATr++ outputs change with the writer? Mean pairwise |pixel difference| between the
images of 10 val writers for the same 6 words (resized 32x96). Usage: python scripts/vatr_style_diversity.py CKPT [CKPT ...]
"""
import sys, argparse, itertools; sys.path.insert(0,'.')
import numpy as np, torch, torch.nn.functional as F
from partscribe.datasets import Batcher
from partscribe.runtime import VATR, load_split
from partscribe.vatr_backend import STYLE_W, VATrBackend
a=argparse.Namespace(dataset='vn',no_holdout=False,vn_data='data/vn',vn_manifest=str(VATR/'files/vietnamese/manifest.json'))
ds=load_split(a,'val')
TEXTS=['người','cách','không','nhưng','thành','được']
for ck in sys.argv[1:]:
    v=VATrBackend(ck,'cuda'); bt=Batcher(ds,lambda t:True,n_support=v.n_support,support_width=STYLE_W,seed=0)
    outs=[]
    for w in bt.writers[:10]:
        i=bt.targets[w][0]; b=bt.collate([i]*len(TEXTS),[bt.support_for(i)]*len(TEXTS))
        ims=v.generate(TEXTS,b['support'],b['support_width'])
        outs.append([F.interpolate(x[None,None].float(),size=(32,96),mode='bilinear')[0,0] for x in ims])
    d=[float(torch.stack([(outs[p][k]-outs[q][k]).abs().mean() for k in range(len(TEXTS))]).mean()) for p,q in itertools.combinations(range(len(outs)),2)]
    print(ck.split('/')[-2], 'mean pairwise |diff| between writers', round(np.mean(d),4), 'min', round(min(d),4))
