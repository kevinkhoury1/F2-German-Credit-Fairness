import numpy as np
import pandas as pd
from .data import GROUPS

VARIANTS={'baseline':None,'age':'age_group','sex':'sex','joint':'intersection'}

def weights(train, attribute):
    """Equal total weight in each observed group-label cell, using training only."""
    observed=train.groupby([attribute,'target']).size()
    n=len(train); k=len(observed)
    if n==0: raise ValueError('Empty training set')
    lookup=n/(k*observed)
    w=np.array([lookup.loc[(g,y)] for g,y in zip(train[attribute],train.target)])
    rows=[]
    for g in GROUPS[attribute]:
        for y in [0,1]:
            count=int(observed.get((g,y),0))
            value=float(lookup.get((g,y),np.nan))
            rows.append(dict(group=g,label=y,count=count,weight=value,weighted_total=count*value if count else 0,missing=count==0))
    assert np.isclose(w.mean(),1)
    assert np.all(w>0)
    return w,pd.DataFrame(rows),dict(weight_min=w.min(),weight_max=w.max(),weight_mean=w.mean(),effective_sample_size=w.sum()**2/(w*w).sum())
