import numpy as np
METRICS=['selection_rate','tpr','fpr']

def group_metrics(y,p):
    y=np.asarray(y); p=np.asarray(p)
    tp=int(((y==1)&(p==1)).sum()); fp=int(((y==0)&(p==1)).sum())
    tn=int(((y==0)&(p==0)).sum()); fn=int(((y==1)&(p==0)).sum())
    n=len(y); positive=tp+fn; negative=fp+tn
    return dict(n=n,positive=positive,negative=negative,predicted_positive=tp+fp,tp=tp,tn=tn,fp=fp,fn=fn,
                selection_rate=(tp+fp)/n if n else np.nan,tpr=tp/positive if positive else np.nan,fpr=fp/negative if negative else np.nan)
