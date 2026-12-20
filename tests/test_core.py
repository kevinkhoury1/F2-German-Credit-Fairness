import numpy as np
import pandas as pd
import pytest
from credit_fairness.data import load_data,derive,predictors,config,EXCLUDED
from credit_fairness.fairness import group_metrics
from credit_fairness.bootstrap import interval,audit
from credit_fairness.reweighting import weights
from credit_fairness.power_analysis import positive_sample_size,total_applicants
from credit_fairness.preprocessing import build_pipeline
from sklearn.model_selection import train_test_split

def test_real_data():
    df,_=load_data(); assert len(df)==1000; assert df.target.sum()==700
    assert not df.isna().any().any()

def test_encoding_boundary():
    df=pd.DataFrame({'age':[24,25,26,20,30],'personal_status':['A91','A92','A93','A94','A95'],'original_target':[1,2,1,2,1]})
    d=derive(df); assert list(d.sex)==['men','women','men','men','women']
    assert list(d.target)==[1,0,1,0,1]; assert list(d.age_group)[:2]==['under_25','25_and_over']

@pytest.mark.parametrize('column,value',[('original_target',3),('personal_status','unknown')])
def test_unknown_codes(column,value):
    df=pd.DataFrame({'age':[25],'personal_status':['A91'],'original_target':[1]}); df[column]=value
    with pytest.raises(ValueError): derive(df)

def test_metrics():
    d=group_metrics([1,1,1,0,0],[1,1,0,1,0])
    assert d['selection_rate']==.6; assert d['tpr']==2/3; assert d['fpr']==.5
    assert [d[x] for x in ['tp','tn','fp','fn']]==[2,1,1,1]

def test_undefined():
    assert np.isnan(group_metrics([0],[1])['tpr'])
    assert np.isnan(group_metrics([1],[0])['fpr'])

def test_interval():
    x=np.arange(1000)/1000; d=interval(x)
    assert d['lower']==pytest.approx(np.quantile(x,.025)); assert 0<=d['lower']<=d['upper']<=1
    assert d['valid_replicates']==1000

def test_invalid_interval():
    d=interval([np.nan]*1000); assert np.isnan(d['lower']); assert d['status']!='ok'

def test_reweighting():
    df,_=load_data(); train,test=train_test_split(df,test_size=.3,random_state=42,stratify=df.target)
    w,t,d=weights(train,'intersection')
    assert len(w)==700; assert (w>0).all(); assert w.mean()==pytest.approx(1)
    assert w.sum()==pytest.approx(700); assert np.allclose(t.weighted_total,700/8)
    modified=test.copy(); modified.target=1-modified.target
    assert np.array_equal(w,weights(train,'intersection')[0]); assert set(train.index).isdisjoint(test.index)

def test_missing_cell():
    d=pd.DataFrame({'sex':['women','women','men'],'target':[0,1,1]})
    w,t,_=weights(d,'sex'); assert t.missing.sum()==1; assert np.allclose(t.loc[~t.missing,'weighted_total'],1)

def test_pairing_reproducibility_gaps():
    df,_=load_data(); test=df.iloc[:80]; p=np.arange(80)%2
    args=(test,{'baseline':p,'joint':p},17,config()['fairness'])
    a=audit(*args); b=audit(*args)
    pd.testing.assert_frame_equal(pd.DataFrame(a[0]),pd.DataFrame(b[0]))
    assert all(row['reduction']==0 and row['lower']==0 and row['upper']==0 for row in a[2])
    for row in a[1]:
        attr=row['attribute']; groups=['under_25','25_and_over'] if attr=='age_group' else ['women','men']
        values=[group_metrics(test.target[test[attr]==g],p[(test[attr]==g).to_numpy()])[row['metric']] for g in groups]
        assert row['signed_gap']==pytest.approx(values[0]-values[1]); assert row['absolute_gap']==abs(row['signed_gap'])

def test_config():
    c=config(); assert c['split']['seeds']==list(range(42,62)); assert c['fairness']['bootstrap_resamples']==1000

def test_pipeline():
    d,_=load_data(); train,test=train_test_split(d,test_size=.3,random_state=42,stratify=d.target)
    X=predictors(train); Xt=predictors(test).copy(); assert not set(EXCLUDED)&set(X)
    Xt['checking']='unseen'
    for weighted in [False,True]:
        model=build_pipeline(X,42,config()['model']); kw={'classifier__sample_weight':weights(train,'intersection')[0]} if weighted else {}
        model.fit(X,train.target,**kw); assert len(model.predict(Xt))==300
        assert np.allclose(model.named_steps['preprocess'].named_transformers_['numeric'].mean_,X[['duration','amount','installment','residence','existing_credits','dependents']].mean())

def test_power():
    n=positive_sample_size(); assert isinstance(n,int); assert 290<n<300
    assert positive_sample_size(power=.9)>n; assert positive_sample_size(.7,.75)>n
    assert total_applicants(100,.2,.5)==1000

@pytest.mark.parametrize('p1,p2',[(0,.5),(.5,.5),(.9,1.1)])
def test_invalid_power(p1,p2):
    with pytest.raises(ValueError): positive_sample_size(p1,p2)
