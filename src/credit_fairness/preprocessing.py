from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from .data import NUMERIC

def build_pipeline(X, seed, settings):
    preprocess=ColumnTransformer([('numeric',StandardScaler(),NUMERIC),
       ('categorical',OneHotEncoder(handle_unknown='ignore'),[c for c in X if c not in NUMERIC])])
    return Pipeline([('preprocess',preprocess),('classifier',LogisticRegression(C=settings['C'],max_iter=settings['max_iter'],solver='lbfgs',random_state=seed))])
