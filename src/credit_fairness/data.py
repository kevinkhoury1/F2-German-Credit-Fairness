from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
COLUMNS = 'checking duration history purpose amount savings employment installment personal_status debtors residence property age other_plans housing existing_credits job dependents telephone foreign_worker original_target'.split()
NUMERIC = 'duration amount installment residence existing_credits dependents'.split()
EXCLUDED = ['age', 'personal_status', 'sex', 'age_group', 'intersection', 'original_target', 'target']
GROUPS = {
    'age_group': ['under_25', '25_and_over'],
    'sex': ['women', 'men'],
    'intersection': ['women_under_25', 'women_25_and_over', 'men_under_25', 'men_25_and_over'],
}


def config():
    return yaml.safe_load((ROOT / 'configs/experiment.yaml').read_text(encoding='utf-8'))


def derive(df, threshold=25):
    df = df.copy()
    if not df.original_target.isin([1, 2]).all():
        raise ValueError('Unknown target code')
    mapping = {'A91': 'men', 'A92': 'women', 'A93': 'men', 'A94': 'men', 'A95': 'women'}
    if not df.personal_status.isin(mapping).all():
        raise ValueError('Unknown personal status code')
    df['target'] = (df.original_target == 1).astype(int)
    df['sex'] = df.personal_status.map(mapping)
    df['age_group'] = np.where(df.age < threshold, 'under_25', '25_and_over')
    df['intersection'] = df.sex + '_' + df.age_group
    return df


def load_data(save_processed=False):
    path = ROOT / 'data/raw/german.data'
    raw_bytes = path.read_bytes().replace(b'\r\n', b'\n')
    fingerprint = hashlib.sha256(raw_bytes).hexdigest()
    source_meta = ROOT / 'data/raw/source.json'
    if source_meta.exists():
        expected = json.loads(source_meta.read_text(encoding='utf-8')).get('sha256')
        if expected and fingerprint != expected:
            raise ValueError(f'Dataset SHA-256 mismatch: {fingerprint} != {expected}')
    df = pd.read_csv(path, sep=r'\s+', names=COLUMNS)
    if df.shape != (1000, 21) or df.isna().any().any():
        raise ValueError('Invalid dataset dimensions or missing values')
    if df.original_target.value_counts().to_dict() != {1: 700, 2: 300}:
        raise ValueError('Unexpected original labels')
    allowed = {
        'checking': range(11, 15),
        'history': range(30, 35),
        'purpose': list(range(40, 50)) + [410],
        'savings': range(61, 66),
        'employment': range(71, 76),
        'personal_status': range(91, 96),
        'debtors': range(101, 104),
        'property': range(121, 125),
        'other_plans': range(141, 144),
        'housing': range(151, 154),
        'job': range(171, 175),
        'telephone': range(191, 193),
        'foreign_worker': range(201, 203),
    }
    for col, codes in allowed.items():
        if not df[col].isin(['A' + str(c) for c in codes]).all():
            raise ValueError(f'Unexpected categories in {col}')
    for col in NUMERIC + ['age']:
        if not pd.api.types.is_numeric_dtype(df[col]) or (df[col] <= 0).any():
            raise ValueError(f'Invalid numeric column {col}')
    df = derive(df, config()['fairness']['age_threshold'])
    if save_processed:
        (ROOT / 'data/processed').mkdir(parents=True, exist_ok=True)
        df.to_csv(ROOT / 'data/processed/german_credit.csv', index_label='row_id')
    return df, fingerprint


def predictors(df):
    return df.drop(columns=EXCLUDED)


def counts(df):
    rows = []
    for attr, groups in GROUPS.items():
        for group in groups:
            part = df[df[attr] == group]
            rows.append(
                dict(
                    attribute=attr,
                    group=group,
                    n=len(part),
                    positive=int(part.target.sum()),
                    negative=int((part.target == 0).sum()),
                    positive_prevalence=part.target.mean(),
                )
            )
    return pd.DataFrame(rows)
