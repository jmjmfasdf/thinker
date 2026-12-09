"""Participant agreement used to select the 05 relation and adjusted-effect figures."""
import hashlib
from io import BytesIO
import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from analyses.stop1_benefit import holm
from common.inference import PRIMARY_LAG

CONDITIONS = ('forced_minimum', 'free')
PREDICTORS = ('voc_ema', 'voc_online')
TARGETS = ('delta_v', 'abs_delta_v', 'abs_delta_q', 'policy_js_step')
TABLE = 'voc_figure_selection'
KEY = ['kind', 'condition', 'predictor', 'target']
FIGURE_TABLES = ('update_distributions', 'update_by_budget', 'voc_computation_curves',
                 'voc_relationship_curves', 'voc_relationship_effects')


def agreement_table(tables, subjects):
    from analyses.voc_relationships import equal_runs

    curves = tables['voc_relationship_curves']
    effects = tables['voc_relationship_effects']
    raw, adjusted = {}, {}
    if len(curves):
        bins = equal_runs(curves, ['condition', 'x_metric', 'metric', 'bin'], ['x', 'value'])
        for keys, rows in bins.groupby(['condition', 'x_metric', 'metric', 'subject']):
            rows = rows.replace([np.inf, -np.inf], np.nan).dropna(subset=['x', 'value'])
            if len(rows) >= 3 and rows.x.nunique() > 1 and rows.value.nunique() > 1:
                raw[keys] = rows.x.rank().corr(rows.value.rank())
    if len(effects):
        primary = effects.loc[effects.hac_lag.eq(PRIMARY_LAG) & effects.status.eq('ok')]
        for row in primary.itertuples():
            key = (row.family.removeprefix('pre_voc_next_revision_'), row.predictor, row.target, row.subject)
            if key in adjusted:
                raise ValueError('Duplicate participant fit in 05 figure selection')
            adjusted[key] = row.mean
    records = []
    for kind, values in [('relation', raw), ('effect', adjusted)]:
        for condition in CONDITIONS:
            for predictor in PREDICTORS:
                for target in TARGETS:
                    estimates = np.array([values.get((condition, predictor, target, s), np.nan) for s in subjects])
                    positive = int((np.isfinite(estimates) & (estimates > 1e-12)).sum())
                    negative = int((np.isfinite(estimates) & (estimates < -1e-12)).sum())
                    n = positive + negative
                    records.append(dict(kind=kind, condition=condition, predictor=predictor, target=target,
                        n_subjects=len(subjects), positive=positive, negative=negative,
                        retained=len(subjects)>=5 and max(positive, negative)==len(subjects),
                        p_sign=binomtest(positive, n).pvalue if n else np.nan))
    result = pd.DataFrame(records)
    result['p_holm'] = result.groupby('kind').p_sign.transform(lambda p: holm(p.fillna(1.)))
    return result


def published_selection(base, identity, analyze_signature, table=TABLE, members_only=False):
    """Use only a verified group display selection for this game and sampling mode."""
    root = base/'group'/identity['game']
    manifest = root/'logs/run.json'
    if not manifest.exists():
        return pd.DataFrame(), None
    saved = json.loads(manifest.read_text())
    scope = saved['identity']
    rel = f'tables/{table}.csv.gz'
    digest = saved['stages'].get('render', {}).get('artifacts', {}).get(rel)
    if not digest or any(scope[k] != identity[k] for k in ('theme', 'game', 'sample_mode')):
        return pd.DataFrame(), None
    member = scope['sources'].get(str(identity['subject']))
    if members_only and not member:
        return pd.DataFrame(), None
    if member and (member['identity'] != identity or member['analyze'] != analyze_signature):
        return pd.DataFrame(), None
    data = (root/rel).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'Changed group figure selection: {root/rel}')
    return pd.read_csv(BytesIO(data), compression='gzip'), digest


def selected_rows(selection):
    if selection.empty:
        return {}
    return {tuple(getattr(row, k) for k in KEY): row
            for row in selection.loc[selection.retained].itertuples()}


def effect_p_values(frame):
    """Adjust within participant over all 16 candidate fits before display selection."""
    primary = frame.loc[frame.hac_lag.eq(PRIMARY_LAG)].copy()
    primary['p_holm'] = primary.groupby('subject').p.transform(lambda p: holm(p.fillna(1.)))
    return primary.loc[primary.status.eq('ok')]


def stars(p):
    if not np.isfinite(p):
        return 'NA'
    return '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else 'ns'
