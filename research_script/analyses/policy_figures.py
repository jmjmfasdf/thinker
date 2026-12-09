"""Cohort display decisions for the search-to-policy figures (06)."""
import numpy as np
import pandas as pd

from common.inference import PRIMARY_LAG

TABLE = 'policy_figure_selection'
FIGURE_TABLES = ('policy_revision_run_means', 'participant_policy_revision', 'group_policy_revision',
                 'voc_computation_curves', 'voc_relationship_curves', 'voc_relationship_effects',
                 'stop1_effects', 'stop1_switch_curves', 'stop1_participant_switch_curves',
                 'stop1_participant_event_contrasts')
RELATIONS = [(x, y) for x in ('delta_v', 'abs_delta_v', 'policy_js_step')
             for y in ('next_continue', 'next_voc')] + [('abs_delta_v', 'endpoint_voc_delta')]
EVENT_METRICS = {'B': 'B_post_minus_pre', 'D': 'D_late_minus_early_pre'}


def agreement_table(tables, subjects):
    from analyses.voc_relationships import equal_runs

    records = []
    def record(figure, panel, estimates):
        values = estimates.reindex(subjects)
        finite = np.isfinite(values)
        positive = int((finite & (values > 1e-12)).sum())
        negative = int((finite & (values < -1e-12)).sum())
        row = dict(figure=figure, panel=panel, positive=positive, negative=negative,
                   n_subjects=len(subjects),
                   retained=len(subjects) >= 5 and max(positive, negative) == len(subjects))
        row.update({f'sub{s:03d}': values[s] for s in subjects})
        records.append(row)

    curves = tables.get('voc_relationship_curves', pd.DataFrame())
    for x, y in RELATIONS:
        estimates = {}
        if not curves.empty:
            rows = curves.loc[curves.x_metric.eq(x) & curves.metric.eq(y)]
            for subject, bins in equal_runs(rows, ['bin'], ['x', 'value']).groupby('subject'):
                bins = bins.replace([np.inf, -np.inf], np.nan).dropna(subset=['x', 'value'])
                if len(bins) >= 3 and min(bins.x.nunique(), bins.value.nunique()) > 1:
                    estimates[subject] = bins.x.rank().corr(bins.value.rank())
        record(f'voc_relation_{x}_{y}_observed', y, pd.Series(estimates, dtype=float))

    effects = tables.get('stop1_effects', pd.DataFrame())
    if not effects.empty:
        effects = effects.loc[effects.hac_lag.eq(PRIMARY_LAG) & effects.adjusted &
                              effects.population.eq('additional') & effects.status.eq('ok')]
    for term in ('stop1_voc0', 'stop1_voc1', 'switch'):
        values = (effects.loc[effects.term.eq(term)].set_index('subject')['mean']
                  if not effects.empty else pd.Series(dtype=float))
        record('stop1_adjusted_effects_additional', term, values)

    contrasts = tables.get('stop1_participant_event_contrasts', pd.DataFrame())
    for onset in ('all', 'isolated'):
        for panel, metric in EVENT_METRICS.items():
            values = pd.Series(dtype=float)
            if not contrasts.empty:
                selected = contrasts.loc[contrasts.population.eq('additional') &
                                         contrasts.onset.eq(onset) & contrasts.metric.eq(metric)]
                values = selected.set_index('subject').value
            record('stop1_switch_additional_' + onset, panel, values)
    return pd.DataFrame(records)


def selected_panels(tables, figure):
    selection = tables.get(TABLE)
    if selection is None or selection.empty:
        return set()
    return set(selection.loc[selection.figure.eq(figure) & selection.retained, 'panel'])
