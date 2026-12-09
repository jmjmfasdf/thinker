"""Regression tests for the observation units, legal controls and scope of 04."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'research_script'))
from analyses.planning_parameters import cohort_tables, episode_counts, observed_depth_discount, ILLEGAL_CONTROL_LOGIT
from common.result_store import ResultStore


class Episode:
    meta = {'source_first_time': 0.}

    def __init__(self):
        # Actions at .00, .03, .06, .09, .12 and .14. Each SEARCH row is
        # (control, STOP legal, cap reached, cursor depth before computation).
        forced = (0, False, False, 0)
        stop = (2, True, False, 0)
        cap = (0, True, True, 1)
        actions = [[], [forced, stop], [forced, cap], [(0, False, True, 0)],
                   [forced, stop], [forced, stop]]
        rows = [dict(initial_root=True)]
        for time, choices in zip([0., .03, .06, .09, .12, .14], actions):
            for control, free, capped, depth in choices:
                rows.append(dict(control_valid=True, accepted_control=control, phase_pre=0,
                                 actor_control_logits=[0, -1000, -1000 if free else ILLEGAL_CONTROL_LOGIT],
                                 search_computation=control!=2, current_node_depth_pre=depth,
                                 forced_stop=capped))
            rows.append(dict(real_transition=True, decision_time=time, score_mask=time!=.12,
                             search_steps_pre=sum(c[0]!=2 for c in choices)))
        defaults = dict(initial_root=False, real_transition=False, decision_time=0., score_mask=False,
                        search_steps_pre=0, control_valid=False, phase_pre=1, accepted_control=0,
                        actor_control_logits=[0., 0., 0.], search_computation=False,
                        current_node_depth_pre=0, forced_stop=False)
        self.data = {k: np.array([r.get(k, v) for r in rows]) for k, v in defaults.items()}

    def read(self, name, rows=None):
        values = self.data[name]
        return values if rows is None else values[rows]

    def valid(self, name):
        return np.ones(len(self.data[name]), dtype=bool)


def test_first_free_stop_cap_depth_and_causal_sampling():
    trace = Episode()
    budgets, depths, totals = episode_counts(trace, 'all')
    np.testing.assert_array_equal(budgets, [0, 3, 1])
    np.testing.assert_array_equal(depths, [0, 4, 1])
    assert totals == dict(decisions=4, computations=5, first_free=3, first_free_stops=2, cap_decisions=2)
    # The grid selects .00 (initial), .06 (free CONTINUE at cap), .12 (unscored).
    _, _, sampled = episode_counts(trace, '15hz')
    assert sampled == dict(decisions=1, computations=2, first_free=1, first_free_stops=0, cap_decisions=1)
    trace.data['search_steps_pre'][-1] += 1
    with pytest.raises(ValueError, match='REAL budgets'):
        episode_counts(trace, 'all')


def test_discount_change_compares_weighted_means_over_all_visited_depths():
    counts = [(0, 0), (1, 9), (16, 1)]
    rows = [dict(count=count, weight=.95**depth, reference_weight=.99**depth)
            for depth, count in counts]
    result = observed_depth_discount(rows)
    fitted = (9 * .95 + .95**16) / 10
    reference = (9 * .99 + .99**16) / 10
    assert result['mean_fitted_weight'] == pytest.approx(fitted)
    assert result['mean_reference_weight'] == pytest.approx(reference)
    assert result['relative_change_percent'] == pytest.approx(100 * (fitted / reference - 1))
    assert all(np.isnan(value) for value in observed_depth_discount(rows[:1]).values())


def test_balanced_parameter_pairs_and_leave_one_subject_out():
    games = ['enduro','pong','spaceinvaders']
    subjects = [1, 2, 3, 4]
    gamma = np.array([[1, 2, 3], [2, 2, 5], [3, 6, 7], [4, 6, 3]]) * .001 + .98
    cost = np.array([[1, 4, 3], [1, 5, 4], [2, 1, 4], [3, 1, 6]]) * 1e-6 + .0001
    frames = [pd.DataFrame(dict(subject=s, game=games, gamma=x, think_cost=y))
              for s, x, y in zip(subjects, gamma, cost)]
    out = cohort_tables(frames, subjects, games)
    centered = out['associations'].query("adjustment == 'subject_game_centered'")
    for row in centered.itertuples():
        keep = np.array(subjects) != row.omitted_subject
        def residuals(values):
            a = values[keep]
            return (a-a.mean(axis=0)-a.mean(axis=1, keepdims=True)+a.mean()).ravel()
        expected = np.corrcoef(residuals(gamma), residuals(cost))[0,1]
        assert row.n_pairs == 3 * sum(keep)
        assert row.pearson_r == pytest.approx(expected)
    with pytest.raises(ValueError, match='one fitted pair'):
        cohort_tables([*frames, frames[0]], subjects, games)


def test_cross_game_publication_scope(tmp_path):
    for number in ('04', '05', '07'):
        ResultStore(tmp_path/number/'group'/'cross_game', {})
    ResultStore(tmp_path/'04'/'sub001'/'cross_game', {})
    for number, owner in [('05','sub001'), ('07','sub001'), ('06','group')]:
        with pytest.raises(ValueError):
            ResultStore(tmp_path/number/owner/'cross_game', {})


def test_allocation_links_residualize_games_and_recompute_omissions():
    from analyses.planning_links import association_tables
    records = []
    for group, game in enumerate(['pong', 'enduro']):
        for subject in range(1, 6):
            value = subject + group * 10
            records.append(dict(subject=subject, game=game, gamma=value,
                                think_cost=.0001 + subject**2 * 1e-7,
                                mean_depth=subject - group*10, mean_budget=subject,
                                first_free_stop_rate=.5))
    df = pd.DataFrame(records)
    result = association_tables('04', df)
    for omitted in [None, 2]:
        rows = result[result.omitted_subject.isna() if omitted is None else result.omitted_subject.eq(omitted)]
        depth = rows[rows.outcome.eq('mean_depth')].set_index('adjustment')
        source = df if omitted is None else df[df.subject.ne(omitted)]
        assert depth.loc['raw', 'pearson_r'] == pytest.approx(source.gamma.corr(source.mean_depth))
        assert depth.loc['within_game', 'slope'] == pytest.approx(1.)
        assert depth.loc['within_game_other_parameter', 'pearson_r'] == pytest.approx(1.)
        # All remaining gamma variation is explained by additive participant and game effects.
        assert np.isnan(depth.loc['subject_game_centered', 'pearson_r'])
        assert rows[rows.outcome.eq('first_free_stop_rate')].pearson_r.isna().all()
    with pytest.raises(ValueError, match='one fitted pair'):
        association_tables('04', pd.concat([df, df.iloc[:1]]))


def test_planning_behavior_links_weight_runs_and_match_switch_hold(tmp_path):
    from analyses.planning_links import behavior_pair
    path = tmp_path/'tables'
    path.mkdir()
    points = pd.DataFrame(dict(run=['one']*4+['two', 'invalid'], incumbent_action=[0]*5+[-1],
                               human_action=[0, 0, 0, 1, 1, 1], switch=[0, 0, 0, 1, 1, 0],
                               U_V=[1.,1.,1.,3.,10.,100.]))
    points.to_csv(path/'heatmap_points.csv.gz', index=False)
    pd.DataFrame(dict(run=['one','two','two'], target=['switch','switch','exact_action'],
                      reference=['reference']*3, value=[.02,.04,.9])).to_csv(path/'voc_readout_gains.csv.gz', index=False)
    m = behavior_pair(tmp_path)
    assert m['switch_rate'] == pytest.approx((.25+1)/2)
    assert m['switch_U_V'] == 2 and m['n_contrast_runs'] == 1 and m['n_decisions'] == 5
    assert m['switch_gain'] == pytest.approx(.03)
    points.loc[0, 'switch'] = 1
    points.to_csv(path/'heatmap_points.csv.gz', index=False)
    with pytest.raises(ValueError, match='Switch label'):
        behavior_pair(tmp_path)


def test_planning_value_links_use_attempted_edge_depth_and_decision_denominator(tmp_path):
    from analyses.planning_links import evaluation_pair
    path = tmp_path/'tables'
    path.mkdir()
    pd.DataFrame(dict(initial_voc=[-.1,.3],voc_A_V=[2.,4.],voc_U_V=[2.,2.],
                      voc_D_V=[-2.,0.],voc_budget=[1,2])).to_csv(path/'voc_decisions.csv.gz',index=False)
    edges = pd.DataFrame(dict(depth=[0,0,1]))
    edges.to_csv(path/'voc_transitions.csv.gz',index=False)
    m = evaluation_pair(tmp_path)
    assert m['mean_depth'] == pytest.approx(4/3)
    assert m['mean_budget'] == 1.5 and m['U_V'] == 2 and m['A_V'] == 3 and m['D_V'] == -1
    assert m['initial_voc'] == pytest.approx(.1)
    edges.iloc[0:1].to_csv(path/'voc_transitions.csv.gz',index=False)
    with pytest.raises(ValueError,match='support mismatch'):
        evaluation_pair(tmp_path)


def test_revision_figures_require_every_participant_and_separate_raw_from_adjusted():
    from analyses.revision_figures import agreement_table, selected_rows, effect_p_values
    from common.inference import PRIMARY_LAG

    subjects = list(range(1, 6))
    curves, fits = [], []
    for subject in subjects:
        for target in ('delta_v', 'abs_delta_v', 'abs_delta_q'):
            for i in range(4):
                value = -i if target == 'abs_delta_v' and subject == 5 else i
                if target == 'abs_delta_q' and subject == 5:
                    value = 0
                curves.append(dict(subject=subject, run='one', condition='free', x_metric='voc_ema',
                                   metric=target, bin=i, x=i, value=value))
            fits.append(dict(subject=subject, target=target, predictor='voc_ema', hac_lag=PRIMARY_LAG,
                             family='pre_voc_next_revision_free', p=.01, status='ok',
                             mean=-1 if subject == 5 and target == 'delta_v' else 1))
    fits = pd.DataFrame(fits)
    # Losing one fit must not turn 4/4 into a group finding.
    fits.loc[fits.target.eq('abs_delta_q') & fits.subject.eq(5), 'status'] = 'insufficient'
    selection = agreement_table({'voc_relationship_curves':pd.DataFrame(curves),
                                 'voc_relationship_effects':fits}, subjects)
    saved = selected_rows(selection)
    assert set(saved) == {('relation', 'free', 'voc_ema', 'delta_v'),
                          ('effect', 'free', 'voc_ema', 'abs_delta_v')}
    for row in saved.values():
        assert row.p_sign == .0625 and row.p_holm == 1
    assert np.allclose(effect_p_values(fits).p_holm, .03)


@pytest.mark.parametrize(('number','n_panels'), [('05',14), ('07',6)])
def test_planning_panel_permutation_keeps_three_games_together(number, n_panels):
    from itertools import permutations
    from analyses.planning_links import planning_panel_tests
    from analyses.stop1_benefit import holm

    rng = np.random.default_rng(212)
    rows = []
    for s in range(5):
        for g in range(3):
            rows.append(dict(subject=s, game=g, **{k:rng.normal()+4*g for k in
                ('gamma','think_cost','mean_depth','mean_budget','initial_voc','A_V','U_V','D_V','switch_rate','switch_U_V','switch_gain')}))
    pairs = pd.DataFrame(rows)
    tests = planning_panel_tests(number, pairs.sample(frac=1,random_state=1))
    assert len(tests)==n_panels and tests.n_permutations.eq(120).all()
    row = tests.iloc[0]
    x, y = [pairs.pivot(index='subject',columns='game',values=col).to_numpy() for col in
            (row.predictor, row.outcome)]
    x -= x.mean(0)
    y -= y.mean(0)
    r = np.corrcoef(x.ravel(), y.ravel())[0,1]
    permuted = [np.corrcoef(x.ravel(),y[list(order)].ravel())[0,1] for order in permutations(range(5))]
    assert row.pearson_r == pytest.approx(r)
    assert row.p == pytest.approx(np.mean(np.abs(permuted) >= abs(r)-1e-12))
    np.testing.assert_allclose(tests.p_holm, holm(tests.p))
