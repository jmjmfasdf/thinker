"""STOP input semantics, cap handling, raw switch timing and group units."""
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.special import softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'research_script'))
from analyses import stop1_benefit as benefit


def head():
    rng = np.random.default_rng(7)
    h = SimpleNamespace(nact=3, learned_start=7, gru_slice=slice(7, 9), width=15)
    h.phase = rng.normal(size=(3, 15))
    h.state = {name+'.fc.0.weight':np.zeros((2, 4)) for name in ('h_encoder', 'x_encoder_pre', 'real_state_encoder')}
    h.state.update({'policy.weight':rng.normal(size=(3, 15)), 'policy.bias':rng.normal(size=3)})
    h.cfg = dict(dynamic_search=True, see_tree_rep=True, see_h=True, see_x=True, see_real_state=True,
        h_rnn=False, x_rnn=False, real_state_rnn=False, sep_actor_critic=False, last_layer_n=0,
        actor_ordinal=False, min_search_steps=1, max_search_steps=30, reset_mode=0)
    h.linear = lambda z,name:z@h.state[name+'.weight'].T+h.state[name+'.bias']
    h.common = lambda z,p,target:z-h.phase[p]+h.phase[target]
    return h


def test_stop_keeps_consumed_gru_and_accepted_primary_but_resets_direct_inputs():
    h = head(); benefit.validate_head(h)
    root = np.arange(15.)[None, :]+h.phase[0]
    current = np.arange(15., 30.)[None, :]+h.phase[0]
    for reset in (False, True):
        got = benefit.stop_features(h, current, root, [reset])[0]-h.phase[1]
        np.testing.assert_allclose(got[:3], np.arange(15., 18.))
        np.testing.assert_allclose(got[3:7], 0.)
        np.testing.assert_allclose(got[7:9], [22., 23.])
        np.testing.assert_allclose(got[9:], np.arange(9., 15.) if reset else np.arange(24., 30.))


@pytest.mark.parametrize('key,value', [('last_layer_n', 1), ('h_rnn', True), ('max_search_steps', 1), ('min_search_steps', 0)])
def test_reject_unsupported_actor(key, value):
    h = head(); h.cfg[key] = value
    with pytest.raises(ValueError): benefit.validate_head(h)


def test_native_stop_audit_handles_k1_reset_and_adaptive_cap(monkeypatch):
    from common import native_replay
    monkeypatch.setattr(native_replay, 'verify_chunks', lambda *a:None)
    h = head(); z = np.random.default_rng(9).normal(size=(12, 15))+h.phase[0]
    h.cfg['max_search_steps'] = 3
    # Construct post-STOP observations independently, from actor input blocks.
    for root, source, real, reset in [(1, 2, 3, False), (4, 6, 7, True)]:
        raw = z[source]-h.phase[0]
        raw[3:7] = 0
        if reset: raw[9:] = (z[root]-h.phase[0])[9:]
        z[real] = raw+h.phase[1]
    z[11] += h.phase[1]-h.phase[0]  # cap consumes final token without explicit STOP
    control = np.zeros(12, int); control[[2, 6]] = 2; control[5] = 1
    forced = np.zeros(12, bool); forced[10] = True
    phase = np.zeros(12, int); phase[[3, 7, 11]] = 1
    steps = np.zeros(12, int); steps[[2, 5, 9]] = 1
    arrays = dict(accepted_control=control, forced_stop=forced,
        actor_action_probability=softmax(h.linear(z, 'policy'), axis=1), voc_ema_q=np.ones((12, 2)))
    t = SimpleNamespace(scalar=lambda key:arrays[key], read=lambda key,rows:arrays[key][rows], valid=lambda key:np.ones(12, bool))
    d = pd.DataFrame(dict(decision=[2, 3, 4], budget=[1, 2, 3], human_action=[0, 1, 2]), index=[10, 20, 30])
    edges = [(2, 0, 3, np.array([1]), []), (3, 3, 7, np.array([4, 5]), []), (4, 7, 11, np.array([8, 9, 10]), [])]
    qa = benefit.attach_episode(d, d.copy(), t, h, dict(phase_pre=phase, search_steps_pre=steps), edges, z, dict(enumerate(range(12))))
    assert qa['stop1_caps'] == 1 and qa['stop1_native_stops'] == 2 and qa['stop1_terminal_resets'] == 1
    assert qa['stop1_policy_error'] < 1e-12 and d.loc[10, 'stop1_B'] == 0
    assert d.loc[30, 'stop1_termination'] == 'cap'
    arrays['actor_action_probability'][7, 0] += .01
    with pytest.raises(ValueError, match='REAL policy'):
        benefit.attach_episode(d, d.copy(), t, h, dict(phase_pre=phase, search_steps_pre=steps), edges, z, dict(enumerate(range(12))))


def test_windows_are_half_open_and_missing_extra_computation_stays_nan():
    times = np.array([0., .25, .5, .75, 1.])
    mean, n = benefit.window_means(times, times, [.5], [-.5, 0, .5])
    np.testing.assert_allclose(mean[0, :, 0], [.125, .625])
    assert n.tolist() == [[2, 2]]
    mean, n = benefit.window_means(times, times, [.5], [-.5, 0, .5], [1, 0, 0, 0, 1])
    assert np.isnan(mean[0, 1, 0]) and n[0, 1] == 0


@pytest.mark.parametrize('stride', [1, 2])
def test_switch_label_jump_is_distinct_from_fixed_action_direction(tmp_path, stride):
    from common.native_replay import sha
    times = np.arange(41)/20
    actions = np.r_[np.zeros(20, int), np.ones(21, int)]
    path = tmp_path/'raw.npz'; np.savez(path, time=times, action=actions)
    frames = np.arange(2, 40, stride)
    gain = np.tile([-.2, .3], (len(frames), 1))
    d = pd.DataFrame(dict(subject=1, game='pong', run='r', episode='e', session=1,
        source_frame=frames, time=times[frames], human_action=actions[frames],
        switch=(actions[frames] != actions[frames-1]).astype(int), budget=2,
        stop1_B=gain[np.arange(len(frames)), actions[frames]], stop1_gain_0=gain[:, 0], stop1_gain_1=gain[:, 1]))
    meta = {'episodes':[{'metadata':dict(episode_id='e', source_path=str(path), source_sha256=sha(path),
        source_first_frame=0, source_logical_observation_count=41)}]}
    out, curves, contrasts, coverage = benefit.switch_windows(d, meta)
    assert coverage.raw_switches.iloc[0] == 1
    assert (out.stop1_prior_log_age >= 0).all()
    np.testing.assert_allclose(curves.loc[curves.metric.eq('D'), 'value'], .5)
    np.testing.assert_allclose(contrasts.loc[contrasts.metric.eq('B_post_minus_pre'), 'value'], .5)
    np.testing.assert_allclose(contrasts.loc[contrasts.metric.eq('D_late_minus_early_pre'), 'value'], 0, atol=1e-12)


def test_group_uses_equal_runs_not_events_and_exact_subject_sign_flip():
    d = pd.DataFrame(dict(subject=[1, 1, 1, 2], run=['r1', 'r1', 'r2', 'r1'], metric='B',
                          value=[0., 2., 10., 4.], n_events=[1, 3, 1, 1000]))
    p = benefit.participant_means(d, ['metric'])
    np.testing.assert_allclose(p.value, [5.75, 4.])
    result = benefit.group_test(np.ones(6))
    assert result['n_subjects'] == 6 and result['p'] == 2/64
    np.testing.assert_allclose(benefit.holm([.01, .04, np.nan]), [.02, .04, np.nan])
    missing = benefit.group_test([])
    assert missing['n_subjects'] == 0 and np.isnan(missing['mean']) and np.isnan(missing['p'])


def test_policy_figure_selection_counts_people_and_uses_the_plotted_contrast():
    from analyses.policy_figures import TABLE, agreement_table, selected_panels
    from common.inference import PRIMARY_LAG

    subjects = [1, 2, 3, 4, 5]
    curves, fits, contrasts = [], [], []
    for subject in subjects:
        for i in range(4):
            for metric in ('next_continue', 'next_voc'):
                value = 0 if metric == 'next_voc' and subject == 5 else -i
                curves.append(dict(subject=subject, run='r', x_metric='policy_js_step',
                                   metric=metric, bin=i, x=i, value=value))
        for population in ('all', 'additional'):
            fits.append(dict(subject=subject, term='switch', population=population, adjusted=True,
                             hac_lag=PRIMARY_LAG, status='ok', mean=-1 if population=='all' else 1))
        for onset in ('all', 'isolated'):
            for metric in ('B_post_minus_pre', 'D_late_minus_early_pre'):
                if subject == 5 and metric == 'B_post_minus_pre':
                    continue
                value = 1 if onset == 'all' and subject == 5 else -1
                contrasts.append(dict(subject=subject, population='additional', onset=onset,
                                      metric=metric, value=value))
    tables = dict(voc_relationship_curves=pd.DataFrame(curves), stop1_effects=pd.DataFrame(fits),
                  stop1_participant_event_contrasts=pd.DataFrame(contrasts))
    selection = agreement_table(tables, subjects)
    kept = selection.loc[selection.retained]
    assert len(selection) == 14
    assert set(zip(kept.figure, kept.panel)) == {
        ('voc_relation_policy_js_step_next_continue_observed', 'next_continue'),
        ('stop1_adjusted_effects_additional', 'switch'),
        ('stop1_switch_additional_isolated', 'D')}
    assert kept.loc[kept.panel.eq('switch'), 'positive'].item() == 5
    assert selected_panels({TABLE: selection}, 'stop1_switch_additional_isolated') == {'D'}
    assert not agreement_table(tables, subjects[:4]).retained.any()
    assert not selected_panels({}, 'stop1_adjusted_effects_additional')
