"""Local forced-STOP@1 behavioral log-score benefit, supplementary theme 06.

History and the first sampled computation are shared with the recorded adaptive
trajectory. This is not an always-one-computation replay, reward utility, or an
estimate of the unobserved benefit of continuing on native K=1 decisions.
"""
from pathlib import Path
import itertools

import numpy as np
import pandas as pd
from scipy.special import log_softmax, softmax
from scipy import stats

from common.inference import fit_pooled, PRIMARY_LAG

VERSION = 'local-stop1-benefit-v1'
VOCS = ('stop1_voc0', 'stop1_voc1')
CONTROLS = ['visual_change', 'prior_reward', 'stop1_initial_entropy',
            'stop1_initial_margin', 'stop1_prior_log_age', 'root_value', 'carry']


def validate_head(head):
    c = head.cfg
    required = dict(dynamic_search=True, see_tree_rep=True, see_h=True, see_x=True,
                    see_real_state=True, h_rnn=False, x_rnn=False, real_state_rnn=False,
                    sep_actor_critic=False, last_layer_n=0, actor_ordinal=False,
                    min_search_steps=1, reset_mode=0)
    for key, expected in required.items():
        if c.get(key) != expected:
            raise ValueError('Unsupported STOP@1 reconstruction: '+key)
    if c['max_search_steps'] == 1:
        raise ValueError('STOP@1 requires a free choice after the first computation')
    tail = sum(head.state[name+'.fc.0.weight'].shape[0]
               for name in ('h_encoder', 'x_encoder_pre', 'real_state_encoder'))
    if head.width != head.gru_slice.stop + tail:
        raise ValueError('Unexpected actor feature concatenation layout')


def stop_features(head, search, root, reset):
    """STOP consumes no GRU token, zeroes control/reward, and changes phase.

    reset_mode=0 exposes a child token before moving the cursor to root. On the
    following STOP the nonrecurrent h/x encodings therefore come from root;
    the already consumed child token remains in the GRU. Real image is fixed.
    """
    z = np.asarray(search, float) - head.phase[0]
    root = np.asarray(root, float) - head.phase[0]
    z[:, head.nact:head.learned_start] = 0.
    reset = np.asarray(reset, bool)
    z[reset, head.gru_slice.stop:] = root[reset, head.gru_slice.stop:]
    return z + head.phase[1]


def attach_episode(d, part, trace, head, flags, edges, z, position):
    """Reuse 06's authenticated endpoint features; audit every native STOP."""
    from common.native_replay import verify_chunks
    validate_head(head)
    extra = ['accepted_control', 'forced_stop', 'voc_ema_q']
    verify_chunks(trace, extra)
    control = trace.scalar('accepted_control')
    forced = trace.scalar('forced_stop').astype(bool)
    idx = np.array([j for j, *_ in edges], int)
    # The original DataFrame index, rather than decision IDs, owns assignment.
    index = part.reset_index().set_index('decision').loc[idx, 'index'].to_numpy(int)
    first = np.array([int(c[0])+1 for _, _, _, c, _ in edges])
    roots = np.array([l+1 for _, l, _, _, _ in edges])
    real = np.array([r for _, _, r, _, _ in edges])
    last = np.array([int(c[-1]) for _, _, _, c, _ in edges])
    budgets = np.array([len(c) for _, _, _, c, _ in edges])
    if np.any(budgets < 1) or not np.all(flags['phase_pre'][first] == 0):
        raise ValueError('First-computation SEARCH endpoint is unavailable')
    if not np.all(flags['search_steps_pre'][first] == 1):
        raise ValueError('STOP@1 endpoint is not computation 1')
    if not np.isin(control[np.r_[first-1, last]], [0, 1]).all():
        raise ValueError('Invalid recorded computation control')
    if not np.all(flags['phase_pre'][real] == 1):
        raise ValueError('Actual policy must be evaluated in REAL phase')
    if not np.array_equal(budgets, d.loc[index, 'budget'].to_numpy(int)):
        raise ValueError('STOP@1 native budget mismatch')
    features = lambda events: z[[position[int(e)] for e in events]]
    root_z, real_z = features(roots), features(real)
    first_reset = control[first-1] == 1
    virtual = stop_features(head, features(first), root_z, first_reset)
    actual_logits = head.linear(real_z, 'policy')
    actual = log_softmax(actual_logits, axis=1)
    early = log_softmax(head.linear(virtual, 'policy'), axis=1)
    saved = trace.read('actor_action_probability', real)
    if not trace.valid('actor_action_probability')[real].all():
        raise ValueError('Missing actual REAL probabilities')
    actual_error = float(np.max(np.abs(np.exp(actual)-saved)))
    if actual_error > 2e-5:
        raise ValueError('Actual REAL policy cannot be reconstructed')
    native_stop = ~forced[last]
    if np.any(budgets[~native_stop] != head.cfg['max_search_steps']):
        raise ValueError('Forced termination differs from the configured safety cap')
    if np.any(control[real[native_stop]-1] != 2):
        raise ValueError('Expected explicit native STOP before REAL policy')
    feature_error = policy_error = 0.
    terminal_reset = control[last] == 1
    if native_stop.any():
        stop = stop_features(head, features(real[native_stop]-1), root_z[native_stop],
                             terminal_reset[native_stop])
        feature_error = float(np.max(abs(stop-real_z[native_stop])))
        policy_error = float(np.max(abs(softmax(head.linear(stop, 'policy'), axis=1)-saved[native_stop])))
        if feature_error > 2e-5 or policy_error > 2e-5:
            raise ValueError('STOP transformation failed on native STOPs')
    gain = actual-early
    k1 = budgets == 1
    k1_error = float(np.max(abs(gain[k1]))) if k1.any() else 0.
    if k1_error > 2e-5:
        raise ValueError('Native K=1 must have zero local truncation benefit')
    # Remove only floating-point reconstruction noise after the identity audit.
    gain[k1] = 0.
    qrows = np.r_[roots, first]
    if not trace.valid('voc_ema_q')[qrows].all():
        raise ValueError('Missing pre-choice EMA Q')
    q = trace.read('voc_ema_q', qrows).astype(float)
    voc = q[:, 0]-q[:, 1]
    initial = softmax(head.linear(head.common(root_z, np.zeros(len(roots), int), target=1), 'policy'), axis=1)
    order = np.sort(initial, axis=1)
    human = d.loc[index, 'human_action'].to_numpy(int)
    d.loc[index, 'stop1_B'] = gain[np.arange(len(index)), human]
    d.loc[index, 'stop1_logp_adaptive'] = actual[np.arange(len(index)), human]
    d.loc[index, 'stop1_logp_forced'] = early[np.arange(len(index)), human]
    d.loc[index, 'stop1_voc0'] = voc[:len(index)]
    d.loc[index, 'stop1_voc1'] = voc[len(index):]
    d.loc[index, 'stop1_initial_entropy'] = -(initial*np.log(initial.clip(1e-300))).sum(1)
    d.loc[index, 'stop1_initial_margin'] = order[:, -1]-order[:, -2]
    d.loc[index, 'stop1_termination'] = np.where(native_stop, 'voluntary_stop', 'cap')
    for a in range(head.nact):
        d.loc[index, f'stop1_gain_{a}'] = gain[:, a]
    return dict(stop1_decisions=len(index), stop1_native_stops=int(native_stop.sum()),
        stop1_caps=int((~native_stop).sum()), stop1_k1=int(k1.sum()),
        stop1_first_resets=int(first_reset.sum()), stop1_terminal_resets=int(terminal_reset[native_stop].sum()),
        stop1_feature_error=feature_error, stop1_policy_error=policy_error,
        stop1_actual_policy_error=actual_error, stop1_k1_logp_error=k1_error)


def window_means(times, values, centers, boundaries, mask=None):
    """Native samples in half-open time bins; no interpolation or future fill."""
    times, values = np.asarray(times), np.asarray(values, float)
    if values.ndim == 1: values = values[:, None]
    if np.any(np.diff(times) <= 0): raise ValueError('Nonmonotonic episode time')
    weight = np.ones(len(times)) if mask is None else np.asarray(mask, float)
    prefix = np.vstack([np.zeros(values.shape[1]), np.cumsum(values*weight[:, None], axis=0)])
    counts = np.r_[0., np.cumsum(weight)]
    # A 1e-16 addition error must not move a sample to the other side of zero
    # or create empty bins on an exact decimal clock. Precision is one ps.
    bounds = np.searchsorted(np.round(times, 12),
        np.round(np.asarray(centers)[:, None]+np.asarray(boundaries), 12), side='left')
    n = np.diff(counts[bounds], axis=1)
    sums = np.diff(prefix[bounds], axis=1)
    return np.divide(sums, n[..., None], out=np.full_like(sums, np.nan), where=n[..., None] > 0), n


def switch_windows(d, metadata, window=.5):
    """Raw switch anchors also in 15-Hz mode; complete windows stay in episode."""
    from common.native_replay import sha
    if window <= 0: raise ValueError('Switch window must be positive')
    d = d.copy(); curves = []; events = []; coverage = []
    episodes = {ep['metadata']['episode_id']:ep['metadata'] for ep in metadata['episodes']}
    gains = sorted((c for c in d if c.startswith('stop1_gain_')), key=lambda c:int(c.rsplit('_', 1)[1]))
    boundaries = np.linspace(-window, window, 11)
    for episode, part in d.groupby('episode', sort=False):
        ep = episodes[episode]; path = Path(ep['source_path'])
        if sha(path) != ep['source_sha256']: raise ValueError('Changed raw behavioral source')
        with np.load(path, allow_pickle=False) as raw:
            times = raw['time'].reshape(-1).astype(float)
            action = raw['action'].argmax(1) if raw['action'].ndim == 2 else raw['action'].reshape(-1)
        start = int(ep['source_first_frame']); end = start+int(ep['source_logical_observation_count'])
        switches = np.flatnonzero(action[start+1:end] != action[start:end-1])+start+1
        frames = part.source_frame.to_numpy(int); selected_times = times[frames]
        if not np.array_equal(action[frames], part.human_action.to_numpy(int)):
            raise ValueError('Human label alignment failed')
        native_switch = action[frames] != action[frames-1]
        if not np.array_equal(native_switch, part.switch.to_numpy(bool)):
            raise ValueError('Switch definition differs from raw adjacent actions')
        # Current action is excluded from this pre-action bout-age control.
        previous = np.searchsorted(switches, frames-1, side='right')-1
        bout_start = np.where(previous >= 0, switches[np.maximum(previous, 0)], start) if len(switches) else np.full(len(frames), start)
        d.loc[part.index, 'stop1_prior_log_age'] = np.log1p(selected_times-times[bout_start])
        d.loc[part.index, 'time'] = selected_times
        anchors = times[switches]
        full = (anchors-window >= selected_times[0]) & (anchors+window <= selected_times[-1])
        isolated = (np.r_[np.inf, np.diff(anchors)] > window) & (np.r_[np.diff(anchors), np.inf] > window)
        coverage.append(dict(episode=episode, raw_switches=len(switches), complete_windows=int(full.sum()),
                             isolated_windows=int((full & isolated).sum())))
        switches, anchors, isolated = switches[full], anchors[full], isolated[full]
        if not len(anchors): continue
        old, new = action[switches-1].astype(int), action[switches].astype(int)
        values = part[['stop1_B', *gains]].to_numpy(float)
        base = dict(run=part.run.iloc[0], episode=episode, session=int(part.session.iloc[0]))
        for population, mask in [('all', np.ones(len(part), bool)), ('additional', part.budget.to_numpy() > 1)]:
            binned, counts = window_means(selected_times, values, anchors, boundaries, mask)
            ai = np.arange(len(anchors))[:, None]; bi = np.arange(10)[None, :]
            new_gain = binned[ai, bi, new[:, None]+1]; old_gain = binned[ai, bi, old[:, None]+1]
            measures = dict(B=binned[:, :, 0], D=new_gain-old_gain, new_gain=new_gain, old_gain=old_gain)
            halves, _ = window_means(selected_times, values, anchors, [-window, -window/2, 0, window/2, window], mask)
            # Whole half-window means are computed directly, not by averaging unequal bins.
            halves2, _ = window_means(selected_times, values, anchors, [-window, 0, window], mask)
            ii = np.arange(len(anchors)); early = halves[ii, 0, new+1]-halves[ii, 0, old+1]
            late = halves[ii, 1, new+1]-halves[ii, 1, old+1]
            delta_b = halves2[:, 1, 0]-halves2[:, 0, 0]
            for onset, take in [('all', np.ones(len(anchors), bool)), ('isolated', isolated)]:
                for metric, matrix in measures.items():
                    for bin_id, lag in enumerate((boundaries[:-1]+boundaries[1:])/2):
                        valid = take & np.isfinite(matrix[:, bin_id])
                        curves.append(dict(**base, population=population, onset=onset, metric=metric, bin=bin_id,
                            lag=float(lag), value=float(matrix[valid, bin_id].mean()) if valid.any() else np.nan,
                            n_events=int(valid.sum()), n_samples=int(counts[valid, bin_id].sum())))
                for metric, value in [('B_post_minus_pre', delta_b), ('D_late_minus_early_pre', late-early)]:
                    valid = take & np.isfinite(value)
                    events.append(dict(**base, population=population, onset=onset, metric=metric,
                        value=float(value[valid].mean()) if valid.any() else np.nan, n_events=int(valid.sum())))
    return d, pd.DataFrame(curves), pd.DataFrame(events), pd.DataFrame(coverage)


def holm(values):
    p = np.asarray(values, float); out = np.full(len(p), np.nan)
    good = np.flatnonzero(np.isfinite(p)); order = good[np.argsort(p[good])]
    out[order] = np.minimum(1., np.maximum.accumulate(p[order]*np.arange(len(order), 0, -1)))
    return out


def analyze(d, metadata, args):
    d, curves, events, coverage = switch_windows(d, metadata, args.window)
    effects = []; bins = []; summaries = []
    for population, selected in [('all', d), ('additional', d.loc[d.budget > 1])]:
        if selected.empty: continue
        for predictor in VOCS:
            for adjusted in (False, True):
                rows = fit_pooled(selected, 'stop1_B', [predictor], CONTROLS if adjusted else [], False)
                effects.extend(dict(r, family='voc_benefit', population=population, adjusted=adjusted) for r in rows)
            # Quantile boundaries are within participant and population, never split ties.
            q = pd.qcut(selected[predictor], 10, labels=False, duplicates='drop')
            z = selected.assign(voc_bin=q)
            for (run, bin_id), part in z.dropna(subset=['voc_bin']).groupby(['run', 'voc_bin']):
                bins.append(dict(run=run, population=population, predictor=predictor, bin=int(bin_id),
                    voc=float(part[predictor].mean()), value=float(part.stop1_B.mean()), n=len(part)))
        rows = fit_pooled(selected, 'stop1_B', ['switch'], CONTROLS, False)
        effects.extend(dict(r, family='switch_benefit', population=population, adjusted=True) for r in rows)
        for run, part in selected.groupby('run'):
            for condition, p in [('all', part), ('stay', part.loc[part.switch == 0]), ('switch', part.loc[part.switch == 1])]:
                if len(p): summaries.append(dict(run=run, population=population, condition=condition,
                    value=float(p.stop1_B.mean()), positive_fraction=float(p.stop1_B.gt(0).mean()), n=len(p)))
    effects = pd.DataFrame(effects)
    primary = effects.hac_lag.eq(PRIMARY_LAG) & effects.adjusted
    effects['p_holm_primary'] = np.nan
    effects.loc[primary, 'p_holm_primary'] = holm(effects.loc[primary, 'p'])
    columns = ['subject', 'game', 'run', 'episode', 'session', 'decision', 'source_frame', 'time',
               'human_action', 'incumbent_action', 'switch', 'budget', *CONTROLS]
    columns = list(dict.fromkeys([*columns, *[c for c in d if c.startswith('stop1_')]]))
    tables = dict(stop1_decisions=d[columns], stop1_effects=effects, stop1_voc_bins=pd.DataFrame(bins),
                  stop1_run_summary=pd.DataFrame(summaries), stop1_switch_curves=curves,
                  stop1_event_contrasts=events, stop1_switch_coverage=coverage)
    qa = dict(version=VERSION, decisions=len(d), k1=int(d.budget.eq(1).sum()),
        estimand='Local STOP after first recorded computation; adaptive history and first computation held fixed',
        selection='All decisions and observed K>1 separately; missing CONTINUE outcomes at K=1 are not estimated',
        outcome='Human action log-score gain in nats, not reward utility',
        inference='Session fixed effects; standardized OLS; episode-separated HAC 64/128/256; primary128; Holm across six adjusted primary tests per subject/game',
        switch_windows='Original action switches; half-open native-time bins; complete within-episode windows; all and isolated onsets; no interpolation',
        window_seconds=args.window, direction='Future old/new labels define retrospective event outcomes only; not prospective predictors',
        training_scope='Captured network trained on these human sessions; this is not held-out generalization',
        fits=effects.status.value_counts().to_dict())
    return tables, qa


def participant_means(frame, keys):
    # Equal source runs within participant; episodes first combined by event support.
    frame = frame.dropna(subset=['value']).copy()
    if frame.empty: return pd.DataFrame(columns=['subject', *keys, 'value'])
    if 'n_events' in frame:
        frame['weighted'] = frame.value*frame.n_events
        run = frame.groupby(['subject', 'run', *keys], dropna=False)[['weighted', 'n_events']].sum().reset_index()
        run['value'] = run.weighted/run.n_events
    else:
        run = frame.groupby(['subject', 'run', *keys], dropna=False).value.mean().reset_index()
    return run.groupby(['subject', *keys], dropna=False).value.mean().reset_index()


def group_tables(tables):
    """Only saved per-run/participant estimates; no pooled frame inference."""
    for name, keys in [('voc_bins', ['population', 'predictor', 'bin']),
                       ('switch_curves', ['population', 'onset', 'metric', 'bin', 'lag']),
                       ('event_contrasts', ['population', 'onset', 'metric']),
                       ('run_summary', ['population', 'condition'])]:
        source = tables.get('stop1_'+name, pd.DataFrame())
        if len(source): tables['stop1_participant_'+name] = participant_means(source, keys)
    tests = []
    effects = tables.get('stop1_effects', pd.DataFrame())
    if len(effects):
        effects = effects.loc[effects.hac_lag.eq(PRIMARY_LAG) & effects.adjusted & effects.status.eq('ok')]
        for population in ('all', 'additional'):
            for term in (*VOCS, 'switch'):
                part = effects.loc[effects.population.eq(population) & effects.term.eq(term)]
                if part.subject.duplicated().any(): raise ValueError('Duplicate subject effect')
                tests.append(dict(family='switch_benefit' if term == 'switch' else 'voc_benefit',
                    population=population, metric=term, onset='all', **group_test(part['mean'].to_numpy())))
    event = tables.get('stop1_participant_event_contrasts', pd.DataFrame())
    if len(event):
        for population, onset, metric in itertools.product(('all', 'additional'), ('all', 'isolated'),
                ('B_post_minus_pre', 'D_late_minus_early_pre')):
            part = event.loc[event.population.eq(population) & event.onset.eq(onset) & event.metric.eq(metric)]
            tests.append(dict(family='event_contrast', population=population, metric=metric, onset=onset,
                              **group_test(part.value.to_numpy())))
    tests = pd.DataFrame(tests)
    if len(tests): tests['p_holm'] = holm(tests.p)
    tables['stop1_group_tests'] = tests


def group_test(values):
    values = np.asarray(values, float); values = values[np.isfinite(values)]
    n = len(values); mean = float(values.mean()) if n else np.nan
    se = float(stats.sem(values)) if n > 1 else np.nan
    width = float(stats.t.ppf(.975, n-1)*se) if n > 1 else np.nan
    if n > 1:
        signs = np.array(list(itertools.product((-1., 1.), repeat=n)))
        p = float(np.mean(abs(signs@values/n) >= abs(mean)-1e-14))
    else: p = np.nan
    return dict(mean=mean, ci_low=mean-width, ci_high=mean+width, p=p, n_subjects=n,
                status='ok' if n > 1 else 'insufficient_subjects',
                inference='Equal subjects; t interval; exact two-sided subject sign flip')


def render(root, tables):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from common.figure_style import paper_style
    folder = Path(root)/'figures'; folder.mkdir(parents=True, exist_ok=True); made = []
    def save(fig, name):
        fig.tight_layout()
        for ext in ('png', 'pdf'):
            path = folder/(name+'.'+ext); fig.savefig(path); made.append(str(path))
        plt.close(fig)
    def lines(ax, frame, x):
        if frame.empty:
            ax.text(.5, .5, 'Insufficient event support', ha='center', va='center', transform=ax.transAxes)
            return
        for subject, part in frame.groupby('subject'):
            part = part.sort_values(x)
            ax.plot(part[x], part.value, 'o-', alpha=.7, label=f'S{int(subject):02d}')
        if frame.subject.nunique() > 1:
            mean = frame.groupby(x).value.mean()
            ax.plot(mean.index, mean.values, 'k-', linewidth=3, label='Mean')
        ax.axhline(0, color='gray', linewidth=1)
    from analyses.policy_figures import selected_panels

    with paper_style():
        effects = tables.get('stop1_effects', pd.DataFrame())
        name = 'stop1_adjusted_effects_additional'
        keep = selected_panels(tables, name)
        terms = [(term, label) for term, label in zip((*VOCS, 'switch'),
                 ('Pre-computation VoC', 'VoC after computation 1', 'Human switch'))
                 if term in keep]
        if terms and not effects.empty:
            effects = effects.loc[effects.hac_lag.eq(PRIMARY_LAG) & effects.adjusted &
                                  effects.status.eq('ok') & effects.population.eq('additional')]
            fig, axes = plt.subplots(1, len(terms), figsize=(8*len(terms), 6), squeeze=False)
            for ax, (term, label) in zip(axes.flat, terms):
                part = effects.loc[effects.term.eq(term)].sort_values('subject')
                ax.errorbar(part['mean'], part.subject,
                            xerr=np.vstack([part['mean']-part.ci_low, part.ci_high-part['mean']]),
                            fmt='o', capsize=4)
                ax.axvline(0, color='gray')
                ax.set(yticks=part.subject, yticklabels=[f'S{int(s):02d}' for s in part.subject],
                       xlabel=label+'\nStandardized association with B', ylabel='Participant')
            save(fig, name)

        for onset in ('all', 'isolated'):
            name = 'stop1_switch_additional_' + onset
            keep = selected_panels(tables, name)
            panels = [(metric, label) for metric, label in
                      [('B', 'Human-action gain B (nats)'), ('D', 'New − old support D (nats)')]
                      if metric in keep]
            if not panels:
                continue
            curves = tables.get('stop1_participant_switch_curves')
            if curves is None:
                raw = tables.get('stop1_switch_curves', pd.DataFrame())
                if raw.empty:
                    continue
                curves = participant_means(raw, ['population', 'onset', 'metric', 'bin', 'lag'])
            curves = curves.loc[curves.population.eq('additional') & curves.onset.eq(onset)]
            fig, axes = plt.subplots(1, len(panels), figsize=(9*len(panels), 6), squeeze=False)
            for ax, (metric, label) in zip(axes.flat, panels):
                lines(ax, curves.loc[curves.metric.eq(metric)], 'lag')
                ax.axvline(0, color='gray', linestyle='--')
                ax.set(xlabel='Seconds from human action switch', ylabel=label)
            ax = axes.flat[-1]
            if ax.get_legend_handles_labels()[0]:
                ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1))
            save(fig, name)
    return made
