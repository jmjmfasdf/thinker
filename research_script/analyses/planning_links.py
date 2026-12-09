"""Subject/game associations of fitted planning parameters, evaluation and behavior."""
import inspect
from itertools import permutations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common.figure_style import paper_style
from common.io import signature
from common.research_inputs import capture_planning_settings, sha
from common.result_store import ResultStore, _verify

GAMES = {'enduro': ('Enduro', '#297a69'), 'pong': ('Pong', '#985076'),
         'spaceinvaders': ('Space Invaders', '#365f99')}
LABELS = {'gamma': 'Fitted γ', 'think_cost': 'Fitted λ (×10⁻⁴)',
          'mean_depth': 'Mean search depth', 'mean_budget': 'Computations per\naction (mean)',
          'first_free_stop_rate': 'P(STOP at first\nfree choice)', 'initial_voc': 'Initial EMA VoC',
          'A_V': 'Cumulative revision\n(Aᵥ)', 'U_V': 'Revision per computation\n(Uᵥ)',
          'D_V': 'Net value change\n(Dᵥ)', 'switch_rate': 'Human switch probability',
          'switch_U_V': 'Switch − hold\nrevision (Uᵥ)', 'switch_gain': 'Switch log-score gain\n(nats)'}
PARAMETERS = ('gamma', 'think_cost')
FIGURES = {
    '04': {'planning_allocation': [[('gamma', 'mean_depth'), ('think_cost', 'mean_budget'),
                                    ('think_cost', 'first_free_stop_rate')]]},
    '05': {'planning_value_revision': [[(x, y) for y in ('initial_voc', 'A_V', 'U_V', 'D_V')] for x in PARAMETERS],
           'allocation_value_revision': [[(x, y) for y in ('initial_voc', 'A_V', 'U_V')] for x in ('mean_depth', 'mean_budget')]},
    '07': {'planning_human_switch': [[(x, y) for y in ('switch_rate', 'switch_U_V', 'switch_gain')] for x in PARAMETERS]},
}
SOURCE_TABLES = {'05': ('voc_decisions', 'voc_transitions'),
                 '07': ('heatmap_points', 'voc_readout_gains')}


def association_tables(number, pairs):
    """Descriptive equal-cell correlations; refit game/subject adjustments after each omission."""
    if pairs.duplicated(['subject', 'game']).any():
        raise ValueError('Expected one fitted pair per subject/game')
    records = []
    for rows in FIGURES[number].values():
        for row in rows:
            for x, y in row:
                other = {'gamma': 'think_cost', 'think_cost': 'gamma'}.get(x)
                columns = ['subject', 'game', x, y] + ([other] if other else [])
                valid = pairs[columns].replace([np.inf, -np.inf], np.nan).dropna()
                for omit in [None, *sorted(pairs.subject.unique())]:
                    z = valid if omit is None else valid[valid.subject != omit]
                    values = z[[x, y]].to_numpy(float)
                    game = pd.get_dummies(z.game, dtype=float).to_numpy()
                    person = pd.get_dummies(z.subject, dtype=float).to_numpy()
                    designs = {'raw': np.ones((len(z), 1)), 'within_game': game,
                               'subject_game_centered': np.column_stack([game, person])}
                    if other and len(z):
                        nuisance = z[other].to_numpy(float)
                        # Remove its game means before scaling the small fitted parameter.
                        nuisance = nuisance - z.groupby('game')[other].transform('mean').to_numpy()
                        span = np.max(np.abs(nuisance))
                        designs['within_game_other_parameter'] = (np.column_stack([game, nuisance/span])
                            if span > 1e-12*np.abs(z[other]).max() else game)
                    for mode, design in designs.items():
                        r = slope = np.nan
                        rank = np.linalg.matrix_rank(design) if len(z) else 0
                        if len(z) - rank >= 2:
                            residual = values - design @ np.linalg.lstsq(design, values, rcond=None)[0]
                            # Check variation relative to the original units after residualization.
                            tol = 1e-12 * np.maximum(np.abs(values).max(axis=0), np.finfo(float).tiny)
                            if (np.ptp(residual, axis=0) > tol).all():
                                dx, dy = residual.T
                                r = float(np.corrcoef(dx, dy)[0, 1])
                                slope = float(dx @ dy / (dx @ dx))
                        records.append(dict(predictor=x, outcome=y, adjustment=mode, omitted_subject=omit,
                                            n_pairs=len(z), n_subjects=z.subject.nunique(), n_games=z.game.nunique(),
                                            pearson_r=r, slope=slope))
    return pd.DataFrame(records)


def planning_panel_tests(number, pairs):
    """Test within-game r, permuting entire participant profiles across games."""
    from analyses.stop1_benefit import holm

    n = pairs.subject.nunique()
    exact = n <= 8
    if exact:
        orders = np.asarray(list(permutations(range(n))))
    else:
        rng = np.random.default_rng(20261209)
        orders = np.array([rng.permutation(n) for _ in range(9999)])
    results = []
    for figure, rows in FIGURES[number].items():
        for row in rows:
            for x, y in row:
                # Pivot both on the same subject/game axes; keep the complete panel.
                a, b = (pairs.pivot(index='subject',columns='game',values=key).to_numpy()
                        for key in (x, y))
                a, b = a-a.mean(axis=0), b-b.mean(axis=0)
                denom = np.linalg.norm(a)*np.linalg.norm(b)
                r = p = np.nan
                if n >= 2 and np.isfinite(denom) and denom > 0:
                    r = float(np.sum(a*b)/denom)
                    null = np.einsum('ij,kij->k', a, b[orders])/denom
                    extreme = np.count_nonzero(np.abs(null) >= abs(r)-1e-12)
                    p = extreme/len(orders) if exact else (extreme+1)/(len(orders)+1)
                results.append(dict(figure=figure,predictor=x,outcome=y,pearson_r=r,
                                    n_subjects=n,n_permutations=len(orders),exact=exact,p=p))
    result = pd.DataFrame(results)
    result['p_holm'] = holm(result.p.fillna(1.))
    result.loc[result.p.isna(), 'p_holm'] = np.nan
    return result


@paper_style()
def render_links(number, root, pairs, associations, panel_tests=None):
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    from analyses.planning_parameters import _plot_save

    markers = dict(enumerate(('o', 's', '^', 'D', 'X', 'P'), start=1))
    handles = [Line2D([], [], color=color, lw=3, label=label)
               for game, (label, color) in GAMES.items() if game in set(pairs.game)]
    handles += [Line2D([], [], color='#454545', linestyle='none', marker=markers[s], markersize=10,
                       label=f'sub{s:03d}') for s in sorted(pairs.subject.unique())]
    primary = associations.loc[associations.omitted_subject.isna() & associations.adjustment.eq('within_game')]
    for name, rows in FIGURES[number].items():
        if name == 'allocation_value_revision':
            # Depth remains in the analysis and its original multiple-testing family.
            rows = [row for row in rows if row[0][0] == 'mean_budget']
        fig, axes = plt.subplots(len(rows), len(rows[0]), squeeze=False,
                                 figsize=(7.3*len(rows[0]), 6.6*len(rows)))
        for panels, specs in zip(axes, rows):
            for ax, (x, y) in zip(panels, specs):
                result = primary.loc[primary.predictor.eq(x) & primary.outcome.eq(y)].iloc[0]
                scale = 1e4 if x == 'think_cost' else 1.
                for game, z in pairs.groupby('game'):
                    color = GAMES[game][1]
                    z = z[['subject', x, y]].dropna()
                    for subject, vx, vy in z.itertuples(index=False, name=None):
                        ax.scatter(vx*scale, vy, color=color, marker=markers[subject], s=90, zorder=3)
                    if len(z) > 1 and np.isfinite(result.slope):
                        limits = np.array([z[x].min(), z[x].max()])
                        ax.plot(limits*scale, z[y].mean()+result.slope*(limits-z[x].mean()), color=color)
                ax.set(xlabel=LABELS[x], ylabel=LABELS[y])
                ax.xaxis.set_major_locator(MaxNLocator(3))
                ax.ticklabel_format(useOffset=False, axis='both')
                if np.isfinite(result.pearson_r):
                    label = f'r = {result.pearson_r:+.2f}'
                    if panel_tests is not None:
                        from analyses.revision_figures import stars
                        test = panel_tests.loc[(panel_tests.predictor==x) & (panel_tests.outcome==y)].iloc[0]
                        if np.isfinite(test.p):
                            label += f'\nPanel p = {test.p:.3g} ({stars(test.p)})'
                        else:
                            label += '\nPermutation p unavailable'
                        low, high = ax.get_ylim()
                        ax.set_ylim(low, high + .35 * (high - low))
                    ax.text(.04, .96, label, va='top', transform=ax.transAxes,
                            bbox=dict(facecolor='white', edgecolor='none', alpha=.82))
        axes[0, -1].legend(handles=handles, loc='upper left', bbox_to_anchor=(1., 1.))
        _plot_save(fig, root, name)


def evaluation_pair(root):
    d = pd.read_csv(root/'tables/voc_decisions.csv.gz',
                    usecols=['initial_voc', 'voc_A_V', 'voc_U_V', 'voc_D_V', 'voc_budget'])
    edges = pd.read_csv(root/'tables/voc_transitions.csv.gz', usecols=['depth'])
    if len(edges) != d.voc_budget.sum() or edges.depth.isna().any():
        raise ValueError('Allocation/revision computation support mismatch')
    return dict(n_decisions=len(d), n_computations=len(edges), mean_depth=edges.depth.mean()+1,
                mean_budget=d.voc_budget.mean(), n_initial_voc=d.initial_voc.count(), initial_voc=d.initial_voc.mean(),
                A_V=d.voc_A_V.mean(), U_V=d.voc_U_V.mean(), D_V=d.voc_D_V.mean())


def behavior_pair(root):
    points = pd.read_csv(root/'tables/heatmap_points.csv.gz',
                         usecols=['run', 'incumbent_action', 'human_action', 'switch', 'U_V'])
    d = points.loc[points.incumbent_action.ge(0) & points.human_action.ge(0)]
    if not d.switch.eq(d.human_action.ne(d.incumbent_action)).all():
        raise ValueError('Switch label disagrees with previous raw action')
    conditions = d.groupby(['run', 'switch']).U_V.mean().unstack().reindex(columns=[0, 1])
    contrasts = conditions[1] - conditions[0]
    gains = pd.read_csv(root/'tables/voc_readout_gains.csv.gz')
    gains = gains.loc[gains.target.eq('switch') & gains.reference.eq('reference')].groupby('run').value.mean()
    return dict(n_decisions=len(d), n_switches=d.switch.sum(), n_runs=d.run.nunique(),
                switch_rate=d.groupby('run').switch.mean().mean(), switch_U_V=contrasts.mean(),
                n_contrast_runs=contrasts.count(), switch_gain=gains.mean(), n_gain_runs=gains.count())


def downstream_group(number, args):
    """Aggregate only the numbered analysis's own capture-bound participant tables."""
    base = Path(args.outputs_root)/number
    root = base/'group/cross_game'
    scope = dict(theme=number, analysis='planning_links', subjects=sorted(args.subjects),
                 games=sorted(args.games), sample_mode=args.sample_mode)
    plot_only = args.render_only or args.stage == 'render'
    explicit = args.planning_links_only
    if len(set(args.subjects)) != len(args.subjects) or len(set(args.games)) != len(args.games):
        raise ValueError('Duplicate participant or game')
    sources, fitted = {}, {}
    campaigns = set()
    if plot_only:
        manifest = root/'logs/run.json'
        if not manifest.exists() and not explicit:
            return None
        saved = json.loads(manifest.read_text())
        _verify(root, saved, required=('prepare', 'analyze'))
        identity = saved['identity']
        if any(identity.get(k) != v for k, v in scope.items()):
            raise ValueError('Requested planning group differs from the saved group')
    else:
        for subject in scope['subjects']:
            for game in scope['games']:
                path = base/f'sub{subject:03d}'/game
                record = json.loads((path/'logs/run.json').read_text())
                meta, unit = record['input'], record['identity']
                expected = dict(subject=subject, game=game, theme=number, sample_mode=args.sample_mode,
                                source=signature(meta['manifest_sha256']))
                if any(unit.get(k) != v for k,v in expected.items()):
                    raise ValueError(f'Participant result input or sample mode mismatch: {path}')
                planning = capture_planning_settings(meta['episodes'])
                if not planning:
                    continue
                campaigns.add(Path(meta['capture']).parent.parent)
                if len(campaigns) > 1:
                    raise ValueError('Requested participant results span multiple visualization collections')
                analyze = record['stages']['analyze']
                if analyze['status'] != 'COMPLETED':
                    raise ValueError(f'Incomplete participant analysis: {path}')
                inputs = {f'tables/{k}.csv.gz': analyze['artifacts'][f'tables/{k}.csv.gz'] for k in SOURCE_TABLES[number]}
                for name, checksum in inputs.items():
                    if sha(path/name) != checksum:
                        raise ValueError(f'Changed participant table: {path/name}')
                sources[f'{subject}/{game}'] = dict(manifest=meta['manifest_sha256'], analyze=analyze['signature'],
                                                     tables=inputs, planning=planning)
                fitted[subject, game] = (path, planning)
        if not fitted and not explicit:
            return None  # Older fixed-parameter campaigns have no fitted pair.
        if len(fitted) != len(args.games)*len(args.subjects):
            raise ValueError('Need a fitted planning pair in every requested participant/game capture')
        identity = dict(scope, sources=sources)

    with ResultStore(root, identity, resume=True) as store:
        if not plot_only:
            with store.stage('prepare', identity):
                pass
            if args.stage == 'prepare':
                store.publish(required_stages=('prepare',))
                return str(root)
            summarize = evaluation_pair if number == '05' else behavior_pair
            numerical = dict(metrics=FIGURES[number], pairs=inspect.getsource(summarize),
                             estimator=inspect.getsource(association_tables))
            with store.stage('analyze', signature(numerical)) as stage:
                if not stage.reused:
                    rows = []
                    for (subject, game), (path, params) in fitted.items():
                        observed = summarize(path)
                        rows.append(dict(subject=subject, game=game, gamma=params['discounting'],
                                         think_cost=params['think_cost'], **observed))
                    pairs = pd.DataFrame(rows)
                    stage.write_table('planning_pairs', pairs)
                    stage.write_table('planning_associations', association_tables(number, pairs))
            store.meta['scientific_status'] = 'COMPLETED'
            store.meta['analysis'] = dict(unit='one fitted pair per participant/game, equal weight',
                primary='within-game descriptive Pearson r; leave-one-participant-out with refitting')
            if args.stage == 'analyze':
                store.publish(required_stages=('prepare', 'analyze'))
                return str(root)
        from analyses import planning_parameters
        from common.research_cli import code_signature
        from analyses import revision_figures
        with store.stage('render', dict(code=sha(__file__), plot=code_signature(planning_parameters, True),
                         significance=sha(revision_figures.__file__),
                         style=sha(Path(__file__).resolve().parents[1]/'common/figure_style.py'))) as stage:
            if not stage.reused:
                pairs = stage.read_table('planning_pairs', float_precision='round_trip')
                tests = planning_panel_tests(number, pairs)
                stage.write_table('planning_panel_tests', tests)
                render_links(number, stage.path, pairs, stage.read_table('planning_associations'), tests)
        store.publish()
    return str(root)
