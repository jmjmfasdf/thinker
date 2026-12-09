"""Meta-Thinker 04. One fitted parameter pair per subject/game capture."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

from common.figure_style import paper_style
from common.native_replay import GAME_IDS, digest, verify_chunks
from common.research_inputs import capture_metadata, capture_planning_settings, sha
from common.result_store import ResultStore, _verify
from common.sampling import causal_grid, RULE

GAME_LABELS = {'enduro': 'Enduro', 'pong': 'Pong', 'spaceinvaders': 'Space Invaders'}
COLORS = {'enduro': '#297a69', 'pong': '#985076', 'spaceinvaders': '#365f99'}
FIELDS = ('real_transition', 'initial_root', 'decision_time', 'score_mask', 'search_steps_pre',
          'search_computation', 'current_node_depth_pre', 'control_valid', 'phase_pre',
          'accepted_control', 'actor_control_logits', 'forced_stop')
# Native ActorNet masks illegal controls after constructing the joint logits.
ILLEGAL_CONTROL_LOGIT = -1e9


def episode_counts(trace, sample_mode):
    """Group SEARCH events by their following REAL action, within this episode."""
    real = np.flatnonzero(trace.read('real_transition'))
    if not len(real):
        raise ValueError('Episode has no real actions')
    roots = np.flatnonzero(trace.read('initial_root'))
    if len(roots) != 1 or roots[0] >= real[0]:
        raise ValueError('Expected one initial root before the first real action')
    times = trace.read('decision_time', real)
    if not trace.valid('decision_time')[real].all() or not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise ValueError('Invalid original-order decision clock')
    keep = trace.read('score_mask', real).astype(bool)
    keep[0] = False
    keep[1:] &= np.diff(times) <= .25
    if sample_mode == '15hz':
        _, rows = causal_grid(times, trace.meta['source_first_time'])
        selected = np.zeros(len(real), dtype=bool)
        selected[rows] = True
        keep &= selected
    def owners(events):
        idx = np.searchsorted(real, events)
        if (idx >= len(real)).any():
            raise ValueError('Unpaired search event after the last real action')
        return idx

    comps = np.flatnonzero(trace.read('search_computation'))
    comp_owner = owners(comps)
    budgets = np.bincount(comp_owner, minlength=len(real))
    if not np.array_equal(budgets, trace.read('search_steps_pre', real)):
        raise ValueError('Search event counts differ from REAL budgets')
    comp_rows = comps[keep[comp_owner]]
    # A computation takes a child edge from the pre-event cursor. A reset can
    # return the post-event cursor to the root even after evaluating that edge.
    depth = trace.read('current_node_depth_pre', comp_rows).astype(int) + 1
    if (depth < 1).any():
        raise ValueError('Invalid pre-computation cursor depth')
    choices = np.flatnonzero(trace.read('control_valid') & (trace.read('phase_pre') == 0))
    owner = owners(choices)
    choices = choices[keep[owner]]
    owner = owner[keep[owner]]
    if not trace.valid('actor_control_logits')[choices].all() or not trace.valid('accepted_control')[choices].all():
        raise ValueError('Invalid choice readout')
    logits = trace.read('actor_control_logits', choices)
    accepted = trace.read('accepted_control', choices).astype(int)
    if logits.shape != (len(choices), 3) or not np.isfinite(logits).all() or not np.isin(accepted, [0, 1, 2]).all():
        raise ValueError('Unrecognized native control schema')
    legal = logits != ILLEGAL_CONTROL_LOGIT
    if not legal[np.arange(len(choices)), accepted].all():
        raise ValueError('Accepted an illegal control')
    free = legal[:, 2] & legal[:, :2].any(axis=1)
    _, indices = np.unique(owner[free], return_index=True)
    first_stops = int((accepted[free][indices] == 2).sum())
    capped = trace.read('forced_stop')[comp_rows].astype(bool)
    return (np.bincount(budgets[keep]), np.bincount(depth),
            dict(decisions=int(keep.sum()), computations=len(depth), first_free=len(indices),
                 first_free_stops=first_stops, cap_decisions=int(capped.sum())))


def observed_depth_discount(depth_rows):
    """Average both discount schedules over the same attempted edge visits."""
    counts = np.array([row['count'] for row in depth_rows])
    if counts.sum():
        fitted = np.average([row['weight'] for row in depth_rows], weights=counts)
        reference = np.average([row['reference_weight'] for row in depth_rows], weights=counts)
        change = 100 * (fitted / reference - 1)
    else:
        fitted = reference = change = np.nan
    return dict(mean_fitted_weight=fitted, mean_reference_weight=reference,
                relative_change_percent=change)


def subject_tables(captures, subject, args):
    from analyses.replay_themes import PackedTrace
    params, depths, budgets, episodes = [], [], [], []
    for game, meta in captures.items():
        if meta['replay_sampling'] != 'original-order-v1':
            raise ValueError('Planning parameter analysis requires original-order replay')
        fitted = capture_planning_settings(meta['episodes'], required=True)
        gamma, cost = fitted['discounting'], fitted['think_cost']
        if cost <= 0:
            raise ValueError('Fitted planning cost must be positive')
        budget_counts, depth_counts = [], []
        for entry in meta['episodes']:
            trace = PackedTrace(Path(meta['capture'])/entry['path'])
            if (trace.meta != entry['metadata'] or trace.meta['subject'] != subject
                    or trace.meta['game'] != GAME_IDS[game] or trace.manifest['state'] != 'complete'
                    or trace.n != entry['event_count'] or digest(trace.manifest['files']) != entry['files_sha256']
                    or trace.manifest['files_sha256'] != entry['files_sha256']):
                raise ValueError('Episode manifest or subject/game binding mismatch')
            verify_chunks(trace, FIELDS)
            bc, dc, counts = episode_counts(trace, args.sample_mode)
            budget_counts.append(bc)
            depth_counts.append(dc)
            episodes.append(dict(subject=subject, game=game, episode=entry['episode_id'], **counts))
        totals = pd.DataFrame([e for e in episodes if e['game'] == game])
        n, k, free, stops, caps = (int(totals[col].sum()) for col in
                                   ['decisions','computations','first_free','first_free_stops','cap_decisions'])
        if not n:
            raise ValueError(f'No eligible decisions for sub{subject:03d} {game}')
        for histograms, target, field, denominator in [(budget_counts,budgets,'budget',n),
                                                       (depth_counts,depths,'depth',k)]:
            for index in range(max(1, max(map(len, histograms)))):
                count = sum(int(h[index]) for h in histograms if index < len(h))
                row = dict(subject=subject, game=game, count=count,
                           fraction=count/denominator if denominator else np.nan)
                row[field] = index
                if field == 'depth':
                    row.update(weight=gamma**index, reference_weight=args.reference_gamma**index)
                target.append(row)
        game_depths = [row for row in depths if row['game'] == game]
        params.append(dict(subject=subject, game=game, gamma=gamma, think_cost=cost,
                           reference_gamma=args.reference_gamma, reference_lambda=args.reference_lambda,
                           lambda_change_pct=100*(cost/args.reference_lambda-1),
                           decisions=n, computations=k, mean_budget=k/n, first_free=free,
                           first_free_stops=stops, first_free_stop_rate=stops/free if free else np.nan,
                           without_free_choice=n-free, cap_decisions=caps,
                           mean_depth=sum(r['depth']*r['count'] for r in game_depths)/k if k else np.nan,
                           **observed_depth_discount(game_depths),
                           manifest_sha256=meta['manifest_sha256']))
    return {name: pd.DataFrame(rows) for name,rows in [('parameters',params),('depth_distribution',depths),
                                                         ('budget_distribution',budgets),('episode_counts',episodes)]}


def association_points(p):
    a = p[['subject','game','gamma','think_cost']].copy()
    keys = ['gamma','think_cost']
    game = a.groupby('game')[keys].transform('mean')
    person = a.groupby('subject')[keys].transform('mean')
    return pd.concat([a.assign(adjustment='raw'),
                      a.assign(**(a[keys]-game), adjustment='within_game'),
                      a.assign(**(a[keys]-game-person+a[keys].mean()), adjustment='subject_game_centered')],
                     ignore_index=True)


def correlation(a):
    x, y = a.gamma.to_numpy(), a.think_cost.to_numpy()
    # Scale-specific roundoff in constant, centered values must not become a correlation.
    if len(x)<2 or np.ptp(x)<=1e-14 or np.ptp(y)<=1e-18:
        return np.nan
    return float(np.corrcoef(x,y)[0,1])


def cohort_tables(frames, subjects, games):
    p = pd.concat(frames, ignore_index=True)
    expected = {(s,g) for s in subjects for g in games}
    if len(p)!=len(expected) or set(zip(p.subject,p.game))!=expected:
        raise ValueError('Expected exactly one fitted pair per requested participant and game')
    points = association_points(p)
    tests = []
    for omit in [None, *subjects]:
        subset = p if omit is None else p.loc[p.subject!=omit]
        for adjustment, sample in association_points(subset).groupby('adjustment'):
            tests.append(dict(omitted_subject=omit, adjustment=adjustment, n_pairs=len(sample),
                              n_subjects=sample.subject.nunique(), pearson_r=correlation(sample)))
    paired = []
    for a,b in combinations(games,2):
        for key in ('gamma','think_cost'):
            by_game=p.pivot(index='subject',columns='game',values=key)
            delta=by_game[a]-by_game[b]
            paired.append(dict(game_a=a,game_b=b,parameter=key,n_subjects=len(delta),
                               mean_difference=delta.mean(), median_difference=delta.median(),
                               greater=int((delta>0).sum()),lower=int((delta<0).sum()),equal=int((delta==0).sum())))
    return dict(parameters=p, association_points=points, associations=pd.DataFrame(tests),
                paired_games=pd.DataFrame(paired,columns=['game_a','game_b','parameter','n_subjects',
                                                          'mean_difference','median_difference','greater','lower','equal']))


def _plot_save(fig, root, name):
    from matplotlib import pyplot as plt
    directory = root/'figures'
    directory.mkdir(exist_ok=True)
    fig.tight_layout()
    for ext in ('png','pdf'):
        fig.savefig(directory/f'{name}.{ext}')
    plt.close(fig)


@paper_style()
def _render_cost_and_computation(root, tables, games):
    from matplotlib import pyplot as plt

    fig, (cost, budget, stop) = plt.subplots(1, 3, figsize=(23, 6))
    parameters = tables['parameters'].set_index('game').loc[games]
    x = np.arange(len(games))
    colors = [COLORS[g] for g in games]
    labels = [GAME_LABELS[g] for g in games]
    cost.bar(x, parameters.lambda_change_pct, color=colors)
    cost.axhline(0, color='.35', lw=1)
    stop.bar(x, parameters.first_free_stop_rate, color=colors)
    for ax in (cost, stop):
        ax.set_xticks(x, labels, rotation=22, ha='right')
    distribution = tables['budget_distribution']
    for game in games:
        rows = distribution.loc[(distribution.game == game) & (distribution.budget >= 1)]
        budget.plot(rows.budget, rows.fraction, 'o-', color=COLORS[game])
    last = max(1, int(distribution.budget.max()))
    tick_step = max(1, int(np.ceil((last - 1) / 8)))
    budget.set_xticks(range(1, last + 1, tick_step))
    budget.set_xlim(1, max(1.5, last + .25))
    budget.set(xlabel='Computations per action', ylabel='Fraction of actions')
    cost.set_ylabel('λ change (%)\nfrom initial')
    stop.set(ylabel='P(STOP) at first\nfree choice', ylim=(0, 1))
    _plot_save(fig, root, 'cost_and_computation')


def _render_observed_depth_discount(root, parameters, games):
    from matplotlib import pyplot as plt

    if 'relative_change_percent' not in parameters:
        raise ValueError('Rerun 04 for the selected participants and then aggregate to obtain depth-weighted discounts')
    order = [game for game in ('enduro', 'spaceinvaders', 'pong') if game in games]
    changes = parameters.pivot(index='subject', columns='game', values='relative_change_percent')[order]
    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.axhline(0, color='.5', linestyle='--', linewidth=1.5, zorder=0)
    markers = ('o', 's', '^', 'D', 'v')
    x = np.arange(len(order))
    for index, (subject, values) in enumerate(changes.iterrows()):
        ax.plot(x, values, marker=markers[index % len(markers)], linewidth=2,
                markersize=9, label=f'sub{subject:03d}')
    ax.set_xticks(x, [GAME_LABELS[game] for game in order])
    ax.set_ylabel('Discount weight change (%)')
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', frameon=False)
    _plot_save(fig, root, 'observed_depth_discount_change')


@paper_style()
def render(root, tables, games, group):
    from matplotlib import pyplot as plt
    p=tables['parameters']
    labels=[GAME_LABELS[g] for g in games]
    x=np.arange(len(games))
    if not group:
        fig, (weights, visits) = plt.subplots(1,2,figsize=(16,6))
        depth = tables['depth_distribution']
        depth = depth.loc[depth.depth.between(1, 15)]
        d = np.arange(1, 16)
        weights.plot(d,p.reference_gamma.iloc[0]**d,'--',color='.35',label='Initial γ')
        for game in games:
            z=depth.loc[depth.game==game]
            weights.plot(z.depth,z.weight,color=COLORS[game],label=GAME_LABELS[game])
            visits.plot(z.depth,z.fraction,'o-',color=COLORS[game])
        for ax in (weights,visits):
            ax.set(xlabel='Search depth', xticks=range(1, 16, 2), xlim=(1, 15))
        weights.set_ylabel('Discount weight'); weights.legend()
        visits.set_ylabel('Fraction of computations')
        _plot_save(fig,root,'discount_at_visited_depth')
        _render_cost_and_computation(root, tables, games)
        return

    from analyses.planning_links import association_tables, render_links
    _render_observed_depth_discount(root, p, games)
    links = tables.get('planning_associations')
    if links is None:  # Redraw a pre-extension group from its verified allocation table.
        links = association_tables('04', p)
    render_links('04', root, p, links)
    fig,axes=plt.subplots(1,2,figsize=(16,7))
    for ax,col,ylabel,ref in [(axes[0],'gamma','Fitted γ',p.reference_gamma.iloc[0]),
                               (axes[1],'lambda_change_pct','λ change from initial (%)',0)]:
        z=p.pivot(index='subject',columns='game',values=col).loc[:,games]
        ax.axhline(ref,ls='--',color='.55')
        for subject,row in z.iterrows():
            ax.plot(x,row,'o-',lw=1.6,label=f'sub{subject:03d}')
        ax.plot(x,z.mean(),'D-',lw=3,color='black',label='Mean')
        ax.set_xticks(x,labels,rotation=18,ha='right');ax.set_ylabel(ylabel)
        ax.ticklabel_format(axis='y',useOffset=False)
    axes[-1].legend(bbox_to_anchor=(1.02,1),loc='upper left')
    _plot_save(fig,root,'paired_game_parameters')
    fig,axes=plt.subplots(1,3,figsize=(23,7))
    for ax,mode,xlab,ylab in [(axes[0],'raw','Fitted γ','Fitted λ (×10⁻⁴)'),
                                 (axes[1],'subject_game_centered','Centered γ (×10⁻³)','Centered λ (×10⁻⁶)')]:
        for game in games:
            z=tables['association_points'].query('game == @game and adjustment == @mode')
            ax.scatter(z.gamma*(1 if mode=='raw' else 1000),z.think_cost*(1e4 if mode=='raw' else 1e6),
                       color=COLORS[game],s=65,label=GAME_LABELS[game])
        ax.set(xlabel=xlab,ylabel=ylab)
        ax.ticklabel_format(useOffset=False)
    axes[0].legend()
    assoc=tables['associations'].query("adjustment == 'subject_game_centered'")
    full=assoc.loc[assoc.omitted_subject.isna(),'pearson_r']
    if len(full) and np.isfinite(full.iloc[0]):
        axes[2].axhline(full.iloc[0],color='.35',ls='--',label='All participants');axes[2].legend()
    omit=assoc.dropna(subset=['omitted_subject'])
    axes[2].scatter(omit.omitted_subject,omit.pearson_r,color='#365f99',s=65)
    axes[2].set(xlabel='Omitted participant',ylabel='Centered Pearson r',ylim=(-1.05,1.05))
    axes[2].set_xticks(sorted(p.subject.unique()))
    _plot_save(fig,root,'gamma_lambda_association')


def run_result(args, subject):
    from common.research_cli import code_signature, read_tables
    group = subject is None
    games = [g for g in GAME_LABELS if g in args.games]
    subjects = sorted(args.subjects) if group else [subject]
    owner = 'group' if group else f'sub{subject:03d}'
    base = Path(args.outputs_root)/'04'
    root = base/owner/'cross_game'
    scope = dict(theme='04', analysis='planning_parameters', subjects=subjects, games=games,
                 sample_mode=args.sample_mode, reference_gamma=args.reference_gamma,
                 reference_lambda=args.reference_lambda)
    plot_only = args.render_only or args.stage=='render'
    module = sys.modules[__name__]
    captures, frames = {}, []
    if plot_only:
        saved = json.loads((root/'logs/run.json').read_text())
        _verify(root, saved, required=('prepare','analyze'))
        identity = saved['identity']
        if any(identity.get(k)!=v for k,v in scope.items()):
            raise ValueError('Requested scope differs from saved 04 analysis')
    elif group:
        inputs = {}
        for s in subjects:
            path = base/f'sub{s:03d}'/'cross_game'
            m = json.loads((path/'logs/run.json').read_text())
            _verify(path,m,required=('prepare','analyze'))
            expected = dict(scope,subjects=[s])
            if any(m['identity'].get(k)!=v for k,v in expected.items()):
                raise ValueError(f'Subject {s} has a different game set, reference or sample mode')
            hashes = {g:capture_metadata(args.input_root,s,g)['manifest_sha256'] for g in games}
            if hashes!=m['identity']['capture_manifests']:
                raise ValueError(f'Subject {s} has a stale 04 analysis for this capture collection')
            if m['stages']['analyze']['requested_signature'] != code_signature(module):
                raise ValueError(f'Rerun participant {s} with the current 04 analysis before aggregating')
            inputs[str(s)] = dict(manifests=hashes,analyze=m['stages']['analyze']['signature'],
                                  parameters=m['stages']['analyze']['artifacts']['tables/parameters.csv.gz'])
            frames.append(pd.read_csv(path/'tables/parameters.csv.gz',float_precision='round_trip'))
        identity = dict(scope,participants=inputs)
    else:
        captures = {g:capture_metadata(args.input_root,subject,g) for g in games}
        identity = dict(scope,capture_manifests={g:m['manifest_sha256'] for g,m in captures.items()})
    with ResultStore(root,identity,resume=True) as store:
        if not plot_only:
            with store.stage('prepare',identity):
                pass
            if args.stage=='prepare':
                store.publish(required_stages=('prepare',))
                return str(root)
            tables = None
            analyze_signature = code_signature(module)
            if group:
                from analyses import planning_links
                analyze_signature = dict(analysis=analyze_signature, links=sha(planning_links.__file__))
            with store.stage('analyze',analyze_signature) as stage:
                if not stage.reused:
                    tables = cohort_tables(frames,subjects,games) if group else subject_tables(captures,subject,args)
                    if group:
                        tables['planning_associations'] = planning_links.association_tables('04', tables['parameters'])
                    for name,table in tables.items():
                        stage.write_table(name,table)
            if tables is not None:
                store.meta['scientific_status']='COMPLETED'
                store.meta['analysis']=dict(independent_unit='one fitted checkpoint per participant/game',
                    association='descriptive Pearson r; participant omissions re-center the remaining balanced panel',
                    eligibility='scored original REAL actions with a preceding REAL and at most 0.25 seconds gap',
                    free_stop='first SEARCH choice allowing STOP and CONTINUE; cap termination is never a sampled STOP',
                    sampling=RULE if args.sample_mode=='15hz' else 'all eligible original-order decisions')
                store.meta['table_rows']={k:len(v) for k,v in tables.items()}
            if args.stage=='analyze':
                store.publish(required_stages=('prepare','analyze'))
                return str(root)
        from analyses import planning_links
        with store.stage('render',dict(code=code_signature(module,True), links=sha(planning_links.__file__) if group else None,
                                     style=sha(Path(__file__).resolve().parents[1]/'common/figure_style.py'))) as stage:
            if not stage.reused:
                render(stage.path,read_tables(stage.path),games,group)
        store.publish()
    return str(root)


def run(args):
    if len(set(args.subjects))!=len(args.subjects) or len(set(args.games))!=len(args.games):
        raise ValueError('Duplicate participant or game')
    if not (0 < args.reference_gamma < 1 and np.isfinite(args.reference_lambda) and args.reference_lambda>0):
        raise ValueError('Require a discount reference in (0,1) and positive finite cost reference')
    if args.aggregate:
        print(run_result(args,None),flush=True)
    elif args.workers==1:
        for s in args.subjects:
            print(run_result(args,s),flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results=[pool.submit(run_result,args,s) for s in args.subjects]
            for result in results:
                print(result.result(),flush=True)
