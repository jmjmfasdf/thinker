"""Read pilot evidence and produce trajectory/paired prediction diagnostics.

No scheduler mutation or automatic promotion. Bootstrap units are sampled human
windows, averaging the two stochastic search replicas before resampling within
sessions. Intervals describe window sampling, not subject-level generalization.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from planning_meta_pilot import read_metrics, write_json


def finite_number(row, key):
    try:
        v=float(row[key])
        return v if np.isfinite(v) else None
    except (KeyError,ValueError,TypeError):
        return None


def paired_predictions(early_path, late_path):
    early=json.loads(early_path.read_text()); late=json.loads(late_path.read_text())
    assert early['windows_sha256']==late['windows_sha256'], 'Human windows differ'
    old=json.loads(early_path.with_suffix('.predictions.json').read_text())
    new=json.loads(late_path.with_suffix('.predictions.json').read_text())
    key=lambda r: (r['session'],r['window'],r['seed'],r['offset'])
    old_by={key(r):r for r in old}; new_by={key(r):r for r in new}
    assert len(old_by)==len(old) and len(new_by)==len(new)
    assert old_by.keys()==new_by.keys()
    window_rows={}
    for k,a in old_by.items():
        b=new_by[k]
        assert a['target']==b['target'] and a['previous']==b['previous']
        value=[b['nll']-a['nll'],int(b['predicted']==b['target'])-int(a['predicted']==a['target'])]
        window_rows.setdefault(k[:2],[]).append(value)
    keys=sorted(window_rows)
    delta=np.array([np.mean(window_rows[k],axis=0) for k in keys])
    sessions=np.array([k[0] for k in keys])
    rng=np.random.default_rng(20261127)
    replicas=[]
    for _ in range(4000):
        indices=np.concatenate([rng.choice(np.flatnonzero(sessions==s),size=(sessions==s).sum(),replace=True)
                                for s in np.unique(sessions)])
        replicas.append(delta[indices].mean(axis=0))
    ci=np.quantile(replicas,[.025,.975],axis=0)
    metrics=['nll','accuracy','balanced_accuracy','switch_accuracy','persist_accuracy',
             'majority_accuracy','previous_action_accuracy','frequency_baseline_nll']
    return dict(unit='human window; search replicas averaged',unique_windows=len(keys),
                early={k:early[k] for k in metrics},late={k:late[k] for k in metrics},
                nll_delta=float(delta[:,0].mean()),nll_delta_ci95=ci[:,0].tolist(),
                accuracy_delta=float(delta[:,1].mean()),accuracy_delta_ci95=ci[:,1].tolist(),
                per_session={str(s):dict(nll_delta=float(delta[sessions==s,0].mean()),
                                         accuracy_delta=float(delta[sessions==s,1].mean())) for s in np.unique(sessions)},
                interpretation='Negative NLL delta and positive accuracy delta indicate improvement; in-sample only')


def review(campaign):
    m=json.loads((campaign/'manifest.json').read_text())
    result=dict(campaign=str(campaign),games={})
    for run in m['runs']:
        root=Path(run['run_directory']); directory=Path(run['directory'])
        rows=read_metrics(root/'logs.csv')
        entry=dict(rows=len(rows),completion_marker=(root/'finish').is_file(),
                   checkpoint_audit=(directory/'completion_audit.json').is_file())
        for name in ('job_id','node','stage','exit_code'):
            p=directory/'selected'/name
            if p.exists():entry[name]=p.read_text().strip()
        if rows:
            entry['real_step']=finite_number(rows[-1],'real_step')
            latest={}
            for row in rows:
                n=finite_number(row,'planning_meta/updates')
                if n is not None and n>0:
                    # Repeated CSV rows retain previous gradients between updates.
                    latest[int(n)]=row
            fields=['gamma','think_cost','gamma_gradient','lambda_gradient','meta_nll',
                    'pathwise_gradient_norm','score_gradient_norm','seconds','skipped_no_voc_support']
            trajectory=[]
            for n,row in sorted(latest.items()):
                trajectory.append(dict(updates=n,real_step=finite_number(row,'real_step'),
                                       **{k:finite_number(row,'planning_meta/'+k) for k in fields}))
            entry['meta_trajectory']=trajectory
            entry['meta_observed_update_count']=len(trajectory)
            entry['meta_latest_update']=max(latest,default=0)
            entry['meta_observation_note']='CSV may subsample updates; gradients are raw-parameter derivatives'
            for k in ('gamma','think_cost','gamma_gradient','lambda_gradient','meta_nll','seconds'):
                v=[r[k] for r in trajectory if r[k] is not None]
                if v:entry[k]=dict(first=v[0],last=v[-1],min=min(v),max=max(v),median=float(np.median(v)))
            entry['logged_loss_summary']={}
            for k in rows[-1]:
                if k.endswith('loss') or k in ('actor/icopro_nll','actor/icopro_accuracy'):
                    values=[finite_number(r,k) for r in rows]
                    finite=[v for v in values if v is not None]
                    if finite:entry['logged_loss_summary'][k]=dict(last=finite[-1],first=finite[0],min=min(finite),max=max(finite))
        early=directory/'prediction_100000.json'; late=directory/'prediction_final.json'
        if early.is_file() and late.is_file():
            entry['paired_action_prediction']=paired_predictions(early,late)
        entry['review_state']='READY_FOR_SCIENTIFIC_REVIEW' if (entry['checkpoint_audit'] and
                    'paired_action_prediction' in entry) else 'AWAITING_PILOT_EVIDENCE'
        result['games'][run['game']]=entry
    result['all_pilots_ready']=all(g['review_state']=='READY_FOR_SCIENTIFIC_REVIEW' for g in result['games'].values())
    result['promotion']='Requires inspection of learning, gamma/cost trajectories and action prediction for all three games'
    write_json(campaign/'review.json',result)
    print(json.dumps({game:{k:v for k,v in values.items() if k not in ('meta_trajectory','logged_loss_summary')}
                      for game,values in result['games'].items()},indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign',type=Path)
    review(parser.parse_args().campaign.resolve())
