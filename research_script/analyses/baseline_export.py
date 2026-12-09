"""Read full-frame baseline exports without creating an intermediate input cache."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from common.research_inputs import capture_metadata, sha

MODELS=('dqn','drc','fixed_rollout')
GAME_IDS={'enduro':0,'pong':1,'spaceinvaders':2}
ACTION_COUNTS={'enduro':9,'pong':6,'spaceinvaders':6}


def is_raw_export(args):
    root=Path(args.baseline_root)
    return (root/'action_metrics/run_metrics.csv').is_file()


def metric_files(args):
    root=Path(args.baseline_root)
    if is_raw_export(args):
        return [root/'action_metrics/run_metrics.csv',root/'manifest.json',root/'qa.json',
                root/'action_metrics/qa.json']
    return [root/name for name in ('run_metrics.csv','manifest.json','qa.json')]


def prediction_files(args,subject,game):
    root=Path(getattr(args,'baseline_predictions_root',None) or Path(args.baseline_root)/'predictions')
    return [p for model in MODELS for p in
            (root/model/f'sub{subject:03d}_game{GAME_IDS[game]}_seed0.csv.gz',
             root/model/f'sub{subject:03d}_game{GAME_IDS[game]}_seed0.csv.json')]


def read_predictions(paths,subject,game,normalize):
    """Fail on any invalid row or cross-model key/label/history disagreement."""
    gid=GAME_IDS[game];nact=ACTION_COUNTS[game]
    identity=['subject','game','model','seed']
    cols=['run_label','target_index','time','human_action','previous_human_action','episode_id']
    probability=[f'p_{a}' for a in range(nact)]
    result=None
    for model,path,sidecar in zip(MODELS,paths[::2],paths[1::2]):
        meta=json.loads(sidecar.read_text())
        expected=dict(subject=subject,game=gid,model=model,seed=0)
        if meta.get('complete') is not True or any(meta.get('identity',{}).get(k)!=v for k,v in expected.items()):
            raise ValueError('Incomplete or mismatched baseline prediction sidecar: '+str(sidecar))
        header=pd.read_csv(path,nrows=0).columns
        if set(c for c in header if c.startswith('p_'))!=set(probability):
            raise ValueError('Wrong baseline action probability width: '+model)
        r=pd.read_csv(path,usecols=identity+cols+probability)
        if not len(r) or len(r)!=meta.get('rows') or any(not r[k].eq(v).all() for k,v in expected.items()):
            raise ValueError('Baseline prediction row count/identity mismatch: '+model)
        for key in ('target_index','human_action','previous_human_action','episode_id'):
            if not np.isfinite(r[key]).all() or not r[key].eq(np.floor(r[key])).all():
                raise ValueError('Invalid baseline integer field: '+key)
        if (not np.isfinite(r.time).all() or (r.target_index<0).any() or (r.episode_id<0).any() or
            not r.human_action.between(0,nact-1).all() or not r.previous_human_action.between(-1,nact-1).all()):
            raise ValueError('Invalid baseline prediction index/action/time range')
        r['run']=r.run_label.map(lambda label:normalize(label,subject,gid))
        r=r.rename(columns={'target_index':'source_frame','previous_human_action':'incumbent_action'})
        r=r.sort_values(['run','source_frame']).reset_index(drop=True)
        keys=['run','source_frame','time','human_action','incumbent_action','episode_id']
        if r.duplicated(['run','source_frame']).any():raise ValueError('Duplicate baseline decision key')
        if result is None:result=r[keys].copy()
        elif not r[keys].equals(result[keys]):raise ValueError('Cross-model baseline key/label/history mismatch')
        p=r[probability].to_numpy(float)
        if (not np.isfinite(p).all() or (p<0).any() or (p>1).any() or
            not np.allclose(p.sum(1),1,atol=1e-6,rtol=0)):
            raise ValueError('Invalid archived probabilities: '+model)
        action=r.human_action.to_numpy(int)
        result[model+'_correct']=(p.argmax(1)==action).astype(int)
        result[model+'_log_score']=np.log(np.maximum(p[np.arange(len(p)),action],1e-12))
    return result


def scored_support(args,subject,game,frame,normalize,provenance):
    """Derive permitted exclusions from the capture contract, never observed gaps.

    Full-frame export must cover every captured observation; only the declared
    initial unscored edges and the final observation lack a scored REAL target.
    """
    capture=capture_metadata(args.input_root,subject,game)
    manifest=Path(capture['capture'])/'manifest.json'
    provenance.append(dict(role='baseline_support_capture',path=str(manifest.resolve()),sha256=sha(manifest)))
    if capture['replay_sampling']!='original-order-v1':raise ValueError('Raw baseline requires original-order replay')
    support=[]
    for ep in capture['episodes']:
        m=ep['metadata'];start=m['source_first_frame'];n=m['source_logical_observation_count']
        warm=m['unscored_initial_edges']
        if (m['replay_sampling']!='original-order-v1' or warm!=2 or n<3 or
            m['replay_observation_count']!=n or m['scored_edge_count']!=n-1-warm):
            raise ValueError('Unsupported capture scoring boundary contract')
        run=normalize(m['source_id'],subject,GAME_IDS[game])
        reason=np.full(n,'',dtype=object);reason[:warm]='initial_unscored_edge';reason[-1]='final_observation_no_edge'
        support.append(pd.DataFrame(dict(run=run,source_frame=np.arange(start,start+n),
            episode_id=m['source_episode_index'],exclusion_reason=reason,source_sha256=m['source_sha256'])))
    support=pd.concat(support,ignore_index=True)
    keys=['run','source_frame']
    if support.duplicated(keys).any():raise ValueError('Overlapping capture source episodes')
    joined=frame[keys+['episode_id']].merge(support,on=keys,how='outer',validate='one_to_one',indicator=True,
                                          suffixes=('','_capture'))
    if not joined._merge.eq('both').all() or not joined.episode_id.eq(joined.episode_id_capture).all():
        raise ValueError('Full-frame baseline/capture observation or episode coverage mismatch')
    return joined[keys+['exclusion_reason','source_sha256']]
