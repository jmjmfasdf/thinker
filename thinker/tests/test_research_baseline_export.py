"""Full-frame Enduro exports: nine actions, exact support and no silent drops."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'research_script'))
from analyses import baseline_export as export
from analyses import validation_allocation as validation
from common.research_cli import _external_signature


@pytest.fixture
def raw_export(tmp_path,monkeypatch):
    root=tmp_path/'export';(root/'action_metrics').mkdir(parents=True)
    (root/'manifest.json').write_text(json.dumps(dict(complete=True,subjects=[1],games=[0],seeds=[0],models=list(export.MODELS))))
    (root/'qa.json').write_text(json.dumps(dict(complete=True)))
    (root/'action_metrics/qa.json').write_text(json.dumps(dict(complete=True,matches_official_likelihood=True)))
    behavior=tmp_path/'behavior';capture=tmp_path/'capture';capture.mkdir()
    (capture/'manifest.json').write_text('{}')
    rows=[];native=[];episodes=[]
    for block in (1,2):
        run=f'sub001_ses01_block{block:02d}_game0';n=8
        source=f'sub-001/ses-01/sub001-ses01-block{block}-game0.npz'
        action=np.array([8,7,6,5,4,3,2,1]);time=np.arange(n)/30
        path=behavior/source;path.parent.mkdir(parents=True,exist_ok=True)
        np.savez(path,action=action,time=time)
        episodes.append(dict(metadata=dict(source_id=source,source_first_frame=0,source_logical_observation_count=n,
            unscored_initial_edges=2,replay_sampling='original-order-v1',replay_observation_count=n,
            scored_edge_count=n-3,source_episode_index=0,source_sha256=export.sha(path))))
        for f in range(2,n-1):
            native.append(dict(run=source,source_frame=f,time=time[f],human_action=action[f],
                incumbent_action=action[f-1],model_correct=1,log_score=np.log(.8)))
        for i,model in enumerate(export.MODELS):
            p=np.full((n,9),.025);p[np.arange(n),action]=.8
            if i:p[[2,4]]=p[[2,4]][:,::-1]
            data=pd.DataFrame(dict(subject=1,game=0,model=model,seed=0,run_label=run,target_index=np.arange(n),
                time=time,human_action=action,previous_human_action=np.r_[-1,action[:-1]],episode_id=0,
                **{f'p_{a}':p[:,a] for a in range(9)}))
            rows.append((model,data))
    official=[]
    for model in export.MODELS:
        data=pd.concat([d for m,d in rows if m==model],ignore_index=True)
        dest=root/'predictions'/model;dest.mkdir(parents=True)
        data.to_csv(dest/'sub001_game0_seed0.csv.gz',index=False)
        (dest/'sub001_game0_seed0.csv.json').write_text(json.dumps(dict(complete=True,rows=len(data),
            identity=dict(subject=1,game=0,model=model,seed=0))))
        for run,d in data.groupby('run_label'):
            p=d[[f'p_{a}' for a in range(9)]].to_numpy();a=d.human_action.to_numpy(int)
            official.append(dict(model=model,subject=1,game=0,seed=0,run_label=run,decisions=len(d),
                action_accuracy=(p.argmax(1)==a).mean(),LL=np.log(p[np.arange(len(d)),a]).mean()))
    pd.DataFrame(official).to_csv(root/'action_metrics/run_metrics.csv',index=False)
    monkeypatch.setattr(export,'capture_metadata',lambda *a:dict(capture=str(capture),
        replay_sampling='original-order-v1',episodes=episodes))
    decisions=pd.DataFrame(native)
    runs=decisions.groupby('run').size().reset_index(name='n');runs['population']='all'
    args=SimpleNamespace(baseline_root=root,baseline_predictions_root=None,behavior_root=behavior,
                         input_root=capture,sample_mode='all')
    return args,runs,decisions


def compare(fixture):
    args,runs,decisions=fixture
    return validation.baseline_comparison(args,1,'enduro',runs,decisions)


def test_nine_action_raw_export_exact_scored_support(raw_export):
    tables,qa=compare(raw_export)
    assert qa['baseline_decisions']==16 and qa['matched_decisions']==10
    assert qa['baseline_boundary_excluded']==6 and qa['baseline_sampling_excluded']==0
    assert qa['native_excluded']==0 and qa['prediction_format']=='full-frame-csv'
    assert tables['baseline_comparison_decisions'].human_action.max()==6
    assert set(tables['baseline_comparison_subject_scores'].model)==set(validation.COMPARISON_MODELS)
    assert tables['baseline_comparison_run_scores'].groupby('run').n_decisions.nunique().eq(1).all()
    boundary=tables['baseline_comparison_boundary_exclusions']
    assert set(boundary.source_frame)=={0,1,7}
    assert boundary.exclusion_reason.value_counts().to_dict()=={'initial_unscored_edge':4,'final_observation_no_edge':2}


def test_15hz_recomputes_all_models_on_selected_view(raw_export):
    args,runs,decisions=raw_export;args.sample_mode='15hz'
    tables,qa=compare((args,runs,decisions.iloc[::2]))
    assert qa['matched_decisions']==5 and qa['baseline_boundary_excluded']==6
    assert qa['baseline_sampling_excluded']==5
    assert tables['baseline_comparison_run_scores'].groupby('run').n_decisions.nunique().eq(1).all()


def test_missing_interior_native_frame_is_not_a_boundary(raw_export):
    args,runs,decisions=raw_export
    with pytest.raises(ValueError,match='capture-declared scored support'):
        compare((args,runs,decisions.iloc[1:]))


@pytest.mark.parametrize('change',['duplicate','missing','wrong_action','wrong_previous','wrong_time','wrong_episode',
                                  'bad_probability','wrong_width','wrong_identity','incomplete_sidecar'])
def test_corrupt_raw_predictions_fail_closed(raw_export,change):
    args,_,_=raw_export;p=export.prediction_files(args,1,'enduro')[0]
    d=pd.read_csv(p);side=p.with_name('sub001_game0_seed0.csv.json')
    if change=='duplicate':d=pd.concat([d,d.iloc[[0]]],ignore_index=True)
    elif change=='missing':d=d.iloc[1:]
    elif change=='wrong_action':d.loc[0,'human_action']=1
    elif change=='wrong_previous':d.loc[3,'previous_human_action']=0
    elif change=='wrong_time':d.loc[0,'time']=.01
    elif change=='wrong_episode':d.loc[3,'episode_id']=1
    elif change=='bad_probability':d.loc[0,'p_0']=1.5
    elif change=='wrong_width':d=d.drop(columns='p_8')
    elif change=='wrong_identity':d.loc[0,'game']=1
    elif change=='incomplete_sidecar':
        meta=json.loads(side.read_text());meta['complete']=False;side.write_text(json.dumps(meta))
    d.to_csv(p,index=False)
    with pytest.raises(ValueError):compare(raw_export)


def test_original_behavior_change_is_rejected(raw_export):
    args,_,_=raw_export;p=next(args.behavior_root.rglob('*.npz'))
    with p.open('ab') as stream:stream.write(b'changed')
    with pytest.raises(ValueError,match='source hash mismatch'):compare(raw_export)


def test_official_scores_must_be_reproduced(raw_export):
    args,_,_=raw_export;p=export.metric_files(args)[0];d=pd.read_csv(p)
    d.loc[0,'action_accuracy']=.123;d.to_csv(p,index=False)
    with pytest.raises(ValueError,match='reproduce official'):compare(raw_export)


def test_sidecar_changes_invalidate_resume_signature(raw_export):
    args,_,_=raw_export;before=_external_signature('02',args,{},1,'enduro')
    path=export.prediction_files(args,1,'enduro')[1];path.write_text(path.read_text()+'\n')
    assert _external_signature('02',args,{},1,'enduro')!=before
