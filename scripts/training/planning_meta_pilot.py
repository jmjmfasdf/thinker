"""Prepare and audit all-session gamma/cost pilots; paired human-action replay.

Evaluation uses seeded, non-overlapping windows in every training session.
It estimates fitting performance, not held-out generalization. Smoke runs have
separate directories and never initialize the actual pilot weights.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import yaml


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def prepare(campaign):
    m = json.loads((campaign / 'manifest.json').read_text())
    root = Path(m['root'])
    base = yaml.safe_load((Path(m['source']) / 'thinker/config/planning_meta.yaml').read_text())
    runs = []
    for game, env_name, game_id in [('pong', 'Pong-v5', 1), ('enduro', 'Enduro-v5', 0),
                                     ('spaceinvaders', 'SpaceInvaders-v5', 2)]:
        directory = campaign / game
        directory.mkdir(exist_ok=True)
        xpid = f"{game}-s001-all-planning-meta-pilot500k-bl{base['batch_length']}-s701-{m['run_tag']}"
        config = dict(base, name=env_name, icopro_game_id=game_id, xpid=xpid,
                      savedir=str(root / 'logs/thinker'),
                      icopro_data_path=str(root / 'behavioral_data_block'),
                      total_steps=500000, checkpoint_interval=100000,
                      auto_res=False, env_n=16, actor_batch_size=12, icopro_batch_size=12,
                      model_batch_size=32, self_play_n=1, gpu_learn=0.5,
                      gpu_learn_actor=1.0, gpu_self_play=0.5, ray_gpu=2,
                      ray_cpu=12, ray_mem=8.0, use_wandb=True, project='thinker',
                      policy_vis_freq=-1, wandb_ckp_freq=0)
        config_path = directory / 'config.yaml'
        assert not (Path(config['savedir']) / xpid).exists(), 'Existing run: refuse overwrite'
        config_path.write_text(yaml.safe_dump(config, sort_keys=True))
        smoke = dict(config, xpid=game+'-meta-gpu-smoke', savedir=str(directory/'smoke'),
                     total_steps=2048, checkpoint_interval=500, use_wandb=False,
                     planning_meta_warmup_steps=0, planning_meta_every=1,
                     model_warm_up_n=64)
        (directory/'smoke.yaml').write_text(yaml.safe_dump(smoke, sort_keys=True))
        files = sorted((root/'behavioral_data_block/sub-001').glob(f'ses-*/*game{game_id}.npz'))
        assert files and {p.parent.name for p in files} == {'ses-01','ses-02','ses-03','ses-04'}
        runs.append(dict(game=game, game_id=game_id, subject=1, xpid=xpid,
                         config=str(config_path), directory=str(directory),
                         run_directory=str(Path(config['savedir'])/xpid),
                         gpu_candidates=m['gpu_policy'][game],
                         data_files=[dict(path=str(p), size=p.stat().st_size, sha256=sha(p)) for p in files]))
    m.update(runs=runs, status='PREPARED', checkpoint_interval=100000,
             batch_length=base['batch_length'],
             evaluation=dict(sessions=[1,2,3,4], burn_in=16, scored_length=base['batch_length'],
                             windows_per_session=64, search_seeds=[9001,9002],
                             checkpoints=[100000,500000], interpretation='in-sample fit',
                             baselines=['training-session majority', 'previous human action',
                                        'training-session action frequency NLL']),
             expansion_gate=None,
             submission_policy='Pilot and 18 full runs submitted independently at user request.')
    write_json(campaign/'manifest.json', m)
    print(json.dumps({'prepared': [r['xpid'] for r in runs]}))


def flags_for(config):
    from thinker import util
    return util.create_setting(args=['--config', str(config)], save_flags=False)


def input_spec(flags):
    from evaluate_dynamic_imitation import resolve_behavior_replay_spec
    return resolve_behavior_replay_spec(flags)


def loader_for(flags, spec, sessions, seed=8128):
    from thinker.bc_loader import FrameStackedBehavioralDataLoader
    return FrameStackedBehavioralDataLoader(
        flags.icopro_data_path, subjects=tuple(map(int, flags.icopro_subjects.split(','))),
        game_id=flags.icopro_game_id, sessions=sessions, split=None,
        num_actions=spec.num_actions, scored_length=flags.batch_length,
        burn_in_steps=flags.icopro_burn_in_steps, sampling_context=flags.icopro_sampling_context,
        frame_stack_n=flags.frame_stack_n, target_size=tuple(spec.observation_shape[-2:]),
        grayscale=flags.grayscale, normalize=spec.observation_dtype == 'float32',
        decision_hz=None, max_time_gap=2.5/15., seed=seed)


def preflight(campaign, game, gpu):
    m = json.loads((campaign/'manifest.json').read_text())
    record = next(r for r in m['runs'] if r['game'] == game)
    flags = flags_for(record['config'])
    assert flags.planning_meta_enabled and flags.planning_backend == 'torch'
    assert flags.total_steps == 500000 and flags.checkpoint_interval == 100000
    assert flags.icopro_train_sessions == '1,2,3,4' and not flags.icopro_holdout_sessions
    assert flags.icopro_burn_in_steps == 16 and flags.batch_length == m['batch_length']
    assert flags.env_n == 16
    assert flags.actor_batch_size == flags.icopro_batch_size == 12
    assert (flags.gpu_learn, flags.gpu_learn_actor, flags.gpu_self_play) == (.5, 1., .5)
    assert flags.use_wandb and flags.project == 'thinker'
    assert not flags.ckp and not flags.preload and not flags.preload_actor
    devices = []
    if gpu:
        assert torch.cuda.device_count() == 2
        devices = [torch.cuda.get_device_name(i) for i in range(2)]
        assert devices[0] == devices[1]
        allowed = {'titanrtx':'TITAN RTX', 'rtx3090':'RTX 3090', 'rtx4090':'RTX 4090'}
        assert any(allowed[v] in devices[0] for v in record['gpu_candidates'])
        assert not any(os.environ.get(k) for k in ('WANDB_SERVICE','_WANDB_SERVICE','DI72_WANDB_ATTEMPT'))
    for f in record['data_files']:
        assert sha(f['path']) == f['sha256'], f['path']
    spec = input_spec(flags)
    loader = loader_for(flags, spec, (1,2,3,4))
    length = flags.batch_length
    edges = flags.icopro_burn_in_steps + length
    batch = loader.get_sequence_batch(batch_size=2, sequence_length=length)
    assert batch['obs_seq'].shape[:2] == (2, edges + 1)
    assert batch['actions_seq'].shape == (2, edges)
    assert np.asarray(batch['score_mask']).sum() in (length, 2 * length)
    info = dict(status='PASS', game=game, torch=torch.__version__, gpus=devices,
                num_actions=spec.num_actions, observation_shape=spec.observation_shape,
                data_files=len(loader.data_files), action_distribution=loader.action_distribution.tolist(),
                windows=len(loader._window_refs(flags.batch_length)), batch_length=flags.batch_length, devices_requested=2,
                source=m['source'], source_commit=m['commit'])
    write_json(Path(record['directory'])/('preflight_gpu.json' if gpu else 'preflight_cpu.json'), info)
    print(json.dumps(info), flush=True)


def read_metrics(path):
    rows, header = [], None
    if not path.exists():
        return rows
    with path.open() as f:
        for line in f:
            fields = next(csv.reader([line]))
            if not fields:
                continue
            if fields[0].lstrip('# ') == '_tick':
                header = [v.lstrip('# ') for v in fields]
            elif header and len(fields) == len(header):
                rows.append(dict(zip(header, fields)))
    return rows


def audit(config, output, smoke=False):
    flags = flags_for(config)
    root = Path(flags.ckpdir)
    from thinker.planning_meta import restore_checkpoint_planning
    from thinker import util
    completion = util.collect_run_completion_evidence(root)
    assert (root/'finish').is_file(), 'Training completion marker missing'
    marker = json.loads((root/'finish').read_text())
    assert marker['status'] == 'complete'
    for key in ('checkpoint_files', 'implementation_sources', 'loaded_extensions'):
        assert marker[key] == completion[key], 'Completion provenance mismatch: ' + key
    actor = torch.load(root/'ckp_actor.tar', map_location='cpu', weights_only=False)
    model = torch.load(root/'ckp_model.tar', map_location='cpu', weights_only=False)
    assert actor['real_step'] >= flags.total_steps
    assert model['real_step'] >= flags.total_steps
    for cp, key in [(actor,'actor_net_state_dict'), (model,'model_net_state_dict')]:
        assert all(torch.isfinite(t).all() for t in cp[key].values() if torch.is_tensor(t))
    restore_checkpoint_planning(flags, actor)
    state = actor['planning_meta_state']
    assert state['updates'] > 0
    rows = read_metrics(root/'logs.csv')
    meta_rows = [r for r in rows if r.get('planning_meta/gamma_gradient','') not in ('','nan')]
    assert meta_rows, 'Meta telemetry is absent'
    for key in ['planning_meta/gamma_gradient','planning_meta/lambda_gradient']:
        values = np.array([float(r[key]) for r in meta_rows])
        assert np.isfinite(values).all() and np.any(values != 0), key
    result = dict(status='TECHNICAL_PASS_REQUIRES_LEARNING_REVIEW', smoke=smoke,
                  actor_step=actor['real_step'], model_step=model['real_step'],
                  gamma=float(flags.discounting), think_cost=float(flags.think_cost),
                  meta_updates=state['updates'], meta_telemetry_rows=len(meta_rows),
                  completion=completion, checkpoints={p.name:sha(p) for p in (root/'ckp_actor.tar',root/'ckp_model.tar')})
    write_json(output, result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('completion','checkpoints')}))


def build_networks(flags, spec, batch, actor_checkpoint, model_checkpoint, device):
    from thinker.actor_net import ActorNet
    from thinker.model_net import ModelNet
    from thinker.cenv import cModelWrapper
    from thinker.dataset_env import BehaviorSequenceVectorEnv
    from thinker import util
    from gymnasium import spaces
    from evaluate_dynamic_imitation import _vector_actor_observation_space
    from thinker.planning_meta import restore_checkpoint_planning
    if actor_checkpoint:
        restore_checkpoint_planning(flags, actor_checkpoint)
    env = BehaviorSequenceVectorEnv(
        **{k:batch[k] for k in ('obs_seq','actions_seq','rewards_seq','done_seq','truncated_seq',
                               'initial_prev_action','score_mask')},
        num_actions=spec.num_actions,
        observation_space=spaces.Box(spec.observation_low,spec.observation_high,
                                     shape=spec.observation_shape,dtype=np.dtype(spec.observation_dtype)))
    model = ModelNet(env.observation_space, env.action_space[0], flags,
                     frame_stack_n=flags.frame_stack_n).to(device)
    if model_checkpoint:
        model.set_weights(model_checkpoint['model_net_state_dict'])
    model.eval()
    template = cModelWrapper(env, len(batch['actions_seq']), flags, model, device=device)
    try:
        actor = ActorNet(obs_space=_vector_actor_observation_space(template.observation_space,len(batch['actions_seq'])),
                         action_space=template.action_space, flags=flags,
                         tree_rep_meaning=util.get_tree_rep_meaning(spec.num_actions,1,flags)).to(device)
    finally:
        template.close()
    if actor_checkpoint:
        actor.set_weights(actor_checkpoint['actor_net_state_dict'])
    actor.eval()
    return actor, model


def checkpoint_pair(root, target):
    pair = []
    for kind in ('actor','model'):
        if target == 'final':
            path = root / f'ckp_{kind}.tar'
        else:
            threshold = int(target)
            candidates = sorted((int(p.name.rsplit('_',1)[1]), p) for p in root.glob(f'ckp_{kind}.tar_step_*')
                                if p.name.rsplit('_',1)[1].isdigit())
            candidates = [(step,p) for step,p in candidates if threshold <= step < threshold+10000]
            assert candidates, f'Missing {kind} checkpoint at {target}'
            path = candidates[0][1]
        pair.append(path)
    return pair


def evaluate(config, target, output, device, windows):
    from thinker.dynamic_imitation import DynamicImitationRunner
    flags = flags_for(config)
    spec = input_spec(flags)
    files, checkpoints = [], [None,None]
    if target != 'untrained':
        files = checkpoint_pair(Path(flags.ckpdir),target)
        checkpoints = [torch.load(p,map_location='cpu',weights_only=False) for p in files]
    torch.manual_seed(701)
    records, identities, distributions = [], [], []
    actor = model = runner = None
    start = time.monotonic()
    try:
        for session in (1,2,3,4):
            loader = loader_for(flags,spec,(session,),seed=8128+session)
            refs = loader._strided_window_refs(flags.batch_length, flags.batch_length)
            rng = np.random.default_rng(8128+session)
            selected = [refs[i] for i in sorted(rng.choice(len(refs),size=min(windows,len(refs)),replace=False))]
            # Loader counts reflect the full session, not the evaluation sample.
            distributions.append((sum(len(ep.actions) for ep in loader._episodes),np.asarray(loader.action_distribution)))
            for window,ref in enumerate(selected):
                batch = loader._materialize_refs([ref], flags.batch_length)
                identities.append({k:np.asarray(batch[k]).tolist() for k in
                                   ('source_file','session','episode_index','window_start','observation_source_index')})
                if actor is None:
                    actor, model = build_networks(flags,spec,batch,*checkpoints,torch.device(device))
                    runner = DynamicImitationRunner(actor,model,flags,device=device,noop_action_index=0)
                for seed in (9001,9002):
                    search_seed = seed + session*100000 + window
                    random.seed(search_seed); np.random.seed(search_seed); torch.manual_seed(search_seed)
                    if device.startswith('cuda'):
                        torch.cuda.manual_seed_all(search_seed)
                    with torch.no_grad():
                        result = runner.rollout(batch,tree_carry=True,training=False)
                    logits = result.logits.detach().cpu()
                    assert torch.isfinite(logits).all()
                    probabilities = logits.softmax(-1).numpy().reshape(-1,spec.num_actions)
                    truth = result.targets.detach().cpu().numpy().reshape(-1)
                    predicted = result.argmax.detach().cpu().numpy().reshape(-1)
                    mask = np.asarray(batch['score_mask'],dtype=bool).reshape(-1)
                    history = np.concatenate([batch['initial_prev_action'][:,None],batch['actions_seq'][:,:-1]],axis=1)
                    previous = history[:,mask].reshape(-1)
                    assert len(truth) == len(previous) == flags.batch_length
                    for offset,(t,p,prev,prob) in enumerate(zip(truth,predicted,previous,probabilities)):
                        records.append(dict(session=session,window=window,seed=seed,offset=offset,
                                            target=int(t),predicted=int(p),previous=int(prev),
                                            nll=float(-np.log(max(prob[t],1e-30))),probability=prob.tolist()))
                if (window+1)%16 == 0:
                    print(json.dumps(dict(session=session,windows_done=window+1,elapsed=time.monotonic()-start)),flush=True)
            del loader
    finally:
        if runner is not None:
            runner.close()
    # Weight session action distributions by their actual target counts.
    prior = np.average(np.stack([p for _,p in distributions]),axis=0,weights=[n for n,_ in distributions])
    truth = np.array([r['target'] for r in records]); prediction = np.array([r['predicted'] for r in records])
    previous = np.array([r['previous'] for r in records]); switches = truth != previous
    confusion = np.zeros((spec.num_actions,spec.num_actions),dtype=int)
    np.add.at(confusion,(truth,prediction),1)
    per_action = {str(a):float((prediction[truth==a]==a).mean()) for a in np.unique(truth)}
    result = dict(interpretation='All-session fitting diagnostic, not held-out prediction',
                  target=target,checkpoint_paths=[str(p) for p in files],
                  checkpoint_steps=[c['real_step'] for c in checkpoints if c],
                  checkpoint_sha256=[sha(p) for p in files],
                  gamma=float(flags.discounting),think_cost=float(flags.think_cost),
                  unique_windows=len(identities),unique_targets=len(identities)*flags.batch_length,
                  scored_length=flags.batch_length,
                  stochastic_replicas=2,nll=float(np.mean([r['nll'] for r in records])),
                  accuracy=float((prediction==truth).mean()),balanced_accuracy=float(np.mean(list(per_action.values()))),
                  switch_accuracy=float((prediction[switches]==truth[switches]).mean()) if switches.any() else None,
                  persist_accuracy=float((prediction[~switches]==truth[~switches]).mean()) if (~switches).any() else None,
                  majority_accuracy=float((truth==prior.argmax()).mean()),
                  previous_action_accuracy=float((previous==truth).mean()),
                  frequency_baseline_nll=float(-np.log(np.maximum(prior[truth],1e-30)).mean()),
                  baseline_frequency=prior.tolist(), per_action_recall=per_action,confusion=confusion.tolist(),
                  windows_sha256=hashlib.sha256(json.dumps(identities,sort_keys=True).encode()).hexdigest(),
                  elapsed_seconds=time.monotonic()-start)
    write_json(output,result)
    write_json(Path(output).with_suffix('.windows.json'),identities)
    write_json(Path(output).with_suffix('.predictions.json'),records)
    print(json.dumps(result),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['prepare','preflight','audit','evaluate'])
    p.add_argument('--campaign',type=Path)
    p.add_argument('--game')
    p.add_argument('--config',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--gpu',action='store_true')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--target',default='final')
    p.add_argument('--device',default='cuda')
    p.add_argument('--windows',type=int,default=64)
    a=p.parse_args()
    torch.set_num_threads(1)
    if a.mode=='prepare': prepare(a.campaign.resolve())
    if a.mode=='preflight': preflight(a.campaign.resolve(),a.game,a.gpu)
    if a.mode=='audit': audit(a.config,a.output,a.smoke)
    if a.mode=='evaluate': evaluate(a.config,a.target,a.output,a.device,a.windows)

if __name__=='__main__': main()
