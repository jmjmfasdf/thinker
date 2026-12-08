"""Prepare, validate and submit 18 independent all-session meta-planning runs.

Typed GPU arrays race for each logical run; an atomic worker claim ensures
that at most one candidate trains it. Submission has no pilot dependency.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


GPU_POLICY = {
    'pong': ['titanrtx', 'rtx3090', 'rtx4090'],
    'enduro': ['titanrtx'],
    'spaceinvaders': ['rtx3090', 'rtx4090'],
}
GAMES = [('pong', 1), ('enduro', 0), ('spaceinvaders', 2)]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def read_manifest(campaign):
    return json.loads((campaign / 'manifest.json').read_text())


def prepare(campaign, pilot):
    import yaml

    reference = read_manifest(pilot)
    root = Path(reference['root'])
    source = root / 'logs/training_sources' / campaign.name
    if campaign.exists() or source.exists():
        raise FileExistsError('Campaign/source already exists; inspect before reusing')
    subprocess.run(['sha256sum', '--quiet', '-c', 'SOURCE.sha256'],
                   cwd=reference['source'], check=True)
    campaign.mkdir(parents=True)
    (campaign / 'slurm').mkdir()
    (campaign / 'audit').mkdir()
    shutil.copytree(reference['source'], source)
    (campaign / 'source').symlink_to(source, target_is_directory=True)
    scripts = root / 'scripts/training'
    for src, dst in [('planning_meta_grid.py', 'planning_meta_grid.py'),
                     ('planning_meta_grid.sh', 'launch.slurm')]:
        shutil.copy2(scripts / src, campaign / dst)
    # Freeze the validated audit/loader helpers with this campaign as well.
    shutil.copy2(pilot / 'planning_meta_pilot.py', campaign / 'planning_meta_pilot.py')
    shutil.copy2(pilot / 'audit/source_changes.patch', campaign / 'audit/source_changes.patch')
    runs = []
    for subject in range(1, 7):
        for game, game_id in GAMES:
            index = len(runs)
            directory = campaign / f'sub{subject:03d}' / game
            directory.mkdir(parents=True)
            config = yaml.safe_load((pilot / game / 'config.yaml').read_text())
            xpid = f"{game}-s{subject:03d}-all-planning-meta-10m-bl{config['batch_length']}-s701-{reference['run_tag']}"
            config.update(icopro_subjects=str(subject), xpid=xpid,
                          total_steps=10000000, checkpoint_interval=1000000)
            if (Path(config['savedir']) / xpid).exists():
                raise FileExistsError(xpid)
            config_path = directory / 'config.yaml'
            config_path.write_text(yaml.safe_dump(config, sort_keys=True))
            smoke = dict(config, xpid=f'{game}-s{subject:03d}-meta-gpu-smoke',
                         savedir=str(directory / 'smoke'), total_steps=2048,
                         checkpoint_interval=500, use_wandb=False,
                         planning_meta_warmup_steps=0, planning_meta_every=1,
                         model_warm_up_n=64)
            (directory / 'smoke.yaml').write_text(yaml.safe_dump(smoke, sort_keys=True))
            files = sorted((root / f'behavioral_data_block/sub-{subject:03d}').glob(
                f'ses-*/*game{game_id}.npz'))
            assert files and {p.parent.name for p in files} == {
                'ses-01', 'ses-02', 'ses-03', 'ses-04'}, (subject, game)
            runs.append(dict(index=index, subject=subject, game=game, game_id=game_id,
                             directory=str(directory), config=str(config_path), xpid=xpid,
                             run_directory=str(Path(config['savedir']) / xpid),
                             gpu_candidates=GPU_POLICY[game],
                             data_files=[dict(path=str(p), size=p.stat().st_size,
                                              sha256=sha(p)) for p in files]))
    manifest = dict(created_at=datetime.now(timezone.utc).isoformat(), root=str(root),
                    source=str(source), commit=reference['commit'],
                    source_sha256=sha(source / 'SOURCE.sha256'),
                    source_reference=str(pilot), source_changes=reference['source_changes'],
                    gpu_policy=GPU_POLICY, runs=runs, total_steps=10000000,
                    checkpoint_interval=1000000, sessions=[1, 2, 3, 4],
                    batch_length=reference['batch_length'], run_tag=reference['run_tag'],
                    pilot_dependency=None,
                    authorization='User requested all 18 full runs submitted immediately.',
                    validation=reference['validation'], gpu_smoke_before_training=True,
                    score_evaluation=False, time_limit='7-00:00:00',
                    wandb_project='jmme425/thinker', wandb_group=campaign.name)
    write_json(campaign / 'manifest.json', manifest)
    protected = [campaign / 'manifest.json', campaign / 'planning_meta_grid.py',
                 campaign / 'launch.slurm', campaign / 'planning_meta_pilot.py',
                 campaign / 'audit/source_changes.patch']
    protected += sorted(campaign.glob('sub*/*/*.yaml'))
    (campaign / 'INPUTS.sha256').write_text(''.join(
        f'{sha(p)}  {p.relative_to(campaign)}\n' for p in protected))
    print(json.dumps(dict(campaign=str(campaign), logical_runs=len(runs),
                          gpu_candidates=sum(len(r['gpu_candidates']) for r in runs))))


def preflight(campaign, index, gpu):
    import os
    import numpy as np
    import torch
    from planning_meta_pilot import flags_for, input_spec, loader_for

    manifest = read_manifest(campaign)
    record = manifest['runs'][index]
    assert record['index'] == index
    flags = flags_for(record['config'])
    assert flags.planning_meta_enabled and flags.planning_backend == 'torch'
    assert flags.total_steps == 10000000 and flags.checkpoint_interval == 1000000
    assert flags.icopro_subjects == str(record['subject'])
    assert flags.icopro_game_id == record['game_id']
    assert flags.icopro_train_sessions == '1,2,3,4' and not flags.icopro_holdout_sessions
    assert flags.icopro_burn_in_steps == flags.icopro_sampling_context == 16
    assert flags.batch_length == manifest['batch_length']
    assert flags.env_n == 16
    assert flags.actor_batch_size == flags.icopro_batch_size == manifest.get('actor_batch_size', 12)
    if 'max_search_steps' in manifest:
        assert flags.max_search_steps == manifest['max_search_steps']
        assert flags.max_depth == manifest['max_depth']
        assert flags.rec_t == manifest['rec_t']
    assert (flags.gpu_learn, flags.gpu_learn_actor, flags.gpu_self_play) == (.5, 1., .5)
    assert flags.actor_h_encoder_norm == flags.actor_x_encoder_norm == 'layer'
    assert flags.model_sr_dynamics_norm == 'group' and not flags.model_disable_bn
    assert flags.voc_gru_connected and flags.voc_gru_gradient_scale == 10.
    assert flags.voc_gate_q_temperature == .01
    assert flags.use_wandb and flags.project == 'thinker'
    assert not flags.ckp and not flags.preload and not flags.preload_actor
    assert flags.xpid == record['xpid']
    assert str(Path(flags.ckpdir).resolve()) == record['run_directory']
    assert not Path(record['run_directory']).exists(), 'Existing output: require explicit resume'
    devices = []
    if gpu:
        assert torch.cuda.device_count() == 2
        devices = [torch.cuda.get_device_name(i) for i in range(2)]
        assert devices[0] == devices[1], devices
        allowed = {'titanrtx': 'TITAN RTX', 'rtx3090': 'RTX 3090', 'rtx4090': 'RTX 4090'}
        assert any(allowed[p] in devices[0] for p in record['gpu_candidates']), devices
        assert not any(os.environ.get(k) for k in (
            'WANDB_SERVICE', '_WANDB_SERVICE', 'DI72_WANDB_ATTEMPT'))
    for item in record['data_files']:
        assert sha(item['path']) == item['sha256'], item['path']
    spec = input_spec(flags)
    loader = loader_for(flags, spec, (1, 2, 3, 4))
    assert {Path(p).resolve() for p in loader.data_files} == {
        Path(item['path']).resolve() for item in record['data_files']}
    length = flags.batch_length
    edges = flags.icopro_burn_in_steps + length
    batch = loader.get_sequence_batch(batch_size=2, sequence_length=length)
    assert batch['obs_seq'].shape[:2] == (2, edges + 1)
    assert batch['actions_seq'].shape == (2, edges)
    assert np.asarray(batch['score_mask']).sum() in (length, 2 * length)
    info = dict(status='PASS', index=index, subject=record['subject'], game=record['game'],
                torch=torch.__version__, gpus=devices, num_actions=spec.num_actions,
                data_files=len(loader.data_files), windows=len(loader._window_refs(flags.batch_length)),
                batch_length=flags.batch_length,
                action_distribution=loader.action_distribution.tolist(),
                source=manifest['source'], xpid=record['xpid'])
    write_json(Path(record['directory']) / ('preflight_gpu.json' if gpu else 'preflight_cpu.json'), info)
    print(json.dumps(info), flush=True)


def submit(campaign):
    manifest = read_manifest(campaign)
    records = manifest['runs']
    assert len(records) == 18
    assert {(r['subject'], r['game']) for r in records} == {
        (subject, game) for subject in range(1, 7) for game in GPU_POLICY}
    assert [r['index'] for r in records] == list(range(18))
    ledger = campaign / 'submissions.json'
    partial = campaign / 'submissions.partial.json'
    if ledger.exists() or partial.exists():
        raise FileExistsError('Existing submissions; inspect before retrying')
    for record in records:
        directory = Path(record['directory'])
        assert not (directory / 'selected').exists()
        assert not Path(record['run_directory']).exists()
        assert json.loads((directory / 'preflight_cpu.json').read_text())['status'] == 'PASS'
    subprocess.run(['sha256sum', '--quiet', '-c', 'INPUTS.sha256'], cwd=campaign, check=True)
    subprocess.run(['sha256sum', '--quiet', '-c', 'SOURCE.sha256'], cwd=manifest['source'], check=True)
    arrays = []
    try:
        for partition in ('titanrtx', 'rtx3090', 'rtx4090'):
            indices = [r['index'] for r in records if partition in r['gpu_candidates']]
            command = ['sbatch', '--parsable', '--hold', '--no-requeue', '--nodes=1', '--ntasks=1',
                       '--cpus-per-task=12', '--mem=62000M', '--time=7-00:00:00',
                       '--partition=' + partition, '--gres=gpu:' + partition + ':2',
                       '--array=' + ','.join(map(str, indices)),
                       '--job-name=meta18-bl' + str(manifest['batch_length']) + '-' + partition, '--chdir=' + str(campaign),
                       '--output=' + str(campaign / 'slurm/%x-%A_%a.out'),
                       '--error=' + str(campaign / 'slurm/%x-%A_%a.err'),
                       str(campaign / 'launch.slurm'), str(campaign)]
            job = subprocess.check_output(command, text=True).strip().split(';')[0]
            assert job.isdigit(), job
            arrays.append(dict(partition=partition, array_job_id=job, indices=indices, command=command))
            write_json(partial, arrays)
        for record in records:
            ids = [f"{a['array_job_id']}_{record['index']}" for a in arrays
                   if record['index'] in a['indices']]
            (Path(record['directory']) / 'candidate_ids.txt').write_text('\n'.join(ids) + '\n')
        write_json(ledger, arrays)
        # All candidate lists are durable before any element becomes runnable.
        for array in arrays:
            subprocess.run(['scontrol', 'release', array['array_job_id']], check=True)
        write_json(campaign / 'released.json', arrays)
    except BaseException:
        for array in arrays:
            subprocess.run(['scancel', array['array_job_id']], check=False)
        raise
    print(json.dumps(arrays, indent=2))


def audit_full(campaign, index):
    from planning_meta_pilot import audit, checkpoint_pair
    record = read_manifest(campaign)['runs'][index]
    directory = Path(record['directory'])
    audit(record['config'], directory / 'completion_audit.json')
    root = Path(record['run_directory'])
    milestones = {}
    for step in range(1000000, 10000000, 1000000):
        milestones[str(step)] = [str(p) for p in checkpoint_pair(root, str(step))]
    milestones['10000000'] = [str(p) for p in checkpoint_pair(root, 'final')]
    write_json(directory / 'checkpoint_inventory.json', milestones)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'preflight', 'submit', 'audit'])
    parser.add_argument('--campaign', required=True, type=Path)
    parser.add_argument('--pilot', type=Path)
    parser.add_argument('--index', type=int)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    if args.command == 'prepare':
        if not args.pilot:
            parser.error('prepare requires --pilot')
        prepare(campaign, args.pilot.resolve())
    elif args.command == 'submit':
        submit(campaign)
    elif args.command == 'preflight':
        for index in ([args.index] if args.index is not None else range(18)):
            preflight(campaign, index, args.gpu)
    else:
        if args.index is None:
            parser.error('audit requires --index')
        audit_full(campaign, args.index)


if __name__ == '__main__':
    main()
