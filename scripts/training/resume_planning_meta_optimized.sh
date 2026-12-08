#!/bin/bash
# Resume one existing run after a tree optimization and self-play GPU relocation.
set -euo pipefail
unset WANDB_SERVICE _WANDB_SERVICE DI72_WANDB_ATTEMPT WANDB_API_KEY WANDB_DISABLED
SOURCE="$(realpath "${1:?validated frozen source}")"
CAMPAIGN="$(realpath "${2:?original campaign}")"
RUN="$(realpath "${3:?original campaign run}")"
ATTEMPT="$RUN/optimization_resume_${SLURM_JOB_ID:?}"
mkdir "$ATTEMPT"
trap 'code=$?; printf "%s\n" "$code" > "$ATTEMPT/exit_code"; date -Is > "$ATTEMPT/ended_at"' EXIT
printf '%s\n' "$SLURM_JOB_ID" > "$ATTEMPT/job_id"
printf '%s\n' "$SLURM_JOB_NODELIST" > "$ATTEMPT/node"
date -Is > "$ATTEMPT/started_at"
if [[ -d "$RUN/selected" ]]; then
    cp -a "$RUN/selected" "$ATTEMPT/selection_before_resume"
    for NAME in job_id node started_at ended_at exit_code stage; do
        ln -sfn "$ATTEMPT/$NAME" "$RUN/selected/$NAME"
    done
fi
cd "$SOURCE"
sha256sum --quiet -c SOURCE.sha256
cd "$CAMPAIGN"
sha256sum --quiet -c INPUTS.sha256
JOBTMP="/scratch/$USER/metaopt${SLURM_JOB_ID}"
ARCHIVE=/work/jeongmin/conda-envs/dynamic-thinker-py310.tar.zst
test "$(sha256sum "$ARCHIVE" | awk '{print $1}')" = 0221345519333f783c413adca1240991fe2fcdc1a563bf312d4e57001c6b3714
mkdir -p "$JOBTMP/e" "$JOBTMP/tmp" "$JOBTMP/w/cache" "$JOBTMP/w/data"
tar --zstd -xf "$ARCHIVE" -C "$JOBTMP/e"
export PATH="$JOBTMP/e/bin:$PATH" PYTHONPATH="$SOURCE/thinker"
"$JOBTMP/e/bin/conda-unpack"
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$JOBTMP/tmp" RAY_TMPDIR="$JOBTMP/tmp"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export WANDB_USER=jmme425 WANDB_SILENT=true WANDB_MODE=online
export WANDB_RUN_GROUP="$(basename "$CAMPAIGN")" WANDB_DIR="$ATTEMPT"
export WANDB_CACHE_DIR="$JOBTMP/w/cache" WANDB_DATA_DIR="$JOBTMP/w/data"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export RAY_DEDUP_LOGS=0
unset PYTORCH_ALLOC_CONF
cd "$SOURCE"
printf 'VALIDATING_RESUME\n' > "$ATTEMPT/stage"
python - "$RUN/config.yaml" "$ATTEMPT" <<'PY'
from pathlib import Path
import sys, json, shutil, hashlib
import torch, yaml
from thinker import util
from thinker.planning_meta import restore_checkpoint_planning
config, attempt = map(Path, sys.argv[1:])
flags=util.create_setting(args=['--config',str(config),'--ckp','true','--gpu_learn','0.5','--gpu_learn_actor','1.0','--gpu_self_play','0.5','--auto_res','false'],save_flags=False)
assert flags.ckp and flags.planning_meta_enabled and flags.batch_length==6
assert flags.icopro_burn_in_steps==16 and flags.use_wandb
assert (flags.gpu_learn, flags.gpu_learn_actor, flags.gpu_self_play)==(.5,1.,.5)
assert torch.cuda.device_count()==2
assert torch.cuda.get_device_name(0)==torch.cuda.get_device_name(1)
root=Path(flags.ckpdir)
assert not (root/'finish').exists(), 'Run already completed'
backup=attempt/'before_resume'; backup.mkdir()
records={}
for kind in ('actor','model'):
    path=root/f'ckp_{kind}.tar'
    shutil.copyfile(path,backup/path.name)
    cp=torch.load(backup/path.name,map_location='cpu',weights_only=False)
    assert 0 < cp['real_step'] < flags.total_steps
    assert all(torch.isfinite(t).all() for t in cp[f'{kind}_net_state_dict'].values() if torch.is_tensor(t))
    if kind=='actor': restore_checkpoint_planning(flags,cp)
    records[kind]=dict(real_step=cp['real_step'],sha256=hashlib.sha256((backup/path.name).read_bytes()).hexdigest())
for name in ('config_c.yaml','logs.csv','logs_model.csv','meta.json','meta_model.json'):
    if (root/name).exists(): shutil.copyfile(root/name,backup/name)
records.update(run_directory=str(root),wandb_run_id=flags.xpid,source=str(Path.cwd()),gpu_layout=dict(actor=1.0,model=0.5,self_play=0.5))
(attempt/'resume_manifest.json').write_text(json.dumps(records,indent=2)+'\n')
# Persist only resource placement; the backup retains the prior configuration.
saved_config=yaml.safe_load((root/'config_c.yaml').read_text())
saved_config.update(gpu_learn=.5,gpu_learn_actor=1.,gpu_self_play=.5,auto_res=False)
temporary=root/'config_c.yaml.gpu_move.tmp'
temporary.write_text(yaml.safe_dump(saved_config,sort_keys=True))
temporary.replace(root/'config_c.yaml')
PY
python -m pytest -q thinker/tests/test_planning_tree_batch.py thinker/tests/test_planning_meta.py > "$ATTEMPT/runtime_tests.log" 2>&1
printf 'RESUMED_TRAINING\n' > "$ATTEMPT/stage"
python -u thinker/train.py --config "$RUN/config.yaml" --ckp true --gpu_learn 0.5 --gpu_learn_actor 1.0 --gpu_self_play 0.5 --auto_res false > "$ATTEMPT/train.log" 2>&1
printf 'CHECKPOINT_AUDIT\n' > "$ATTEMPT/stage"
if [[ -f "$CAMPAIGN/planning_meta_grid.py" ]]; then
    INDEX="${4:?grid index}"
    python -u "$CAMPAIGN/planning_meta_grid.py" audit --campaign "$CAMPAIGN" --index "$INDEX" > "$ATTEMPT/completion_audit.log" 2>&1
    printf 'COMPLETE\n' > "$ATTEMPT/stage"
else
    python -u "$CAMPAIGN/planning_meta_pilot.py" audit --config "$RUN/config.yaml" --output "$RUN/completion_audit.json" > "$ATTEMPT/completion_audit.log" 2>&1
    printf 'ACTION_PREDICTION\n' > "$ATTEMPT/stage"
    for TARGET in 100000 final; do
        python -u "$CAMPAIGN/planning_meta_pilot.py" evaluate --config "$RUN/config.yaml" --target "$TARGET" --output "$RUN/prediction_${TARGET}.json" > "$ATTEMPT/prediction_${TARGET}.log" 2>&1
    done
    printf 'AWAITING_LEARNING_REVIEW\n' > "$ATTEMPT/stage"
fi
