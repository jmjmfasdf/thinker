#!/bin/bash
set -euo pipefail
unset WANDB_SERVICE _WANDB_SERVICE DI72_WANDB_ATTEMPT WANDB_API_KEY WANDB_DISABLED
CAMPAIGN="$(realpath "${1:?campaign}")"
INDEX="${SLURM_ARRAY_TASK_ID:?array index}"
[[ "$INDEX" =~ ^[0-9]+$ ]] && (( INDEX < 18 )) || exit 2
SUBJECT=$((INDEX / 3 + 1))
GAMES=(pong enduro spaceinvaders)
GAME="${GAMES[$((INDEX % 3))]}"
printf -v SUBJECT_DIR 'sub%03d' "$SUBJECT"
RUN="$CAMPAIGN/$SUBJECT_DIR/$GAME"
CANDIDATE="${SLURM_ARRAY_JOB_ID:?array id}_$INDEX"
# Claim before GPU work and output creation; losers exit without training.
if ! mkdir "$RUN/selected" 2>/dev/null; then
    echo 'Another GPU candidate owns this logical run.'
    exit 0
fi
printf '%s\n' "$CANDIDATE" > "$RUN/selected/job_id"
printf '%s\n' "$SLURM_JOB_NODELIST" > "$RUN/selected/node"
date -Is > "$RUN/selected/started_at"
trap 'code=$?; printf "%s\n" "$code" > "$RUN/selected/exit_code"; date -Is > "$RUN/selected/ended_at"' EXIT
while IFS= read -r sibling; do
    [[ "$sibling" =~ ^[0-9]+_[0-9]+$ ]] || exit 2
    if [[ "$sibling" != "$CANDIDATE" ]]; then
        scancel "$sibling" >> "$RUN/selected/cancellation.log" 2>&1 || true
    fi
done < "$RUN/candidate_ids.txt"
SOURCE="$(realpath "$CAMPAIGN/source")"
cd "$SOURCE"
sha256sum --quiet -c SOURCE.sha256
cd "$CAMPAIGN"
sha256sum --quiet -c INPUTS.sha256
JOBTMP="/scratch/$USER/c15${SLURM_JOB_ID}"
ARCHIVE=/work/jeongmin/conda-envs/dynamic-thinker-py310.tar.zst
test "$(sha256sum "$ARCHIVE" | awk '{print $1}')" = 0221345519333f783c413adca1240991fe2fcdc1a563bf312d4e57001c6b3714
mkdir -p "$JOBTMP/e" "$JOBTMP/tmp" "$JOBTMP/w/cache" "$JOBTMP/w/data"
tar --zstd -xf "$ARCHIVE" -C "$JOBTMP/e"
export PATH="$JOBTMP/e/bin:$PATH" PYTHONPATH="$SOURCE/thinker"
"$JOBTMP/e/bin/conda-unpack"
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$JOBTMP/tmp" RAY_TMPDIR="$JOBTMP/tmp"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export WANDB_USER=jmme425 WANDB_SILENT=true WANDB_MODE=online
export WANDB_RUN_GROUP="$(basename "$CAMPAIGN")" WANDB_DIR="$RUN"
export WANDB_CACHE_DIR="$JOBTMP/w/cache" WANDB_DATA_DIR="$JOBTMP/w/data"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset PYTORCH_ALLOC_CONF
cd "$SOURCE"
SCRIPT="$CAMPAIGN/planning_meta_grid.py"
printf 'PREFLIGHT\n' > "$RUN/selected/stage"
python -u "$SCRIPT" preflight --campaign "$CAMPAIGN" --index "$INDEX" --gpu > "$RUN/preflight_gpu.log" 2>&1
python -m pytest -q thinker/tests/test_planning_tree_batch.py thinker/tests/test_planning_meta.py thinker/tests/test_dynamic_real_state_clock.py > "$RUN/runtime_meta_tests.log" 2>&1
printf 'GPU_SMOKE\n' > "$RUN/selected/stage"
python -u thinker/train.py --config "$RUN/smoke.yaml" > "$RUN/smoke_train.log" 2>&1
python -u "$CAMPAIGN/planning_meta_pilot.py" audit --config "$RUN/smoke.yaml" --output "$RUN/smoke_audit.json" --smoke > "$RUN/smoke_audit.log" 2>&1
printf 'TRAINING_10M\n' > "$RUN/selected/stage"
python -u thinker/train.py --config "$RUN/config.yaml" > "$RUN/train.log" 2>&1
printf 'CHECKPOINT_AUDIT\n' > "$RUN/selected/stage"
python -u "$SCRIPT" audit --campaign "$CAMPAIGN" --index "$INDEX" > "$RUN/completion_audit.log" 2>&1
printf 'COMPLETE\n' > "$RUN/selected/stage"
