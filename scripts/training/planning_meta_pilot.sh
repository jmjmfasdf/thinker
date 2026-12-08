#!/bin/bash
set -euo pipefail
unset WANDB_SERVICE _WANDB_SERVICE DI72_WANDB_ATTEMPT WANDB_API_KEY WANDB_DISABLED
CAMPAIGN="$(realpath "${1:?campaign}")"
GAME="${2:?game}"
case "$GAME" in pong|enduro|spaceinvaders) ;; *) exit 2;; esac
RUN="$CAMPAIGN/$GAME"
# Claim before unpacking, GPU preflight or any training output is written.
if ! mkdir "$RUN/selected" 2>/dev/null; then
    echo 'Another GPU candidate owns this logical run.'
    exit 0
fi
printf '%s\n' "$SLURM_JOB_ID" > "$RUN/selected/job_id"
printf '%s\n' "$SLURM_JOB_NODELIST" > "$RUN/selected/node"
date -Is > "$RUN/selected/started_at"
trap 'code=$?; printf "%s\n" "$code" > "$RUN/selected/exit_code"; date -Is > "$RUN/selected/ended_at"' EXIT
while IFS= read -r sibling; do
    [[ "$sibling" =~ ^[0-9]+$ ]] || exit 2
    if [[ "$sibling" != "$SLURM_JOB_ID" ]]; then
        scancel "$sibling" >> "$RUN/selected/cancellation.log" 2>&1 || true
    fi
done < "$RUN/candidate_ids.txt"
SOURCE="$(realpath "$CAMPAIGN/source")"
cd "$SOURCE"
sha256sum --quiet -c SOURCE.sha256
cd "$CAMPAIGN"
sha256sum --quiet -c INPUTS.sha256
JOBTMP="/scratch/$USER/meta${SLURM_JOB_ID}"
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
PYTHON=python
SCRIPT="$CAMPAIGN/planning_meta_pilot.py"
printf 'PREFLIGHT\n' > "$RUN/selected/stage"
$PYTHON -u "$SCRIPT" preflight --campaign "$CAMPAIGN" --game "$GAME" --gpu > "$RUN/preflight_gpu.log" 2>&1
python -m pytest -q thinker/tests/test_planning_meta.py > "$RUN/runtime_meta_tests.log" 2>&1
printf 'GPU_SMOKE\n' > "$RUN/selected/stage"
$PYTHON -u thinker/train.py --config "$RUN/smoke.yaml" > "$RUN/smoke_train.log" 2>&1
$PYTHON -u "$SCRIPT" audit --config "$RUN/smoke.yaml" --output "$RUN/smoke_audit.json" --smoke > "$RUN/smoke_audit.log" 2>&1
printf 'PILOT_TRAINING\n' > "$RUN/selected/stage"
$PYTHON -u thinker/train.py --config "$RUN/config.yaml" > "$RUN/train.log" 2>&1
printf 'CHECKPOINT_AUDIT\n' > "$RUN/selected/stage"
$PYTHON -u "$SCRIPT" audit --config "$RUN/config.yaml" --output "$RUN/completion_audit.json" > "$RUN/completion_audit.log" 2>&1
printf 'ACTION_PREDICTION\n' > "$RUN/selected/stage"
for TARGET in 100000 final; do
    $PYTHON -u "$SCRIPT" evaluate --config "$RUN/config.yaml" --target "$TARGET" --output "$RUN/prediction_${TARGET}.json" > "$RUN/prediction_${TARGET}.log" 2>&1
done
printf 'AWAITING_LEARNING_REVIEW\n' > "$RUN/selected/stage"
