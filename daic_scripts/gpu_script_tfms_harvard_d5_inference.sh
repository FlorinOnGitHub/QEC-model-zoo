#!/bin/bash
#SBATCH --job-name=model_zoo
#SBATCH --partition=daic-all
#SBATCH --account=daic-eemcs-st-wis
#SBATCH --qos=normal
#SBATCH --time=06:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --mail-type=END,FAIL
#SBATCH --output=slurm_%j.out
#SBATCH --error=slurm_%j.err
#SBATCH --gres=gpu:nvidia_l40:1

echo "Reached bash script at $(date)"

set -exo pipefail

source /etc/profile
module use /opt/insy/modulefiles

PROJECT_DIR="$PWD"
cd "$PROJECT_DIR"

IMAGE_SRC="$PROJECT_DIR/cuda1241.sif"

TMPDIR="${TMPDIR:-/tmp/$USER/$SLURM_JOB_ID}"
mkdir -p "$TMPDIR"

IMAGE="$TMPDIR/cuda1241_${SLURM_JOB_ID}.sif"

cleanup() {
    exit_code=$?

    echo "Cleanup started at $(date) with exit code $exit_code"

    if [ -n "${IMAGE:-}" ] && [ -f "$IMAGE" ]; then
        echo "Removing copied image: $IMAGE"
        rm -f "$IMAGE"
    fi

    if [ -n "${TMPDIR:-}" ] && [ -d "$TMPDIR" ]; then
        rmdir "$TMPDIR" 2>/dev/null || true
    fi

    echo "Cleanup finished at $(date)"

    exit "$exit_code"
}

trap cleanup EXIT
trap 'echo "Received SIGTERM at $(date)"; exit 143' TERM
trap 'echo "Received SIGINT at $(date)"; exit 130' INT

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Submit dir: ${SLURM_SUBMIT_DIR:-unset}"
echo "Project dir: $PROJECT_DIR"
echo "TMPDIR: $TMPDIR"
echo "PWD: $(pwd)"

echo "Checking source image"
ls -lh "$IMAGE_SRC"
apptainer inspect "$IMAGE_SRC"

echo "Copying image to local TMPDIR"
cp "$IMAGE_SRC" "$IMAGE"
ls -lh "$IMAGE"

echo "Testing copied image"
apptainer exec "$IMAGE" bash -lc 'echo inside container; pwd; python3 --version'

echo "Running experiment"
srun apptainer exec --nv \
    --bind "$PROJECT_DIR:$PROJECT_DIR" \
    --pwd "$PROJECT_DIR" \
    "$IMAGE" \
    bash -lc "
        set -euxo pipefail
        export PYTHONPATH='$PROJECT_DIR/src':\${PYTHONPATH:-}

        if [ -f '$PROJECT_DIR/.env' ]; then
            set -a
            source '$PROJECT_DIR/.env'
            set +a
        fi

        python3 QEC_model_zoo/main.py --experiment 'QEC_model_zoo/benchmark/surface code/full_decoder/configs/inference/inference_full_decoders_tfm_models_neutral_atoms_harvard_d5Z.yaml' --decoders tabpfn
    "
