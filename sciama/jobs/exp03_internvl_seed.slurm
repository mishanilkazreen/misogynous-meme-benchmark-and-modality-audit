#!/bin/bash
#SBATCH --job-name=exp03-internvl-seed
#SBATCH --partition=gpu.q
#SBATCH --nodes=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=results/sciama/logs/%x_%j.log
#SBATCH --error=results/sciama/logs/%x_%j.err
# SCA-05 (round 2): extra QLoRA seeds for an InternVL model already run through S5 (seed 1).
# Same training and evaluation settings as exp03_internvl_scaling.slurm, without the zero-shot step
# (zero-shot outputs do not depend on the seed and already exist). Outputs and adapters are named by
# seed, and the prerequisite check refuses to queue if they exist, so seed-1 files are never replaced.
# Submit ONLY through the checked wrapper:
#   bash sciama/submit.sh S5-seed MODEL_ID=<verified-hf-id> TASK=singleclass SEED=2
source sciama/jobs/_env.sh
: "${MODEL_ID:?set MODEL_ID}" "${TASK:?set TASK}" "${SEED:?set SEED}"
uv run python sciama/sciama_checks.py prereqs --job S5-seed --model-id "$MODEL_ID" --task "$TASK" --seed "$SEED" --in-job
CLEAN=$(echo "${MODEL_ID##*/}" | tr '[:upper:]' '[:lower:]' | tr '-' '_')
uv run python scripts/train_vlm.py --model-id "$MODEL_ID" --task "$TASK" --epochs 3 --batch-size 4 \
  --lr 2e-5 --text-source provided --seed "$SEED" --quantize 4bit --device cuda
ADAPTER="results/models/lora_${CLEAN}_${TASK}_seed${SEED}"
require_file "$ADAPTER/adapter_config.json"
for SPLIT in validation test; do
  uv run python scripts/benchmark_internvl.py --model-id "$MODEL_ID" --task "$TASK" --split "$SPLIT" \
    --text-source provided --lora-path "$ADAPTER" --seed "$SEED" --quantize 4bit --device cuda
done
echo "=== DONE exp03-seed $MODEL_ID TASK=$TASK SEED=$SEED ==="
