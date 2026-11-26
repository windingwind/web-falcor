#!/usr/bin/env bash
#SBATCH --job-name=v2r-s5-gate
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:25:00
#SBATCH --output=stack5-%j.log
set -euo pipefail

stage=$PWD
{
    IFS= read -r runtime
    IFS= read -r mode
} < "$stage/nemo-runtime.txt"
export V2R_GATE_PORT=$((19000 + SLURM_JOB_ID % 1000))
bash "$stage/unpack-stack5-driver-gate.sh" "$stage" "$runtime" "$stage/receipts-$SLURM_JOB_ID" 620 "$mode"
