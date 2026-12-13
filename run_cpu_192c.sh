#!/bin/bash
#SBATCH --job-name=ngmix-cpu192
#SBATCH --account=def-waerbeke_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --mem=0
#SBATCH --time=0:35:00
#SBATCH --output=/scratch/cdaley/ngmix-jax-redesign/results/slurm-cpu192-%j.log

set -euo pipefail
module load python/3.12.4
source /scratch/cdaley/ngmix-jax-redesign/.venv/bin/activate
export PYTHONPATH=/scratch/cdaley/ngmix-jax-redesign/src
export NUMBA_CACHE_DIR=/tmp/numba_cache_${SLURM_JOB_ID}
mkdir -p "$NUMBA_CACHE_DIR"
python -u -m jax_ngmix.benchmarks --mode cpu --cores 192 --out /scratch/cdaley/ngmix-jax-redesign/results/bench_cpu_192c.json
