#!/bin/bash
#SBATCH --job-name=lubdub_train
#SBATCH --mail-user=siqiz2@andrew.cmu.edu
#SBATCH --chdir=/ocean/projects/cis250008p/szhang22/lubdub
#SBATCH --output=logs/train_%A_%a.out
#SBATCH --error=logs/train_%A_%a.err
#SBATCH --partition=GPU-shared
#SBATCH --gres=gpu:v100-32:1
#SBATCH --nodes=1
#SBATCH --mem=22G
#SBATCH --time=00-24:00:00 # Max runtime in DD-HH:MM:SS format.

mkdir -p logs
module load anaconda3
source /ocean/projects/cis250008p/szhang22/miniconda3/bin/activate /ocean/projects/cis250008p/szhang22/miniconda3/envs/zsq_lubdub

python train.py --signal_type scg --groups mic_wireless --identifiers bert caroline david nicholas paul --identifier five_n_str_deb