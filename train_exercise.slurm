#!/bin/bash

#SBATCH -p GPU-shared,GPU-small
#SBATCH -N 1
#SBATCH -t 1:30:00
#SBATCH --cpus-per-gpu 5
#SBATCH --gpus=v100-32:1
#SBATCH -o logs/train_exercise_%j.out   
#SBATCH -e logs/train_exercise_%j.err   

config=$1
user=$2
mkdir -p logs
module load anaconda3
source /ocean/projects/cis250008p/szhang22/miniconda3/bin/activate /ocean/projects/cis250008p/szhang22/miniconda3/envs/zsq_lubdub

python train_exercise.py --groups spk_earphones --signal_type gcg --identifiers seungjoo --mode exercise