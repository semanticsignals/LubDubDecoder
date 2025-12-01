#!/bin/bash

#SBATCH -p GPU-shared,GPU-small
#SBATCH -N 1
#SBATCH -t 1:30:00
#SBATCH --cpus-per-gpu 5
#SBATCH --gpus=v100-32:1
#SBATCH -o logs/train_cal_%j.out   
#SBATCH -e logs/train_cal_%j.err   

config=$1
user=$2
mkdir -p logs
module load anaconda3
source /ocean/projects/cis250008p/szhang22/miniconda3/bin/activate /ocean/projects/cis250008p/szhang22/miniconda3/envs/zsq_lubdub

python train_cal.py --signal_type scg --groups spk_earphones --identifiers art bert caroline daniel david jiangyifei lauraine lydia nicholas paul shivam xiwen yibo yiwen yuxing zhaofeng qiushi duc chris deb eric finn iman lance regina seungjoo siqi --identifier cal_5_10ep_new --cycle_num=60 --calibration_cycle=5