#!/bin/bash
# Example SLURM job for GNet++ training. Adjust the partition, resources and time to your cluster.
#SBATCH --job-name=mogras-gnetpp
#SBATCH --mem-per-cpu=2048
#SBATCH --partition long
#SBATCH --nodes=1
#SBATCH --time 4-00:00:00
#SBATCH -c 39
#SBATCH --gres=gpu:4

echo "node: $(hostname)"
echo "==================================="

echo "Activating Conda"
source ~/.bashrc
conda activate mogras

echo "GNet train"

python GNet_train.py
