#!/bin/bash
# 拿 2 張卡，在背景開好 demo 用的兩組模型和 router，等 bash demo/demo.sh stop（或時間到）。見 demo.sh 開頭。
#SBATCH --job-name=vt-demo
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:nvidia:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=00:45:00
#SBATCH --output=demo/job-%j.out
cd "$SLURM_SUBMIT_DIR"
exec bash demo/demo.sh job
