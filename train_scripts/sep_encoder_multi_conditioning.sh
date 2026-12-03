#!/usr/bin/env bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=45
#SBATCH --mem=400G
#SBATCH --job-name=sep_encoder_multi_cond
#SBATCH --output=logs/sep_encoder_multi_cond_%j.log
#SBATCH --time=75:00:00

set -euo pipefail
source path.sh

upstream=wavlm_base_plus
lr=3e-4
total_steps=200000
cache_dir=/scratch/hpc-prf-nt1/deegen/data/cache
exp_dir=$(pwd)/exp/sep_encoder_multi/ami_alimeeting_conditioned
config=downstream/sep_encoder_multi/config/AMI/cfg_conditioned.yaml

multi_encoder_ckpt="/scratch/hpc-prf-nt2/deegen/deploy/CSPB/s3prl/s3prl/exp/sep_encoder_multi/ami_alimeeting_spatial_pretrain/best-states-dev.ckpt"

ami_dir=/scratch/hpc-prf-nt2/deegen/deploy/CSPB/s3prl/s3prl/downstream/sep_ami/2spk_reverb_diffuse/MDM
alimeeting_dir=/scratch/hpc-prf-nt2/deegen/deploy/CSPB/s3prl/s3prl/downstream/sep_alimeeting/2spk_reverb_diffuse/MDM

echo "Training $config with spatial encoder checkpoint: $multi_encoder_ckpt"
echo "Saving results to $exp_dir"

python3 run_downstream.py --cache_dir "$cache_dir" -p "$exp_dir" -m train \
  -u "$upstream" -d sep_encoder_multi -c "$config" \
  -o "config.runner.total_steps=${total_steps},,config.optimizer.lr=${lr},,config.downstream_expert.modelrc.spatial_encoder.checkpoint='${multi_encoder_ckpt}',,config.downstream_expert.loaderrc.ami_train_dir=${ami_dir}/train,,config.downstream_expert.loaderrc.ami_dev_dir=${ami_dir}/dev,,config.downstream_expert.loaderrc.ami_test_dir=${ami_dir}/test,,config.downstream_expert.loaderrc.alimeeting_train_dir=${alimeeting_dir}/Train,,config.downstream_expert.loaderrc.alimeeting_dev_dir=${alimeeting_dir}/Eval,,config.downstream_expert.loaderrc.alimeeting_test_dir=${alimeeting_dir}/Test"

bash eval_scripts/sep_encoder_ami.sh "$exp_dir"