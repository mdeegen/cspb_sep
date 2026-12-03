#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=45
#SBATCH --mem=300G
#SBATCH --job-name=sep_ami_conditioned_ft_new
#SBATCH --output=logs/sep_ami_conditioned_ft_new_%j.log
#SBATCH --time=35:00:00
#  --gpus=1

set -euo pipefail
source path.sh

upstream=wavlm_base_plus
exp_dir=$(pwd)/exp/sep_encoder/conditioned_ft_new
config=downstream/sep_encoder/config/AMI/cfg_conditioned_ft.yaml
# Keep the MDM recordings as the primary input: the dataset selects channel 0
# for WavLM, while the multichannel mixture is still used for GCC features.
mdm_dir=/scratch/hpc-prf-nt2/deegen/deploy/CSPB/s3prl/s3prl/downstream/sep_ami/2spk_reverb_diffuse/MDM
# spatial_encoder_ckpt=/scratch/hpc-prf-nt2/deegen/deploy/CSPB/s3prl/s3prl/exp/sep_encoder/conditioned/best-states-dev.ckpt
# conditioned_ckpt="/scratch/hpc-prf-nt2/deegen/deploy/CSPB/s3prl/s3prl/exp/sep_encoder/conditioned_multipretrain/best-states-dev.ckpt"
conditioned_ckpt="/scratch/hpc-prf-nt2/deegen/deploy/CSPB/s3prl/s3prl/exp/sep_encoder/conditioned/best-states-dev.ckpt"

echo "Training $config with conditioned checkpoint: $conditioned_ckpt"
echo "in directory: $exp_dir"

python3 run_downstream.py -p "$exp_dir" -m train -u "$upstream" -d sep_encoder -c "$config" -i "$conditioned_ckpt" \
  -o "config.downstream_expert.loaderrc.train_dir=${mdm_dir}/train,,config.downstream_expert.loaderrc.dev_dir=${mdm_dir}/dev,,config.downstream_expert.loaderrc.test_dir=${mdm_dir}/test" # ,,config.downstream_expert.modelrc.spatial_encoder.checkpoint=${spatial_encoder_ckpt}

bash eval_scripts/sep_encoder_ami.sh "$exp_dir"