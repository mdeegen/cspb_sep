#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=45
#SBATCH --mem=300G
#SBATCH --job-name=sep_ami_conditioned_diari
#SBATCH --output=logs/sep_ami_conditioned_diari_%j.log
#SBATCH --time=39:00:00
#  --gpus=1

set -euo pipefail
source path.sh

upstream=wavlm_base_plus
exp_dir=$(pwd)/exp/sep_encoder/conditioned_diari
config=downstream/sep_encoder/config/AMI/cfg_conditioned_diari.yaml
# Keep the MDM recordings as the primary input: the dataset selects channel 0
# for WavLM, while the multichannel mixture is still used for GCC features.
mdm_dir=/scratch/hpc-prf-nt2/deegen/deploy/CSPB/s3prl/s3prl/downstream/sep_ami/2spk_reverb_diffuse/MDM

# spatial_encoder_ckpt=/scratch/hpc-prf-nt2/deegen/deploy/CSPB/s3prl/s3prl/exp/sep_encoder_multi/ami_alimeeting_spatial_pretrain/best-states-dev.ckpt
spatial_encoder_ckpt=/scratch/hpc-prf-nt2/deegen/deploy/forschung/DiariZen/recipes/diar_gcc/exp/n2_gcpsd_encoder_fast_new_reproduce_tac_new_big/checkpoints/best/pytorch_model.bin

echo "Training $config with spatial encoder checkpoint: $spatial_encoder_ckpt"
echo "Saving results to $exp_dir"

python3 run_downstream.py -p "$exp_dir" -m train -u "$upstream" -d sep_encoder -c "$config" \
  -o "config.downstream_expert.loaderrc.train_dir=${mdm_dir}/train,,config.downstream_expert.loaderrc.dev_dir=${mdm_dir}/dev,,config.downstream_expert.loaderrc.test_dir=${mdm_dir}/test,,config.downstream_expert.modelrc.spatial_encoder.checkpoint=${spatial_encoder_ckpt}"

bash eval_scripts/sep_encoder_ami.sh "$exp_dir"