#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=45
#SBATCH --mem=300G
#SBATCH --job-name=sep_ami_pretrain_blstm
#SBATCH --output=logs/sep_ami_pretrain_blstm_%j.log
#SBATCH --time=75:00:00
#  --gpus=1
gpus=1
set -euo pipefail
source path.sh
lr=3.0e-4
total_steps=500000

upstream=wavlm_base_plus
exp_dir=$(pwd)/exp/sep_encoder_new/spatial_pretrain_blstm_not_shared
config=downstream/sep_encoder/config/AMI/cfg_spatial_pretrain_blstm_not_shared.yaml
# Root of the un-beamformed AMI MDM separation dataset.
mdm_dir=/scratch/hpc-prf-nt2/deegen/deploy/CSPB/s3prl/s3prl/downstream/sep_ami/2spk_reverb_diffuse/MDM




cache_dir=/scratch/hpc-prf-nt1/deegen/data/cache  # /net/vol/ameise/cache/s3prl/

# Use this direct command on a debug node. Set gpus>1 and add a DDP launcher only after
# the single-GPU smoke test succeeds.
for split in train dev test; do
  test -d "$mdm_dir/$split" || { echo "Missing MDM split: $mdm_dir/$split" >&2; exit 1; }
done
echo "[sep_encoder] dataset root: $mdm_dir" >&2
echo "[sep_encoder] config: $config" >&2

echo "Saving results to $exp_dir"
# TODO auto resume from the last checkpoint in $exp_dir if it exists.
python3 run_downstream.py --cache_dir "$cache_dir" -p "$exp_dir" -m train -u "$upstream" -d sep_encoder -c "$config" \
  -o "config.runner.total_steps=${total_steps},,config.optimizer.lr=${lr},,config.downstream_expert.loaderrc.train_dir=${mdm_dir}/train,,config.downstream_expert.loaderrc.dev_dir=${mdm_dir}/dev,,config.downstream_expert.loaderrc.test_dir=${mdm_dir}/test"

bash eval_scripts/sep_encoder_ami.sh "$exp_dir"