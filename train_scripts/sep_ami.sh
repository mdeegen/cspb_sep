#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=300G
#SBATCH --job-name=sep_ami_lr2
#SBATCH --output=logs/sep_ami_%j.log
#SBATCH --time=15:00:00
#  --gpus=1
gpus=1

source path.sh

# Directory where s3prl caches upstream model weights
cache_dir=/scratch/hpc-prf-nt1/deegen/data/cache  # /net/vol/ameise/cache/s3prl/

# Upstream model. Use any s3prl-supported name (e.g. hubert_base, wavlm_base_plus).
# To use a custom pre-trained upstream, uncomment and set:
#   upstream=custom_local
#   ckpt=/path/to/upstream/checkpoint
#   and add:  -k ${ckpt}  to the run_downstream.py call below.
upstream=wavlm_base_plus

lr=0.00001 #0.001 vs 0.0001
port=25652
# distributed="-m torch.distributed.launch --nproc_per_node ${gpus} --master_port ${port}"
distributed=""

# Recording condition. Controls which data directory and channel(s) to use.
# Set cond to one of the values handled in the if-block below.
# cond=mdm_0,2,4,6
cond=mdm_bf0246
if [[ "$cond" == "sdm1" ]]; then
    data="MDM"
    channel="0"
elif [[ "$cond" == "mdm_04" ]]; then
    data="MDM"
    channel="0,4"
elif [[ "$cond" == "mdm_0246" ]]; then
    data="MDM"
    channel="0,2,4,6"
elif [[ "$cond" == "mdm_all" ]]; then
    data="MDM"
    channel="0,1,2,3,4,5,6,7"
elif [[ "$cond" == "mdm_bf04" ]]; then
    data="MDM_BF0,4"
    channel="0"
elif [[ "$cond" == "mdm_bf0246" ]]; then
    data="MDM_BF0,2,4,6"
    channel="0"
elif [[ "$cond" == "mdm_bfall" ]]; then
    data="MDM_BF"
    channel="0"
else
    exit 1
fi

exp_dir="`pwd`/exp/sep_ami/${upstream}_${lr}_${cond}"
# exp_dir="/scratch/hpc-prf-nt2/deegen/experiments/cspb/asr_conditioned_diari_mmcsg/${upstream}_${lr}_${cond}"
mkdir -p $exp_dir

config_file=downstream/sep_ami/config/AMI/cfg.yaml

# Root directory containing the separation data for AMI.
# Expected sub-directories: ${data}/train, ${data}/dev

# sep_data_dir=/path/to/downstream/sep_ami
# train_dir=${sep_data_dir}/${data}/train
# dev_dir=${sep_data_dir}/${data}/dev

# sep_data_dir="/scratch/hpc-prf-nt2/deegen/data/CSPB/AMI/sep_simulated_mixtures"
sep_data_dir="/scratch/hpc-prf-nt2/deegen/deploy/CSPB/s3prl/s3prl/downstream/sep_ami/2spk_reverb_diffuse/MDM_BF0,2,4,6"
train_dir=${sep_data_dir}/train
dev_dir=${sep_data_dir}/dev
test_dir=${sep_data_dir}/test


echo $train_dir
echo $dev_dir
echo $exp_dir

python3 $distributed run_downstream.py \
    --cache_dir ${cache_dir} \
    -p $exp_dir \
    -m train \
    -u $upstream \
    -d sep_ami \
    -c $config_file \
    -o "config.downstream_expert.datarc.channel='${channel}',,config.optimizer.lr=${lr},,config.downstream_expert.loaderrc.train_dir=${train_dir},,config.downstream_expert.loaderrc.dev_dir=${dev_dir},,config.downstream_expert.loaderrc.test_dir=${test_dir}"
