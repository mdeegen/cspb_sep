#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=22
#SBATCH --mem=300G
#SBATCH --job-name=sep_ami_infer
#SBATCH --output=logs/sep_ami_infer_%j.log
#SBATCH --time=2:00:00

source path.sh

normalize=1

exp_dir="${1:?Usage: bash eval_scripts/sep_encoder_ami.sh EXP_DIR}"
# exp_dir="/scratch/hpc-prf-nt2/deegen/deploy/CSPB/s3prl/s3prl/exp/sep_encoder_new/spatial_pretrain_blstm"
# exp_dir="/scratch/hpc-prf-nt2/deegen/deploy/CSPB/s3prl/s3prl/exp/sep_encoder/conditioned"
# exp_dir="/scratch/hpc-prf-nt2/deegen/deploy/CSPB/s3prl/s3prl/exp/sep_encoder_multi/ami_alimeeting_spatial_pretrain"
# exp_dir="/scratch/hpc-prf-nt2/deegen/deploy/CSPB/s3prl/s3prl/exp/sep_ami/wavlm_base_plus_0.001_mdm_bf0246"
echo $exp_dir
# exp_dir_safe="/scratch/hpc-prf-nt2/deegen/deploy/CSPB/s3prl/s3prl/exp/sep_ami_old"

ckpt="${exp_dir}/best-states-dev.ckpt"

data_dir="/scratch/hpc-prf-nt2/deegen/deploy/CSPB/s3prl/s3prl/downstream/sep_ami/MDM"
sdm1_data_dir="/scratch/hpc-prf-nt2/deegen/deploy/CSPB/s3prl/s3prl/downstream/sep_ami/SDM1" # "/export/c02/hzili1/datasets/s3prl_csp/downstream/sep_ami/SDM1/"
test_sets="test_utt_group_1spk test_utt_group_2spk"

# ESPnet checkout (provides utils/ and tools/activate_python.sh)
export ESPNET_DIR="/pc2/groups/hpc-prf-nt1/deegen/venvs/cspb_n2/src/espnet"

# Pretrained AMI ASR + LM: unzipped ami_conformer_bpe100_tlm.zip (see README, "SE / SS" evaluation)
asr_dir=/scratch/hpc-prf-nt2/deegen/deploy/CSPB/s3prl/s3prl/asr_models/ami_conformer_bpe100_tlm
asr_config=$asr_dir/exp/asr_train_asr_conformer_raw_en_bpe100_sp/config.yaml
asr_model=$asr_dir/exp/asr_train_asr_conformer_raw_en_bpe100_sp/valid.acc.ave.pth
lm_config=$asr_dir/exp/lm_train_lm_transformer2_en_bpe100/config.yaml
lm_model=$asr_dir/exp/lm_train_lm_transformer2_en_bpe100/valid.loss.ave_10best.pth
decode_config=$(pwd)/downstream/sep_ami/conf/decode_transformer2.yaml
nj=20
utils=$ESPNET_DIR/egs2/TEMPLATE/asr1/utils
# Job launcher for ASR decoding: run.pl runs locally; on a Slurm cluster use
# decode_cmd="${utils}/slurm.pl --config /path/to/slurm.conf"
decode_cmd="${utils}/run.pl"
echo $exp_dir
echo $asr_dir

start_time=$(date +%s)

for dir in $test_sets; do
  test_dir="$data_dir/$dir"
  sdm1_dir="$sdm1_data_dir/$dir"
  output_dir=$exp_dir/infer/$dir
  num_srcs=$(cat $test_dir/num_srcs)

  python3 downstream/sep_encoder/infer.py $ckpt $test_dir $sdm1_dir $output_dir --normalize $normalize --num_srcs $num_srcs
done

for dir in $test_sets; do
  test_dir="$data_dir/$dir"
  output_dir=$exp_dir/infer/$dir
  mkdir -p $output_dir/split${nj}
  key_file=${output_dir}/wav.scp
  split_scps=""
  for n in $(seq "${nj}"); do
      split_scps+=" ${output_dir}/split${nj}/keys.${n}.scp"
  done
  # shellcheck disable=SC2046,SC2086
  ${utils}/split_scp.pl "${key_file}" ${split_scps}

  # 2. Submit decoding jobs (from asr_dir, so paths inside the ESPnet configs resolve)
  _logdir="${output_dir}/logdir"
  rm -f "${_logdir}/*.log"
  (
    cd $asr_dir
    # . $ESPNET_DIR/tools/activate_python.sh
    # shellcheck disable=SC2046,SC2086
    safe_output_dir="${exp_dir}/infer/${dir}" # --data_path_and_name_and_type "${output_dir}/wav.scp,speech,sound" \

    ${decode_cmd} JOB=1:"${nj}" "${_logdir}"/asr_inference.JOB.log \
        python3 -m espnet2.bin.asr_inference \
            --batch_size 1 \
            --ngpu 0 \
            --data_path_and_name_and_type "${safe_output_dir}/wav.scp,speech,sound"\
            --key_file $output_dir/split${nj}/keys.JOB.scp \
            --asr_train_config $asr_config \
            --asr_model_file $asr_model \
            --output_dir "${_logdir}"/output.JOB \
            --config ${decode_config} \
            --lm_train_config ${lm_config} \
            --lm_file ${lm_model} || { cat $(grep -l -i error "${_logdir}"/asr_inference.*.log) ; exit 1; }
  ) || exit 1

  for f in token token_int score text; do
      if [ -f "${_logdir}/output.1/1best_recog/${f}" ]; then
          for i in $(seq "${nj}"); do
              cat "${_logdir}/output.${i}/1best_recog/${f}"
          done | sort -k1 >"${output_dir}/${f}"
      fi
  done

  python3 downstream/sep_ami/permute.py $test_dir/text ${output_dir}/text ${output_dir}
  ./downstream/sep_ami/score.sh $output_dir word
done

end_time=$(date +%s)
duration=$((end_time - start_time))
echo "Duration: $duration seconds"
