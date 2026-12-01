#!/usr/bin/env bash
# Build a complete BeamformIt separation dataset from an existing dataset.
#
# Usage:
#   bash data_prep/prepare_beamformed_separation.sh \
#       ORIGINAL_ROOT BEAMFORMED_ROOT OUTPUT_ROOT
#
# ORIGINAL_ROOT must contain Train/Eval/Test (or train/dev/test) directories
# with s1.scp, s2.scp, reco2dur, and utt2spk.
# BEAMFORMED_ROOT must contain one beamformed WAV per utterance below
# <split>/wav/, produced by beamformit_kaldi.py.
#
# The output contains wav.scp and mix.scp pointing to the BeamformIt WAVs,
# while target/source metadata is copied from ORIGINAL_ROOT.

set -euo pipefail


# bash data_prep/prepare_beamformed_separation_ami.sh \
#     /scratch/hpc-prf-nt2/deegen/deploy/CSPB/s3prl/s3prl/downstream/sep_ami/2spk_reverb_diffuse/MDM \
#     /scratch/hpc-prf-nt2/deegen/deploy/CSPB/s3prl/s3prl/downstream/sep_ami/2spk_reverb_diffuse/MDM_BF0,4 \
#     /scratch/hpc-prf-nt2/deegen/deploy/CSPB/s3prl/s3prl/downstream/sep_ami/2spk_reverb_diffuse/MDM_BF0,4
# Kopiet das grade die alten files einfahc rüber????

if [[ $# -ne 3 ]]; then
    echo "Usage: $0 ORIGINAL_ROOT BEAMFORMED_ROOT OUTPUT_ROOT" >&2
    exit 2
fi

original_root=$(realpath "$1")
beamformed_root=$(realpath "$2")
output_root=$(realpath -m "$3")
mkdir -p "$output_root"

# Keep the split names used by the existing AliMeeting scripts.
for split in dev test train; do
    src="$original_root/$split"
    bf="$beamformed_root/$split"
    out="$output_root/$split"

    for required in s1.scp s2.scp reco2dur utt2spk; do
        [[ -f "$src/$required" ]] || {
            echo "Missing $src/$required" >&2
            exit 1
        }
    done
    [[ -d "$bf/wav" ]] || {
        echo "Missing BeamformIt directory: $bf/wav" >&2
        exit 1
    }

    mkdir -p "$out"

    mapfile -t wav_files < <(find "$bf/wav" -maxdepth 1 -type f -iname '*.wav' -print | sort)
    [[ ${#wav_files[@]} -gt 0 ]] || {
        echo "No beamformed WAV files found in $bf/wav" >&2
        exit 1
    }

    : > "$out/wav.scp"
    for wav_path in "${wav_files[@]}"; do
        utt_id=$(basename "$wav_path")
        utt_id=${utt_id%.*}
        printf '%s %s\n' "$utt_id" "$wav_path" >> "$out/wav.scp"
    done

    # SeparationDataset reads both names; both refer to the beamformed mixture.
    cp "$out/wav.scp" "$out/mix.scp"

    for file in s1.scp s2.scp reco2dur utt2spk; do
        cp "$src/$file" "$out/$file"
    done

    # Preserve optional files when they exist.
    for file in s1_direct.scp s2_direct.scp noise.scp noise_direct.scp metadata.npz; do
        [[ -f "$src/$file" ]] && cp "$src/$file" "$out/$file"
    done

    # Ensure every beamformed utterance has both target-source entries.
    for file in s1.scp s2.scp; do
        comm -23 \
            <(cut -d' ' -f1 "$out/wav.scp" | sort) \
            <(cut -d' ' -f1 "$out/$file" | sort) \
            > "$out/.missing"
        if [[ -s "$out/.missing" ]]; then
            echo "IDs missing from $out/$file:" >&2
            cat "$out/.missing" >&2
            rm -f "$out/.missing"
            exit 1
        fi
        rm -f "$out/.missing"
    done

    echo "Prepared $out ($(wc -l < "$out/wav.scp") utterances)"
done

echo "Beamformed separation dataset ready: $output_root"
