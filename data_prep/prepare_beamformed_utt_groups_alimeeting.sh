#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "Usage: $0 ORIGINAL_GROUP_ROOT BEAMFORMED_GROUP_ROOT" >&2
    exit 2
fi

# bash data_prep/prepare_beamformed_utt_groups_alimeeting.sh \
#     /scratch/hpc-prf-nt2/deegen/deploy/CSPB/s3prl/s3prl/downstream/sep_alimeeting/MDM \
#     /scratch/hpc-prf-nt2/deegen/deploy/CSPB/s3prl/s3prl/downstream/sep_alimeeting/MDM_BF0,4

original_root=$(realpath "$1")
beamformed_root=$(realpath "$2")

groups=(
    Test_utt_group_1spk
    Test_utt_group_2spk
    Eval_utt_group_1spk
    Eval_utt_group_2spk
)

metadata_files=(
    text
    rttm
    reco2dur
    utt2numspks
    utt2overlap
    utt2spk
    num_srcs
)

for group in "${groups[@]}"; do
    src="$original_root/$group"
    dst="$beamformed_root/$group"

    echo "=== Preparing $group ==="

    [[ -d "$src" ]] || {
        echo "Missing original group: $src" >&2
        exit 1
    }

    [[ -d "$dst/wav" ]] || {
        echo "Missing beamformed WAV directory: $dst/wav" >&2
        exit 1
    }

    for file in "${metadata_files[@]}"; do
        if [[ -f "$src/$file" ]]; then
            cp "$src/$file" "$dst/$file"
            echo "Copied $file"
        fi
    done

    : > "$dst/wav.scp"

    while read -r utt_id _; do
        bf_wav="$dst/wav/${utt_id}.wav"

        if [[ ! -f "$bf_wav" ]]; then
            echo "Missing beamformed WAV: $bf_wav" >&2
            exit 1
        fi

        printf '%s %s\n' "$utt_id" "$bf_wav" >> "$dst/wav.scp"
    done < "$src/wav.scp"

    count=$(wc -l < "$dst/wav.scp")
    echo "Created $dst/wav.scp with $count entries"

    if [[ -f "$src/num_srcs" ]]; then
        echo "num_srcs=$(cat "$dst/num_srcs")"
    fi
done

echo "Beamformed utterance-group metadata is ready."