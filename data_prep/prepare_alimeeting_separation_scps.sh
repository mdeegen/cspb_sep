#!/usr/bin/env bash
# Create the Kaldi SCP files required by sep_alimeeting.SeparationDataset.
#
# Usage:
#   bash data_prep/prepare_alimeeting_separation_scps.sh SEPARATION_ROOT
#
# SEPARATION_ROOT must contain Train, Eval, and Test. Each split must contain:
#   wav/mix/*.wav, wav/s1/*.wav, wav/s2/*.wav
#
# The script creates or replaces:
#   wav.scp, mix.scp, s1.scp, s2.scp, noise.scp (when wav/noise exists)
# It does not copy or modify any WAV files.

set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: $0 SEPARATION_ROOT" >&2
    exit 2
fi

root=$(realpath "$1")
echo "[prepare-alimeeting-separation-scps] root=$root" >&2

make_scp() {
    local wav_dir=$1
    local output_file=$2

    echo "[prepare] scanning: $wav_dir" >&2
    if [[ ! -d "$wav_dir" ]]; then
        echo "ERROR: missing WAV directory: $wav_dir" >&2
        exit 1
    fi

    local count
    count=$(find "$wav_dir" -maxdepth 1 -type f \( -iname '*.wav' -o -iname '*.WAV' \) -print | wc -l)
    echo "[prepare] found $count WAV files in $wav_dir" >&2
    if [[ "$count" -eq 0 ]]; then
        echo "ERROR: no WAV files found in: $wav_dir" >&2
        echo "[prepare] directory contents:" >&2
        find "$wav_dir" -maxdepth 1 -printf '  %f\n' | head -20 >&2
        exit 1
    fi

    : > "$output_file"
    declare -A seen_ids=()
    local wav_path utt_id
    while IFS= read -r wav_path; do
        utt_id=$(basename "$wav_path")
        utt_id=${utt_id%.wav}
        utt_id=${utt_id%.WAV}

        if [[ -n "${seen_ids[$utt_id]:-}" ]]; then
            echo "ERROR: duplicate utterance ID: $utt_id" >&2
            exit 1
        fi
        seen_ids[$utt_id]=1
        printf '%s %s\n' "$utt_id" "$wav_path" >> "$output_file"
    done < <(find "$wav_dir" -maxdepth 1 -type f \( -iname '*.wav' -o -iname '*.WAV' \) -print)

    echo "[prepare] wrote $(wc -l < "$output_file") entries to $output_file" >&2
}

for split in Train Eval Test; do
    d="$root/$split"
    echo "[prepare] ===== split $split: $d =====" >&2
    if [[ ! -d "$d" ]]; then
        echo "ERROR: missing split directory: $d" >&2
        echo "[prepare] available directories under root:" >&2
        find "$root" -maxdepth 1 -mindepth 1 -type d -printf '  %f\n' | sort >&2
        exit 1
    fi

    make_scp "$d/wav/mix" "$d/mix.scp"
    cp "$d/mix.scp" "$d/wav.scp"
    make_scp "$d/wav/s1" "$d/s1.scp"
    make_scp "$d/wav/s2" "$d/s2.scp"

    if [[ -d "$d/wav/noise" ]]; then
        make_scp "$d/wav/noise" "$d/noise.scp"
    else
        echo "[prepare] no noise directory; skipping noise.scp" >&2
    fi

    mix_ids=$(mktemp)
    trap 'rm -f "$mix_ids"' EXIT
    cut -d' ' -f1 "$d/mix.scp" | sort > "$mix_ids"

    for file in s1.scp s2.scp; do
        echo "[prepare] validating IDs: $d/$file" >&2
        if ! diff -u "$mix_ids" <(cut -d' ' -f1 "$d/$file" | sort) >/dev/null; then
            echo "ERROR: utterance IDs differ between $d/mix.scp and $d/$file" >&2
            exit 1
        fi
    done

    echo "[prepare] completed $d: $(wc -l < "$d/wav.scp") utterances" >&2
done

echo "[prepare] all splits completed successfully" >&2

echo "AliMeeting separation SCP files are ready: $root"
