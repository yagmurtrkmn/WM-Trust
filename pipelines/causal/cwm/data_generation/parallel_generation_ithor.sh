#!/bin/bash
# Generate iTHOR data with data_generation_ithor.py (sequential, one process).
# Usage (from repo root):
#   bash data_generation/parallel_generation_ithor.sh [prefix] [num_sequences] [num_frames]
# Defaults: val, 1000 episodes, 100 steps each.

prefix=${1:-val}
num_sequences=${2:-1000}
num_frames=${3:-100}

out_dir="data/ithor_eval/${prefix}"
mkdir -p "${out_dir}"

echo "Generating prefix=${prefix}  num_sequences=${num_sequences}  num_frames=${num_frames}"
echo "Output: ${out_dir}"

python data_generation/data_generation_ithor.py \
    --output_folder data/ithor_dataset/ \
    --prefix "${prefix}" \
    --num_sequences "${num_sequences}" \
    --num_frames "${num_frames}"

echo "Done. Sequences in ${out_dir}:"
ls "${out_dir}"/*seq_*.npz 2>/dev/null | wc -l
