#!/usr/bin/env bash
# Omni training recipe: the three stages that made out/omni/sft_omni_768.pth on the cloud GPU (English mini data).
# Run from anywhere:   bash trainer/omni/train.sh
# Batch sizes are for a 10 GB GPU (RTX 3080). The cloud run used 40 / 40 / 16; batch 40 runs out of memory at 10 GB.
#   stage 1  text -> speech      sft_t2a_mini   whole model, starts from the text SFT model out/llm/full_sft_768.pth
#   stage 2  audio projector     sft_a2a_mini   --mode audio_proj: only the projector that feeds speech into the model
#   stage 3  speech -> speech    sft_a2a_mini   whole model again, small learning rate
set -e
cd "$(dirname "$0")/../.."
BS=${BS:-8}; BS3=${BS3:-4}

python trainer/omni/train_sft_omni.py --data_path dataset/omni/sft_t2a_mini.parquet --epochs 1 --learning_rate 5e-4 \
    --batch_size "$BS" --max_seq_len 512 --from_weight full_sft --from_dir out/llm --save_weight sft_t2a
python trainer/omni/train_sft_omni.py --data_path dataset/omni/sft_a2a_mini.parquet --epochs 1 --learning_rate 5e-4 \
    --batch_size "$BS" --max_seq_len 640 --mode audio_proj --from_weight sft_t2a --from_dir out/omni --save_weight sft_a2a_proj
python trainer/omni/train_sft_omni.py --data_path dataset/omni/sft_a2a_mini.parquet --epochs 1 --learning_rate 2e-5 \
    --batch_size "$BS3" --max_seq_len 768 --from_weight sft_a2a_proj --from_dir out/omni --save_weight sft_omni
