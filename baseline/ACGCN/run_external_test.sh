#!/usr/bin/env bash
# Frozen seed-42 Thrombin checkpoints evaluated on the two full external datasets.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mkdir -p logs
checkpoint_root="${1:-result/saved_splits}"
echo "Source checkpoints: ${checkpoint_root}"
python evaluate_external.py --model acgcn-mmp --random_seed 42 --checkpoint_root "$checkpoint_root" --validate_only > /dev/null
python evaluate_external.py --model acgcn-sub --random_seed 42 --checkpoint_root "$checkpoint_root" --validate_only > /dev/null
python -c 'import torch; import dgl; import dgllife; import rdkit; assert torch.cuda.is_available() and torch.cuda.device_count() >= 2, "Two visible CUDA GPUs are required"'
python -u evaluate_external.py --model acgcn-mmp --device cuda:0 \
    --random_seed 42 --source_target thrombin \
    --checkpoint_root "$checkpoint_root" \
    --test_targets mu_opioid_receptor melanocortin_receptor_4 \
    > logs/external_mmp_seed_42.log 2>&1 &
mmp_pid=$!
python -u evaluate_external.py --model acgcn-sub --device cuda:1 \
    --random_seed 42 --source_target thrombin \
    --checkpoint_root "$checkpoint_root" \
    --test_targets mu_opioid_receptor melanocortin_receptor_4 \
    > logs/external_sub_seed_42.log 2>&1 &
sub_pid=$!
status=0
wait "$mmp_pid" || status=1
wait "$sub_pid" || status=1
if (( status != 0 )); then
    echo 'External inference failed; inspect logs/external_*_seed_42.log.' >&2
fi
exit "$status"
