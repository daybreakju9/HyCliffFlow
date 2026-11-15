#!/usr/bin/env bash
set -euo pipefail

package_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$package_dir"
python_bin="${PYTHON:-python}"
trained_root="$package_dir/valid_test/trained_results/mmp"
output_dir="$package_dir/valid_test/output/seed_42/mmp"

"$python_bin" valid_test/train_thrombin.py \
  --settings mmp --device cuda:0 --result-root "$trained_root"
exec "$python_bin" valid_test/independent_test.py \
  --settings mmp --device cuda:0 \
  --result-root "$trained_root" --checkpoint-root "$trained_root" \
  --output-dir "$output_dir"
