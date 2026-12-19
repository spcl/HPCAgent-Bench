#!/usr/bin/env bash
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
out=$(realpath -m "${1:?Pass a fresh result directory}")
[[ $out == "$repo"/results/seissol-reuse-* ]]
mkdir "$out"
stage="$out/sources/experiments/seissol_reuse"
mkdir -p "$stage"
cp "$repo"/experiments/seissol_reuse/{*.py,*.sbatch,stage.sh} "$stage/"
if [[ ${2:-} == --with-archived ]]; then
    mkdir "$stage/archived"
    cp "$repo"/case_study_data/versions/seissol_tensor_contraction/*.py "$stage/archived/"
    cp "$repo/results/seissol-fp16-XL-fusion-20261216T201430Z/sources/twowarp32.py" "$stage/archived/"
fi
(cd "$out" && find sources -type f -print0 | sort -z | xargs -0 sha256sum > sources.sha256)
sha256sum "$repo"/uv.lock > "$out/uv.sha256"
