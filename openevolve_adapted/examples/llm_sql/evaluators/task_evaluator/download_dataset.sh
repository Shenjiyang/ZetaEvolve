#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base="${ZETA_HF_MIRROR_ROOT:-https://huggingface.co}"
revision=f1dd6c53d739c308f150bb7ff9483c60ad364832
url="${base%/}/datasets/f20180301/adrs-data/resolve/$revision/llm_sql/datasets"
mkdir -p datasets
tmp=$(mktemp -d datasets/.download.XXXXXX)
trap 'rm -rf -- "$tmp"' EXIT
while read -r hash file; do
  curl -fLsS --retry 3 --connect-timeout 20 "$url/$file" -o "$tmp/$file"
done < SHA256SUMS
(cd "$tmp" && sha256sum -c ../../SHA256SUMS)
mv "$tmp"/*.csv datasets/
