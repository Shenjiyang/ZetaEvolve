#!/usr/bin/env bash
# Downloads expert-load.json next to this script (required for EPLB eval).
#
# 默认固定用 hf-mirror（避免你 shell 里 export 了 HF_MIRROR_ROOT=https://huggingface.co
# 给 huggingface-cli 用，却把本脚本的默认也覆盖掉导致直连超时）。
# 强制指定根地址（官方或其它镜像）请只用下面这个变量：
#   ZETA_HF_MIRROR_ROOT=https://huggingface.co bash download_workload.sh
set -euo pipefail
cd "$(dirname "$0")"

HF_BASE="${ZETA_HF_MIRROR_ROOT:-https://hf-mirror.com}"
HF_BASE="${HF_BASE%/}"

OUT="expert-load.json"
URL="${HF_BASE}/datasets/abmfy/eplb-openevolve/resolve/main/expert-load.json"

echo "Downloading ${OUT} from ${HF_BASE} ..."
wget --timeout=120 --tries=5 -q --show-progress -O "${OUT}" "${URL}"
ls -la "${OUT}"
