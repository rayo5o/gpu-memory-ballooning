#!/bin/bash
# 把 kvcached 上游 main 的某個 commit 編譯到獨立資料夾，不動共用 venv（AGENTS.md 第 5 節）。
# 用途：檢查 0.1.6 上的發現在 main 上是否仍成立（experiments/release-idle-main）。
#
# 用法：bash env/install-kvcached-main.sh <完整 commit>      裝到 /work/ray/kvc-main/<commit>
# 使用：export PYTHONPATH=/work/ray/kvc-main/<commit>:$PYTHONPATH，再照常 source 共用 venv。
#   共用 venv 裡 0.1.6 的 kvcached_autopatch.pth 會 import kvcached.integration.vllm.autopatch，
#   PYTHONPATH 排在 site-packages 前面，所以載入的是這份 main。兩版的 .pth 內容相同，才能這樣換。
# 用共用 venv 的 torch 和 setuptools 編譯（--no-build-isolation），只裝 kvcached 本身（--no-deps），
# 它的依賴 numpy、posix_ipc、wrapt 共用 venv 已經有。已經裝好就直接結束。
set -euo pipefail

SHA=${1:?用法：bash env/install-kvcached-main.sh <完整 commit>}
[[ "$SHA" =~ ^[0-9a-f]{40}$ ]] || { echo "請給 40 碼的完整 commit：$SHA" >&2; exit 1; }
DEST=/work/ray/kvc-main/$SHA
if [[ -f "$DEST/.done" ]]; then
  echo "已經裝好：$DEST"
  exit 0
fi

UV=$HOME/.local/bin/uv
export UV_CACHE_DIR=/work/ray/.uv-cache
export CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH
export MAX_JOBS=${MAX_JOBS:-8}  # 編譯用的 CPU 數，GPU4 是共用機器，不要全佔

TMP=$DEST.tmp
rm -rf "$TMP"
mkdir -p "$(dirname "$DEST")"
"$UV" pip install --python /work/ray/vt-final/venv/bin/python --no-build-isolation --no-deps \
  --target "$TMP" "kvcached @ git+https://github.com/ovg-project/kvcached@$SHA"
echo "$SHA" > "$TMP/KVCACHED_COMMIT"
mv "$TMP" "$DEST"
touch "$DEST/.done"

# 確認 import 到的是這份，而且編譯出來的 C++ 擴充載得起來
PYTHONPATH="$DEST" /work/ray/vt-final/venv/bin/python -c \
  'import kvcached, kvcached.vmm_ops as v; print("OK", kvcached.__file__)'
echo "INSTALL_DONE $DEST"
