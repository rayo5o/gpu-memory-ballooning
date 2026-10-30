#!/bin/bash
# 在新目錄裝出跟共用環境相同版本的 Python 套件（Python 3.12.15、uv 0.13.3、env/requirements.lock）。
# 共用環境是 /work/ray/vt-final，這支腳本預設不改它。模型權重不在這裡下載，實驗沿用 HF_HOME=/work/ray/hf。
#
# 用法：
#   bash env/install.sh /work/$USER/vt-final-new
#
# 裝完：
#   source <目錄>/venv/bin/activate
set -euo pipefail

UV_VERSION=0.13.3
PY_VERSION=3.12.15

if [[ $# -ne 1 ]]; then
  echo "用法：bash env/install.sh <新目錄>" >&2
  echo "例如：bash env/install.sh /work/\$USER/vt-final-new" >&2
  exit 2
fi

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
LOCK="$SCRIPT_DIR/requirements.lock"
if [[ ! -f "$LOCK" ]]; then
  echo "找不到套件清單 $LOCK" >&2
  exit 2
fi

mkdir -p "$1"
TARGET=$(cd "$1" && pwd)
REPO_ROOT=$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel 2>/dev/null || true)

if [[ -n "$REPO_ROOT" ]]; then
  case "$TARGET" in
    "$REPO_ROOT"|"$REPO_ROOT"/*)
      echo "不要把環境裝進 repo：$TARGET" >&2
      exit 2
      ;;
  esac
fi

if [[ "$TARGET" == "/work/ray/vt-final" && "${INSTALL_SHARED:-}" != 1 ]]; then
  echo "這會改到全隊共用的 /work/ray/vt-final。測試請換一個新目錄。" >&2
  echo "確定要更新共用環境時，才加 INSTALL_SHARED=1。" >&2
  exit 2
fi

export UV_CACHE_DIR="$TARGET/.uv-cache"
export UV_PYTHON_INSTALL_DIR="$TARGET/python"
export UV_HTTP_TIMEOUT=300
mkdir -p "$UV_CACHE_DIR" "$TARGET/uv-bin"

UV="$TARGET/uv-bin/uv"
if [[ ! -x "$UV" ]] || ! "$UV" --version | grep -q " $UV_VERSION"; then
  echo "安裝 uv $UV_VERSION 到 $TARGET/uv-bin"
  curl -LsSf "https://astral.sh/uv/${UV_VERSION}/install.sh" | env \
    UV_INSTALL_DIR="$TARGET/uv-bin" \
    UV_NO_MODIFY_PATH=1 \
    sh
fi
if [[ ! -x "$UV" ]]; then
  echo "uv 沒有出現在 $UV" >&2
  exit 1
fi

echo "安裝 Python $PY_VERSION"
"$UV" python install "$PY_VERSION"
PY=$("$UV" python find "$PY_VERSION")
echo "Python 在 $PY"

if [[ ! -x "$TARGET/venv/bin/python" ]]; then
  echo "建立 venv"
  "$UV" venv -p "$PY" "$TARGET/venv"
fi

KVC_SPEC=$(grep '^kvcached==' "$LOCK")
if [[ -z "$KVC_SPEC" ]]; then
  echo "套件清單裡沒有 kvcached" >&2
  exit 1
fi
REQ_NO_KVC=$(mktemp)
grep -v '^kvcached==' "$LOCK" > "$REQ_NO_KVC"

echo "先安裝鎖定清單裡的套件（不含 kvcached）。PyPI 大約 1 MB/s，這步通常要一到兩小時。"
"$UV" pip install --python "$TARGET/venv/bin/python" -r "$REQ_NO_KVC"
rm -f "$REQ_NO_KVC"

if [[ -x /usr/local/cuda/bin/nvcc ]]; then
  export CUDA_HOME=/usr/local/cuda
  export PATH="$CUDA_HOME/bin:$PATH"
fi
echo "再編譯 $KVC_SPEC（要用已經裝好的 torch 和 setuptools）"
"$UV" pip install --python "$TARGET/venv/bin/python" --no-build-isolation "$KVC_SPEC"

"$TARGET/venv/bin/python" -c 'import torch, vllm, kvcached; print("OK", torch.__version__, vllm.__version__)'
echo "INSTALL_DONE $TARGET"
echo "啟用方式：source $TARGET/venv/bin/activate"
