#!/usr/bin/env bash
# 下載超解析度需要的 ncnn 預編譯檔與模型、AI 差分模型（建置前執行）
set -euo pipefail
NCNN_VER=20261020
cd "$(dirname "$0")/.."

NCNN_DIR=app/src/main/cpp/ncnn-android-vulkan
if [ ! -d "$NCNN_DIR/arm64-v8a" ]; then
  mkdir -p .cache
  [ -f .cache/ncnn.zip ] || curl -fsSL -o .cache/ncnn.zip \
    "https://github.com/Tencent/ncnn/releases/download/$NCNN_VER/ncnn-$NCNN_VER-android-vulkan.zip"
  rm -rf .cache/ncnn && unzip -q .cache/ncnn.zip -d .cache/ncnn
  abi=$(find .cache/ncnn -maxdepth 3 -type d -name arm64-v8a | head -1)
  rm -rf "$NCNN_DIR" && mv "$(dirname "$abi")" "$NCNN_DIR"
fi
ls "$NCNN_DIR/arm64-v8a/lib/cmake/ncnn"

M=app/src/main/assets/models
mkdir -p "$M/realcugan" "$M/waifu2x" "$M/lpips"
grep -v '^#' scripts/models.sha256 | while read -r sum file; do
  case "$file" in
    realcugan/*) url="https://raw.githubusercontent.com/nihui/realcugan-ncnn-vulkan/master/models/models-se/${file#realcugan/}" ;;
    lpips/*)     url="https://huggingface.co/deepghs/imgutils-models/resolve/main/$file" ;;
    waifu2x/*)   url="https://raw.githubusercontent.com/nihui/waifu2x-ncnn-vulkan/master/models/models-cunet/${file#waifu2x/}" ;;
  esac
  [ -f "$M/$file" ] || curl -fsSL -o "$M/$file" "$url"
done
(cd "$M" && grep -v '^#' ../../../../../scripts/models.sha256 | sha256sum -c --quiet)
echo "native deps ready"
