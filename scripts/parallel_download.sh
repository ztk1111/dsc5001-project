#!/usr/bin/env bash
# 并行分块下载器：服务器单连接限速 ~33KB/s 时，用 N 个 range 连接并行拉取。
# 用法: ./scripts/parallel_download.sh <url> <output> [connections] [chunk_mb]
# 说明: 分块落在 <output>.parts/ 下，中断后重新运行可续传（已完整的分块跳过），
#       全部到齐后拼接并校验总大小。依赖: curl / awk / stat。
set -u

URL="${1:?用法: parallel_download.sh <url> <output> [connections] [chunk_mb]}"
OUT="${2:?缺少输出路径}"
CONN="${3:-48}"
CHUNK_MB="${4:-64}"
UA="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"

TOTAL=$(curl -sIL -A "$UA" "$URL" | grep -i '^content-length' | tail -1 | tr -d '\r' | awk '{print $2}')
[ -z "$TOTAL" ] && { echo "错误: 无法获取文件大小"; exit 1; }
echo "目标: $URL"
echo "总大小: ${TOTAL} bytes；连接数: ${CONN}；块大小: ${CHUNK_MB}MB"

CHUNK=$((CHUNK_MB * 1024 * 1024))
N_CHUNKS=$(( (TOTAL + CHUNK - 1) / CHUNK ))
PARTS_DIR="${OUT}.parts"
JOBS_FILE="${PARTS_DIR}/jobs.txt"
mkdir -p "$PARTS_DIR"
echo "共 $N_CHUNKS 个分块，任务清单: $JOBS_FILE"

# 生成任务清单：idx start end（覆盖写入，幂等）
: > "$JOBS_FILE"
idx=0
while [ $((idx * CHUNK)) -lt "$TOTAL" ]; do
  start=$(( idx * CHUNK ))
  end=$(( start + CHUNK - 1 ))
  [ "$end" -ge "$TOTAL" ] && end=$(( TOTAL - 1 ))
  echo "$idx $start $end" >> "$JOBS_FILE"
  idx=$(( idx + 1 ))
done

download_one() {
  # 参数: idx start end（来自 jobs.txt 的一行）
  idx=$1; start=$2; end=$3
  f="$PARTS_DIR/$(printf '%06d' "$idx").part"
  want=$(( end - start + 1 ))
  have=$(stat -f%z "$f" 2>/dev/null || echo 0)
  [ "$have" -eq "$want" ] && return 0
  try=1
  while [ "$try" -le 5 ]; do
    curl -sL -A "$UA" -r "${start}-${end}" -o "$f.tmp" "$URL"
    have=$(stat -f%z "$f.tmp" 2>/dev/null || echo 0)
    if [ "$have" -eq "$want" ]; then
      mv "$f.tmp" "$f"
      return 0
    fi
    sleep $(( try * 2 ))
    try=$(( try + 1 ))
  done
  echo "分块 $idx 失败 (want=$want have=$have)" >&2
  return 1
}
export -f download_one
export PARTS_DIR URL UA

xargs -P "$CONN" -n 3 bash -c 'download_one "$@"' _ < "$JOBS_FILE"
FAIL=$?

echo "检查分块完整性..."
MISSING=0
while read -r idx start end; do
  f="$PARTS_DIR/$(printf '%06d' "$idx").part"
  want=$(( end - start + 1 ))
  have=$(stat -f%z "$f" 2>/dev/null || echo 0)
  if [ "$have" -ne "$want" ]; then
    echo "  分块 $idx 不完整 ($have/$want)"
    MISSING=$(( MISSING + 1 ))
  fi
done < "$JOBS_FILE"

if [ "$MISSING" -gt 0 ]; then
  echo "$MISSING 个分块缺失，重新运行本脚本可续传"
  exit 1
fi

echo "拼接分块..."
cat "$PARTS_DIR"/[0-9]*.part > "$OUT"
FINAL=$(stat -f%z "$OUT")
if [ "$FINAL" -eq "$TOTAL" ]; then
  echo "完成: $OUT ($FINAL bytes)"
  rm -rf "$PARTS_DIR"
else
  echo "错误: 拼接后大小不符 ($FINAL != $TOTAL)，保留 $PARTS_DIR"
  exit 1
fi
[ "$FAIL" -ne 0 ] && exit "$FAIL"
exit 0
