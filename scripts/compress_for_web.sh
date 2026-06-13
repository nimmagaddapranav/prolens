#!/bin/bash
# compress_for_web.sh — Compress a video for browser playback.
#
# Usage:
#   ./scripts/compress_for_web.sh input.mp4
#   ./scripts/compress_for_web.sh input.mp4 output_web.mp4
#
# Flags applied:
#   scale=960:-2     half-width (960px), aspect-correct height
#   crf 28           good quality for debug viewing, much smaller file
#   preset fast      fast encode (vs slow/medium — negligible quality diff for debug)
#   movflags +faststart  browser starts playing before full download
#   -an              strip audio (debug videos need none)

set -e

INPUT="$1"
OUTPUT="${2:-${INPUT%.*}_web.mp4}"

if [[ -z "$INPUT" ]]; then
  echo "Usage: $0 input.mp4 [output_web.mp4]"
  exit 1
fi

if [[ ! -f "$INPUT" ]]; then
  echo "Error: input file not found: $INPUT"
  exit 1
fi

ffmpeg -y -i "$INPUT" \
  -vf "scale=960:-2" \
  -c:v libx264 -crf 28 -preset fast \
  -movflags +faststart \
  -an \
  "$OUTPUT"

IN_SIZE=$(du -h "$INPUT" | cut -f1)
OUT_SIZE=$(du -h "$OUTPUT" | cut -f1)
echo "Compressed: $IN_SIZE → $OUT_SIZE  ($INPUT → $OUTPUT)"
