#!/usr/bin/env bash
# Narrow, pinned git+LFS checkout. Never download the full mixed-license library.
set -Eeuo pipefail
REPO="https://github.com/series-ai/jam-ready-assets.git"
REV="64f9ddc33d42353f9eee105e0a16ec48323f2d20"
DEST="${1:?destination directory required}"
shift
if [[ "$#" -eq 0 ]]; then echo 'Specify exact curated pack IDs' >&2; exit 2; fi
if ! command -v git-lfs >/dev/null && ! git lfs version >/dev/null 2>&1; then echo 'git-lfs required' >&2; exit 2; fi
paths=()
includes=()
for pack in "$@"; do
    if [[ ! "$pack" =~ ^[a-z0-9-]+$ ]]; then echo 'Invalid pack id' >&2; exit 2; fi
    paths+=("$pack")
    includes+=("$pack/2D/**")
done
mkdir -p "$DEST"
git -C "$DEST" init -q
git -C "$DEST" remote add origin "$REPO"
git -C "$DEST" sparse-checkout init --cone
git -C "$DEST" sparse-checkout set "${paths[@]}"
GIT_LFS_SKIP_SMUDGE=1 git -C "$DEST" fetch -q --depth 1 origin "$REV"
GIT_LFS_SKIP_SMUDGE=1 git -C "$DEST" checkout -q --detach FETCH_HEAD
actual="$(git -C "$DEST" rev-parse HEAD)"
if [[ "$actual" != "$REV" ]]; then echo 'Pinned-source revision mismatch' >&2; exit 2; fi
# Selected 2D assets only. RUN-license packs are never passed by our registry.
include_csv="$(IFS=,; echo "${includes[*]}")"
git -C "$DEST" lfs pull --include="$include_csv" --exclude='*.wav,*.ogg,*.mp3,*.zip,*.7z,*.psd,*.aseprite,*.ase,*.webp' 2>&1
printf 'Pinned CC0 candidate checkout: %s; %s packs\n' "$actual" "$#"
