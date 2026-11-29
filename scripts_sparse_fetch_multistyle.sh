#!/usr/bin/env bash
# License-gated, bounded-download sparse checkout. Never fetch all upstream assets.
set -Eeuo pipefail
REPO="https://github.com/series-ai/jam-ready-assets.git"
REV="64f9ddc33d42353f9eee105e0a16ec48323f2d20"
DEST="${1:?destination directory required}"
shift
if [[ "$#" -eq 0 ]]; then echo 'Specify exact curated pack IDs' >&2; exit 2; fi
if ! git lfs version >/dev/null 2>&1; then echo 'git-lfs required' >&2; exit 2; fi
paths=()
for pack in "$@"; do
    if [[ ! "$pack" =~ ^[a-z0-9-]+$ ]]; then echo 'Invalid pack id' >&2; exit 2; fi
    paths+=("$pack")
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
# Budget at most 65 PNG objects and 15 MiB per pack, not every source byte.
selector="$(dirname "$0")/scripts_select_lfs.py"
python "$selector" --checkout "$DEST" --per-pack "${PIXELAGI_LFS_FILES_PER_PACK:-65}" --mib-per-pack "${PIXELAGI_LFS_MIB_PER_PACK:-15}" "$@" > "$DEST/selected-lfs-batches.txt"
while IFS= read -r group; do
    [[ -n "$group" ]] || continue
    git -C "$DEST" lfs pull --include="$group" --exclude='*.wav,*.ogg,*.mp3,*.zip,*.7z,*.psd,*.aseprite,*.ase,*.webp' 2>&1
 done < "$DEST/selected-lfs-batches.txt"
printf 'Pinned, bounded CC0 candidate checkout: %s; %s packs\n' "$actual" "$#"
