#!/usr/bin/env bash
# Download the small datasets into data/raw. No archive is kept. Resumable.
#   tar.gz: streamed into tar, md5 checked where OpenSLR publishes one.
#   zip:    downloaded, tested + extracted (CRC checks), then deleted.
set -uo pipefail
source "$(dirname "$0")/vg_env.sh"
RAW="$PROJECT_ROOT/data/raw"; DONE="$RAW/.done"; mkdir -p "$RAW" "$DONE"
SLR=https://openslr.trmal.net/resources                      # slow here; used for checksums only
HFD=https://huggingface.co/datasets                          # fast mirrors of the same files
LIBRI=$HFD/k2-fsa/LibriSpeech/resolve/main
fail=0

space_ok() {  # $1 = GB needed
  local free; free=$(df -BG --output=avail "$RAW" | tail -1 | tr -dc 0-9)
  echo "[space] disk free ${free}G (need $1G + reserve $VG_MIN_FREE_GB G)"
  [ "$free" -ge $(( $1 + VG_MIN_FREE_GB )) ]
}

targz() {  # url dest_subdir md5_or_empty need_gb
  local url=$1 dest="$RAW/$2" want=$3 key; key=$(basename "$1")
  [ -f "$DONE/$key" ] && { echo "[skip] $key"; return; }
  space_ok "$4" || { echo "[abort] space"; exit 1; }
  mkdir -p "$dest"; local bad="$dest/.tarfail"; rm -f "$bad"
  echo "[get] $key"
  local got; got=$(curl -sfL "$url" | tee >(tar -xzf - -C "$dest" || touch "$bad") | md5sum | cut -d' ' -f1)
  if [ -e "$bad" ] || { [ -n "$want" ] && [ "$got" != "$want" ]; }; then echo "[FAIL] $key md5=$got want=$want"; fail=1
  else echo "$got" > "$DONE/$key"; echo "[ok] $key md5 $got ${want:+(verified)}"; fi
}

zipx() {  # url dest_subdir need_gb
  local url=$1 dest="$RAW/$2" key; key=$(basename "$1")
  [ -f "$DONE/$key" ] && { echo "[skip] $key"; return; }
  space_ok "$3" || { echo "[abort] space"; exit 1; }
  mkdir -p "$dest"; echo "[get] $key"
  bash "$(dirname "${BASH_SOURCE[0]}")/fetch_ranged.sh" "$url" "$dest/$key" 6 || { echo "[FAIL] download $key"; fail=1; return; }
  if python3 -m zipfile -t "$dest/$key" >/dev/null && unzip -q -o "$dest/$key" -d "$dest"; then
    rm -f "$dest/$key"; touch "$DONE/$key"; echo "[ok] $key"
  else echo "[FAIL] extract $key"; fail=1; fi
}

md5of() { curl -sfL "$SLR/12/md5sum.txt" | awk -v f="$1" '$2==f{print $1}'; }

targz $LIBRI/dev-clean.tar.gz       librispeech "$(md5of dev-clean.tar.gz)"       1
targz $LIBRI/test-clean.tar.gz      librispeech "$(md5of test-clean.tar.gz)"      1
targz $LIBRI/train-clean-100.tar.gz librispeech "$(md5of train-clean-100.tar.gz)" 7
zipx  $HFD/EaseZh/rirs_noises/resolve/main/rirs_noises.zip rirs 4
targz $HFD/EaseZh/musan/resolve/main/musan.tar.gz musan "" 12
zipx  https://datashare.ed.ac.uk/download/DS_10283_3443.zip vctk 36
# VCTK container holds the corpus as a second zip
inner=$(find "$RAW/vctk" -maxdepth 2 -iname 'VCTK-Corpus*.zip' | head -1)
if [ -n "$inner" ]; then
  space_ok 12 || { echo "[abort] space"; exit 1; }
  if unzip -q -o "$inner" -d "$RAW/vctk/corpus"; then rm -f "$inner"; echo "[ok] VCTK inner zip"; else echo "[FAIL] VCTK inner"; fail=1; fi
fi
vg_space || true
[ $fail -eq 0 ] && echo "[data] ALL DONE" || echo "[data] FINISHED WITH FAILURES"
