#!/usr/bin/env bash
# Stream ASVspoof 5 (Zenodo 14498691, open access) straight into tar: no archive is kept on disk.
# md5 is computed on the stream and checked against Zenodo's checksum. Resumable: finished parts are skipped.
# Run in tmux:  tmux new -d -s asv5 "bash scripts/download_asvspoof5.sh 2>&1 | tee -a $PROJECT_ROOT/logs/$(date +%F)_asvspoof5.log"
set -uo pipefail
source "$(dirname "$0")/vg_env.sh"
REC=14498691
OUT="$PROJECT_ROOT/data/raw/asvspoof5"; DONE="$OUT/.done"; mkdir -p "$OUT" "$DONE"
META="$OUT/zenodo_files.json"
curl -sf "https://zenodo.org/api/records/$REC" -o "$META" || { echo "cannot fetch record"; exit 1; }

python3 - "$META" > "$OUT/files.tsv" <<'EOF'
import json, sys
for f in json.load(open(sys.argv[1]))["files"]:
    url = f["links"]["self"]
    if f["key"].startswith("flac_"):  # Zenodo is ~13 KB/s here; fetch identical tars from HF, md5 still checked against Zenodo
        url = "https://huggingface.co/datasets/jungjee/asvspoof5/resolve/main/" + f["key"]
    print(f["key"], f["checksum"].split(":")[1], f["size"], url, sep="\t")
EOF

fail=0
while IFS=$'\t' read -r key md5 size url; do
  [ -f "$DONE/$key" ] && { echo "[skip] $key"; continue; }
  need=$(( size / 1000000000 + 5 ))
  free=$(df -BG --output=avail "$OUT" | tail -1 | tr -dc 0-9)
  if [ "$free" -lt $(( need + VG_MIN_FREE_GB )) ]; then echo "[abort] disk free ${free}G < needed ${need}G + reserve"; exit 1; fi
  echo "[get] $key ($(( size / 1000000 )) MB)  disk free ${free}G"
  case "$key" in
    *.tar|*.tar.gz)
      flag=""; [[ "$key" == *.gz ]] && flag="z"
      # tar's exit status is recorded in a file because a process substitution cannot return it
      bad="$OUT/.tarfail"; rm -f "$bad"
      got=$(curl -sfL "$url" | tee >(tar -x${flag}f - -C "$OUT" || touch "$bad") | md5sum | cut -d' ' -f1)
      [ -e "$bad" ] && got="tar-failed" ;;
    *)
      curl -sfL --retry 5 "$url" -o "$OUT/$key"; got=$(md5sum "$OUT/$key" | cut -d' ' -f1) ;;
  esac
  if [ "$got" = "$md5" ]; then echo "$got" > "$DONE/$key"; echo "[ok] $key md5 $got"
  else echo "[FAIL] $key md5 got=$got want=$md5 (re-run to retry)"; fail=1; fi
done < "$OUT/files.tsv"
vg_space || true
[ $fail -eq 0 ] && echo "[asvspoof5] ALL DONE" || echo "[asvspoof5] FINISHED WITH FAILURES"
