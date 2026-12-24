#!/usr/bin/env bash
# Finish a download with several HTTP range requests (for servers that throttle each connection).
# Keeps any bytes already in <out>; resumable. Usage: fetch_ranged.sh <url> <out> [connections]
set -uo pipefail
url=$1 out=$2 n=${3:-6}
total=$(curl -sIL "$url" | tr -d '\r' | awk 'tolower($1)=="content-length:"{v=$2} END{print v}')
[ -n "$total" ] || { echo "[ranged] no content-length"; exit 1; }
touch "$out"
plan="$out.plan"   # byte offset where the ranged part starts; fixed across re-runs
[ -f "$plan" ] || stat -c %s "$out" > "$plan"
start=$(cat "$plan")
if [ "$(stat -c %s "$out")" -ge "$total" ]; then rm -f "$plan" "$out".part*; exit 0; fi
truncate -s "$start" "$out"      # drop a half-finished append from an earlier run
chunk=$(( (total - start + n - 1) / n ))
get() {  # index
  local i=$1 p="$out.part$1" a b have
  a=$(( start + i * chunk )); b=$(( a + chunk - 1 )); [ $b -ge $total ] && b=$(( total - 1 ))
  for _ in $(seq 20); do
    have=$(stat -c %s "$p" 2>/dev/null || echo 0)
    [ "$have" -ge $(( b - a + 1 )) ] && return 0
    curl -sf -r $(( a + have ))-$b "$url" >> "$p" || sleep 10
  done
  return 1
}
pids=(); for i in $(seq 0 $(( n - 1 ))); do get $i & pids+=($!); done
fail=0; for p in "${pids[@]}"; do wait $p || fail=1; done
[ $fail -eq 0 ] || { echo "[ranged] a segment failed; re-run to resume"; exit 1; }
for i in $(seq 0 $(( n - 1 ))); do cat "$out.part$i" >> "$out" && rm "$out.part$i"; done
[ "$(stat -c %s "$out")" -eq "$total" ] || { echo "[ranged] size mismatch"; exit 1; }
rm -f "$plan"
