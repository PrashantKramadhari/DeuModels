#!/usr/bin/env bash
# Keep a local copy of the cloud results up to date while the pipeline runs. Run this on YOUR PC.
#
#   usage:  cloud/brev/sync_loop.sh <ssh-host> [minutes-between-pulls, default 30]
#   e.g.    nohup cloud/brev/sync_loop.sh <instance-name> 30 > logs/sync_loop.log 2>&1 &
#
# Every N minutes it runs pull.sh (weights + logs into ../cloud_results/), so if the cloud machine dies you lose at
# most N minutes of results. It also pulls as soon as a stage finishes (it watches logs/train_all.log for a new
# DONE line), and stops by itself after the final pull once the pipeline has ended (ALL DONE or FAILED): then STOP
# the instance so it stops spending credits.
set -uo pipefail
HOST=${1:?usage: sync_loop.sh <ssh-host> [minutes]}
MIN=${2:-30}
DIR="$(cd "$(dirname "$0")" && pwd)"
last_pull=0 seen=""
while true; do
  status=$(ssh -o ConnectTimeout=20 -o BatchMode=yes "$HOST" 'grep -E "DONE|FAILED" ~/DeuModels/logs/train_all.log 2>/dev/null | tail -3' 2>/dev/null)
  rc=$?
  now=$(date +%s)
  if [ $rc -ne 0 ] && [ -z "$status" ]; then
    echo "[$(date '+%F %T')] cannot reach $HOST (instance stopped or network down?), retrying in 5 min"
    sleep 300; continue
  fi
  if [ "$status" != "$seen" ] || [ $((now - last_pull)) -ge $((MIN * 60)) ]; then
    [ "$status" != "$seen" ] && echo "[$(date '+%F %T')] progress: $(echo "$status" | tail -1)"
    bash "$DIR/pull.sh" "$HOST" && last_pull=$now
    seen=$status
  fi
  if echo "$status" | grep -qE "ALL DONE|FAILED"; then
    echo "[$(date '+%F %T')] pipeline ended: $(echo "$status" | tail -1)"
    echo "Final results are in ../cloud_results/. Stop the instance now:  brev stop $HOST"
    break
  fi
  sleep 120
done
