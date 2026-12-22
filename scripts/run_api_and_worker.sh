#!/usr/bin/env bash
# Runs the API and the worker in one container, for platforms that give each machine one disk
# (Fly.io, ADR-0031). They must see the same /app/data/files, and a Fly volume attaches to one
# machine, so one machine runs both. If either process stops, the other is stopped too and the
# script exits non-zero, so the platform restarts the whole machine instead of leaving an API
# whose uploads are never ingested. SIGTERM and SIGINT stop both: the worker finishes the job
# it is on first.
set -u

python -m ragops.worker &
worker_pid=$!
python -m ragops.api &
api_pid=$!

stop_both() {
  kill -TERM "$worker_pid" "$api_pid" 2>/dev/null
}
trap 'stop_both' TERM INT

# Returns when the first of the two exits.
wait -n
first_status=$?
stop_both
wait
# Exit non-zero even if the first one exited cleanly: neither should stop on its own.
if [ "$first_status" -eq 0 ]; then
  exit 1
fi
exit "$first_status"
