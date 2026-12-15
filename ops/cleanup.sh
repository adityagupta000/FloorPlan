#!/bin/sh
set -eu

LOCK=/var/lock/floorplan3d-maintenance.lock
APPLY=""

if [ "${1:-}" = "--apply" ]; then
    APPLY="--apply"
elif [ -n "${1:-}" ]; then
    echo "usage: $0 [--apply]" >&2
    exit 2
fi

umask 077
exec 9>"$LOCK"
flock -n 9 || { echo "maintenance lock is held" >&2; exit 75; }

docker run --rm \
    --user 10001:10001 \
    --mount type=volume,source=floorplan3d_jobs,target=/data \
    -e FP_ROOT=/data \
    floorplan3d-api \
    python -m backend.maintenance cleanup $APPLY
