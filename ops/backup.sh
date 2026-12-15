#!/bin/sh
set -eu

LOCK=/var/lock/floorplan3d-maintenance.lock
DESTINATION=${FLOORPLAN_BACKUP_DESTINATION:-/var/backups/floorplan3d}
AGE_RECIPIENT=${FLOORPLAN_AGE_RECIPIENT:-}
umask 077

if [ -z "$AGE_RECIPIENT" ]; then
    echo "FLOORPLAN_AGE_RECIPIENT is required" >&2
    exit 2
fi

exec 9>"$LOCK"
flock -n 9 || { echo "maintenance lock is held" >&2; exit 75; }

BASE=$(dirname "$DESTINATION")
NAME=$(basename "$DESTINATION")
mkdir -p "$BASE"

find "$BASE" -maxdepth 1 -type d -name '.floorplan3d-backup.*' -exec rm -rf {} + 2>/dev/null || true
STAGING=$(mktemp -d "$BASE/.floorplan3d-backup.XXXXXX")

cleanup_plaintext()
{
    rm -rf "$STAGING"
}
trap cleanup_plaintext EXIT HUP INT TERM

docker run --rm \
    --user 10001:10001 \
    --mount type=volume,source=floorplan3d_jobs,target=/data \
    --mount type=bind,source="$STAGING",target=/backup \
    -e FP_ROOT=/data \
    floorplan3d-api \
    python -m backend.maintenance backup --destination /backup/snapshot

tar -C "$STAGING" -czf "$STAGING/snapshot.tar.gz" snapshot
rm -rf "$STAGING/snapshot"

CIPHERTEXT="$STAGING/$NAME.age"
age -r "$AGE_RECIPIENT" -o "$CIPHERTEXT" "$STAGING/snapshot.tar.gz"
rm -f "$STAGING/snapshot.tar.gz"

FINAL="$BASE/$NAME.age"
mv -f "$CIPHERTEXT" "$FINAL.tmp"
mv -f "$FINAL.tmp" "$FINAL"

cleanup_plaintext
trap - EXIT HUP INT TERM
