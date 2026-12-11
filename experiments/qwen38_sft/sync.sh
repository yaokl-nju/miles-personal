#!/usr/bin/env bash
# On the local Mac: bash sync.sh <remote attempt ID> <local run directory>
set -eu
attempt=${1:?pass the attempt ID printed by start.sh}
dest=${2:?pass a local run directory}
remote=remote101:/mnt/shared/yaokl/qwen38-sft
mkdir -p "$dest/logs/$attempt" "$dest/tensorboard"
while true; do
    if rsync -rt "$remote/logs/$attempt/" "$dest/logs/$attempt/" &&
       rsync -rt "$remote/tensorboard/" "$dest/tensorboard/" &&
       test -s "$dest/logs/$attempt/exitcode"; then
        exit "$(cat "$dest/logs/$attempt/exitcode")"
    fi
    sleep 60
done
