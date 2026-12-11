#!/usr/bin/env bash
# Run on remote101. The PID printed here owns the isolated training container.
set -eu
cd /mnt/shared/yaokl/miles
run=/mnt/shared/yaokl/qwen38-sft
experiment=$run
mode=${1:-legacy}
usage() {
    echo "Usage: start.sh | start.sh new NAME [SHARED_JSONL_PATH] | start.sh resume NAME" >&2
    exit 2
}
if (( $# > 0 )); then
    [[ ${2:-} =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]] || usage
    case $mode in
        new)    (( $# <= 3 )) || usage ;;
        resume) (( $# == 2 )) || usage ;;
        *)      usage ;;
    esac
    experiment="$run/experiments/$2"
fi
mkdir -p "$run/logs" "$run/tensorboard"
exec 9>"$run/train.lock"
flock -n 9 || { echo "A training launcher already holds $run/train.lock" >&2; exit 1; }
if [[ $mode == new ]]; then
    if (( $# == 3 )) && ! [[ $3 == /mnt/shared/* && -f $3 && -r $3 && -s $3 ]]; then
        echo "Expected a readable JSONL file under /mnt/shared" >&2
        exit 2
    fi
    mkdir -p "$run/experiments"
    mkdir "$experiment"
    if (( $# == 3 )); then ln -s -- "$3" "$experiment/data.jsonl"; fi
elif [[ $mode == resume ]]; then
    tracker="$experiment/checkpoints/latest_checkpointed_iteration.txt"
    iteration=$(cat "$tracker" 2>/dev/null) || iteration=""
    if ! [[ $iteration =~ ^[0-9]+$ ]] || [[ ! -d "$experiment/checkpoints/$(printf 'iter_%07d' "$((10#$iteration))")" ]]; then
        echo "Missing training checkpoint in $experiment/checkpoints" >&2
        exit 1
    fi
fi
attempt=$(date +%Y%m%d-%H%M%S)
log="$run/logs/$attempt"
mkdir "$log"
printf '%s\n' "$experiment" > "$log/experiment"
nohup bash -c '
    numactl --interleave=all python3 experiments/qwen38_sft/container.py python3 -m experiments.qwen38_sft.train "${1##*/}" "$2" "$3"
    rc=$?
    echo "$rc" > "$1/exitcode"
    exit "$rc"
' bash "$log" "$experiment" "$mode" > "$log/train.log" 2>&1 < /dev/null &
echo "$!" > "$log/pid"
echo "$attempt PID $!"
