#!/usr/bin/env bash
set -euo pipefail

entry=${1:?}
name=x2-xlq-dev
container_id=$(podman inspect --format '{{.Id}}' "$name")
owner=$(podman inspect --format '{{index .Config.Labels "dev.owner"}}' "$name")
[[ "$owner" == xlq ]] || { echo 'xlq 容器归属校验失败。' >&2; exit 1; }

if [[ "$entry" == --dataset ]]; then
    [[ "$#" == 2 && "$2" == list ]] ||
        [[ "$#" == 3 && "$2" == batch && "${#3}" -le 12000 && "$3" =~ ^[A-Za-z0-9+/=]+$ ]] ||
        [[ "$#" == 4 && "$2" =~ ^(inspect|preflight|export|delete)$ &&
           "$3" =~ ^[0-9]{8}-[0-9]{6}-[0-9a-f]{8}$ &&
           "$4" =~ ^teleop_log_[0-9]{8}_[0-9]{6}_[0-9]{1,8}\.pkl$ ]]
elif [[ "$entry" == --reset || "$entry" == --stand || "$entry" == --prepare-stand ]]; then
    [[ "$#" == 2 && "$2" =~ ^[a-zA-Z0-9._-]{1,80}$ ]]
else
    [[ "$#" == 2 && "$entry" =~ ^[a-zA-Z0-9._-]{1,80}$ && "$2" =~ ^[A-Za-z0-9+/=]{1,2048}$ ]]
fi

# A working tunnel alone does not prove ownership of the remote listener.
listeners=$(ss -H -ltnp 'sport = :8765')
if [[ -z "$listeners" ]]; then
    echo '机载 8765 面板未启动。' >&2
    exit 1
fi
while IFS= read -r listener; do
    if [[ ! "$listener" =~ pid=([0-9]+), ]] ||
        ! grep -Fq "libpod-$container_id.scope/" "/proc/${BASH_REMATCH[1]}/cgroup"; then
        echo '机载 8765 的监听进程不属于 x2-xlq-dev，遥操未启动。' >&2
        exit 1
    fi
done <<< "$listeners"

# File-only dataset jobs keep their original affinity; XR control uses separate cores.
cpus=4,5
if [[ "$entry" == --dataset ]]; then cpus=0,1; fi
exec podman exec -i "$name" taskset -c "$cpus" bash -c '
    set -e
    source /workspace/container/x2-teleop-env.sh
    cd /workspace/projects/XRoboToolkit-Teleop-Sample-Python
    exec python -u /workspace/container/x2-workbench-teleop.py "$@"
' teleop "$@"
