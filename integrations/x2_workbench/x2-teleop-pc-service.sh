#!/usr/bin/env bash
set -euo pipefail

service_dir=/home/dev/.local/share/xrobotoolkit-pc-service/v1.0.0/extracted/opt/apps/roboticsservice
listeners=$(ss -H -ltn '( sport = :60061 or sport = :63901 )')
if [[ -n "$listeners" ]]; then
    printf 'XRoboToolkit requires TCP ports 60061 and 63901. Existing listeners:\n%s\n' "$listeners" >&2
    exit 1
fi

cd -- "$service_dir"
exec env LD_LIBRARY_PATH="$service_dir:$service_dir/lib:$service_dir/SDK/arm64" \
    QT_PLUGIN_PATH="$service_dir/plugins" taskset -c 6,7 ./RoboticsServiceProcess
