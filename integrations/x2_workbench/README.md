# X2 Workbench Teleoperation Integration

This directory contains the robot-side teleoperation code used by the [X2 Robot Workbench](https://github.com/qunqunya1/x2-robot-workbench). The Windows application, its dataset player, and the robot dashboard are available in that repository. The integration calls this repository's native `scripts/hardware/teleop_x2_upper_body_hardware.py`.

## Modes and features

- Direct ROS 2 arm control publishes to `/aima/hal/joint/arm/command`. Factory balance mode publishes to `/mc/upper_body_command` only after the factory controller confirms upper-body split control.
- In factory balance mode, optional Pico walking switches to the factory locomotion mode. The workbench waits for the base to settle before handing control back to the arms. The left-hand Y button recalls the selected dual-arm preset. New presets save the commanded joint targets alongside measured angles for the arrival check.
- Teleoperation can record head and wrist cameras with joint actions and observations. The workbench can inspect saved clips and export individual clips or sessions as LeRobot v3 datasets.

## Deployment with the workbench

Use the workbench's [onboard deployment instructions](https://github.com/qunqunya1/x2-robot-workbench/blob/main/real_robot/desktop_app/README.md#x2-%E9%81%A5%E6%93%8D) for the existing `x2-xlq-dev` environment. The integration uses the workbench's ROS 2 Humble environment, AIMDK messages, Placo, and the ARM64 XRoboToolkit SDK in the container. The SSH launcher sources `/workspace/container/x2-teleop-env.sh`, then changes into the Pico teleoperation repository checkout under `/workspace/projects/`.

The SSH launcher is `teleop_ssh.sh`. It checks the container and the robot's dashboard listener on port 8765. In the container, install `teleop_runtime.py` as `/workspace/container/x2-workbench-teleop.py` with `teleop_features.py` and `teleop_balance.py` beside it. The runtime uses `x2-teleop-pc-service.sh` from that same directory to start the separately installed PC Service when needed.

The robot dashboard must expose the publisher interlock. `teleop_interlock.py` implements the dashboard side of the lock. `prepare_teleop_panel.py` generates a candidate from a matching dashboard source for review before deployment. The supervisor coordinates publisher ownership and keeps the lock through ROS publisher cleanup.

## Offline tests

Run from the repository root with Python 3.10 or newer. The tests simulate the controller, tracking inputs, and the ROS graph.

```bash
python -m unittest discover -s integrations/x2_workbench -p 'test_teleop_*.py'
```
