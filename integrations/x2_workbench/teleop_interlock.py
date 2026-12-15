"""The x2-xlq-dev workbench holds this flock until its ROS worker has exited."""
from pathlib import Path

LOCK_PATH = Path("/workspace/logs/workbench-teleop.lock")
PUBLISHER_BUSY = "遥操持有发布权，停止遥操并等待退出后可恢复面板发布"


def teleop_has_control():
    import fcntl

    try:
        with LOCK_PATH.open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            return False
    except OSError:
        # A conflicting lock or inaccessible lock file cannot authorize publishing.
        return True
