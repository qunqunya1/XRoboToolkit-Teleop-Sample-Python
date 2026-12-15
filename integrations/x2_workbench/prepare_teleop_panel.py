"""Generate a guarded copy of either X2 dashboard version before deployment."""
import argparse
from pathlib import Path


def integrate(source):
    edits = (
        ("from .damping_stop import ", "from .teleop_interlock import PUBLISHER_BUSY, teleop_has_control\nfrom .damping_stop import "),
        ("def __init__(self, instance_id, control_available):",
         "def __init__(self, instance_id, control_available, publisher_guard=None):"),
        ("        self.publishers_enabled = control_available\n",
         "        self.publisher_guard = publisher_guard\n"
         "        self.publishers_enabled = control_available and not self.publisher_reserved()\n"),
        ("    def set_publishers_enabled(self, enabled):\n",
         "    def publisher_reserved(self):\n"
         "        return self.publisher_guard is not None and self.publisher_guard()\n\n"
         "    def check_publisher_enable(self, enabled):\n"
         "        if enabled and self.publisher_reserved():\n"
         "            raise ValueError(PUBLISHER_BUSY)\n\n"
         "    def set_publishers_enabled(self, enabled):\n"),
        ("                self.pending.clear()\n                self.pending.append(dict(message))\n                return\n",
         "                self.check_publisher_enable(enabled)\n"
         "                self.pending.clear()\n                self.pending.append(dict(message))\n                return\n"),
        ("            self.publishers_enabled = enabled\n",
         "            self.check_publisher_enable(enabled)\n            self.publishers_enabled = enabled\n"),
        ("groups=self.registered_publishers(), release_error=self.publisher_release_error),",
         "groups=self.registered_publishers(), release_error=self.publisher_release_error,\n"
         "                        teleop_interlock=self.store.publisher_guard is not None),"),
        ('    store = PanelStore(args.instance_id, args.mode != "observe")\n',
         '    store = PanelStore(args.instance_id, args.mode != "observe",\n'
         '                       teleop_has_control if args.backend == "robot" else None)\n'),
    )
    if "def publisher_reserved(self):" in source:
        raise ValueError("Dashboard already has the teleop guard.")
    for old, new in edits:
        if source.count(old) != 1:
            raise ValueError("Unexpected dashboard source near " + old.splitlines()[0])
        source = source.replace(old, new, 1)
    compile(source, "dashboard candidate", "exec")
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    if args.source.resolve() == args.candidate.resolve():
        parser.error("Use a separate path for the candidate.")
    output = integrate(args.source.read_text(encoding="utf-8"))
    with args.candidate.open("x", encoding="utf-8", newline="\n") as file:
        file.write(output)


if __name__ == "__main__":
    main()
