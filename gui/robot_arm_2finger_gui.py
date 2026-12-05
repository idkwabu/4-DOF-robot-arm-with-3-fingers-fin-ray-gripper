"""Launch the kinematics GUI with a symmetric two-finger gripper."""

from __future__ import annotations

import sys
import tkinter as tk
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MOVEMENTS_DIR = REPO_ROOT / "movements"
for _path in (REPO_ROOT, MOVEMENTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import robot_arm as ra  # noqa: E402
from gui.robot_arm_gui import RobotArmApp  # noqa: E402


def main() -> None:
    root = tk.Tk()
    RobotArmApp(root, config=ra.RobotConfig(gripper_fingers=2))
    root.mainloop()


if __name__ == "__main__":
    main()
