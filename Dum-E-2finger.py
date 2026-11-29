"""Launch the full Dum-E application with a symmetric two-finger gripper.

The shared app includes the Keyboard and Pick & place modes; this launcher only
supplies the two-finger robot configuration.  The pick-place sequence uses that
same config for IK, FK and grasp closure, so its collision checks and wrist roll
match the rendered two-finger gripper.
"""

import importlib.util
import sys
from pathlib import Path


def main() -> None:
    application_path = Path(__file__).with_name("Dum-E.py")
    spec = importlib.util.spec_from_file_location("dum_e_application", application_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load Dum-E application from {application_path}")

    application = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = application
    spec.loader.exec_module(application)
    # ``finger_count`` is a read-only compatibility alias on RobotConfig, so the
    # constructor must use the canonical field name.
    config = application.RobotConfig(gripper_fingers=2)
    application.main(config=config)


if __name__ == "__main__":
    main()
