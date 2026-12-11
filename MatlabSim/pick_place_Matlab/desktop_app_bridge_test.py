from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path


LOCAL_DIR = Path(__file__).resolve().parent
PROJECT_DIR = LOCAL_DIR.parents[1]


class DesktopAppBridgeTests(unittest.TestCase):
    def test_local_desktop_app_uses_local_pick_place_bridge(self) -> None:
        script = f"""
import runpy, sys
from pathlib import Path
app = runpy.run_path({str(LOCAL_DIR / 'Dum-E.py')!r}, run_name='local_app_test')
pick_gui = app['pick_gui']
bridge = sys.modules[pick_gui.publish_message.__module__]
assert Path(pick_gui.__file__).resolve() == Path(
    {str(LOCAL_DIR / 'pick_place_demo' / 'pick_place_gui.py')!r}
).resolve()
assert Path(bridge.__file__).resolve() == Path(
    {str(LOCAL_DIR / 'bridge_protocol.py')!r}
).resolve()
"""
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=PROJECT_DIR,
            capture_output=True,
            check=False,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
