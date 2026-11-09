"""Pytest configuration: make the pure `pole_geometry` module importable.

`pole_geometry.py` lives in `scripts/` next to the ROS node, but the geometry
module has no ROS dependency, so the tests can import it directly on any machine.
"""

import os
import sys

_SCRIPTS = os.path.join(os.path.dirname(__file__), "..", "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)
