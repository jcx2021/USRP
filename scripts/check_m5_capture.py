"""Run the timestamped capture tests without opening a USRP device."""

from pathlib import Path
import sys
import unittest


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    suite = unittest.defaultTestLoader.discover(str(root / "tests"), pattern="test_m5_capture.py")
    if not suite.countTestCases():
        raise SystemExit("Missing tests/test_m5_capture.py")
    raise SystemExit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
