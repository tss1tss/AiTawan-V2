"""Start iCamera from the source folder:  python run_icamera.py [--port 5590]"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from icamera.app import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
