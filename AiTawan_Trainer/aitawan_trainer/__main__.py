import sys

from aitawan_trainer.cli import main

if __name__ == "__main__":   # guard needed: DataLoader workers on Windows re-import the main module
    sys.exit(main())
