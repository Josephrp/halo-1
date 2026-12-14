"""HF Space entrypoint. The Space repo carries the competition/ package next to this file
(see competition/euskalquant/README.md, "Publish the Space")."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from competition.euskalquant.app import main

if __name__ == "__main__":
    main()
