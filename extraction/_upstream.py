# Links the user's own clone of https://github.com/tech-srl/lstar_extraction (see README).
import sys
import time
from pathlib import Path

# Upstream uses time.clock, which was removed in Python 3.8.
if not hasattr(time, "clock"):
    time.clock = time.perf_counter

# Upstream modules import each other by bare name (e.g. `import Lstar`).
sys.path.append(str(Path(__file__).resolve().parent.parent / "lstar_extraction"))
