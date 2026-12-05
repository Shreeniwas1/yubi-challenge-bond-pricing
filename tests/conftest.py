import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))

import os

from hypothesis import settings

# "demo" keeps the one-command container run well inside the 3-minute budget;
# the default profile (local / CI) runs the full example counts.
settings.register_profile("demo", max_examples=150)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))
