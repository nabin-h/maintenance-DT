"""Expose the common gamma-v3 simulator to the original entry points."""

import sys

from maintenance_dt import environment

sys.modules[__name__] = environment
