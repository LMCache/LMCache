# SPDX-License-Identifier: Apache-2.0
"""Make the standalone benchmark modules importable from a repository checkout."""

# Standard
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
