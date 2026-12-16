"""Headless reconstruction checks.

Images are built in memory. These tests do not open a window or download files.
"""

from baseline import checkBaseline
from characterization import checkCharacterization


def test_baseline_matches_recorded_results():
    assert checkBaseline()


def test_characterization_cases():
    assert checkCharacterization()
