"""active_stem_names: the --split-guitar toggle swaps 'guitar' for
'lead_guitar'/'rhythm_guitar' in the set of names valid for --mute."""

from mixer.mix import active_stem_names
from separation.separate import STEM_NAMES


def test_split_guitar_off_keeps_original_stem_names():
    assert active_stem_names(split_guitar=False) == STEM_NAMES


def test_split_guitar_on_swaps_guitar_for_lead_and_rhythm():
    names = active_stem_names(split_guitar=True)

    assert "guitar" not in names
    assert "lead_guitar" in names
    assert "rhythm_guitar" in names
    for name in STEM_NAMES:
        if name != "guitar":
            assert name in names
