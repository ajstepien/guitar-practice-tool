"""Lead/rhythm guitar split via mid/side decomposition (Phase 3)."""

import numpy as np

from guitar_split.split import split_lead_rhythm


def test_split_reconstructs_original_exactly():
    """lead + rhythm must always sum back to the original guitar stem --
    the split is a lossless linear decomposition, not lossy separation.
    """
    rng = np.random.default_rng(0)
    guitar = rng.uniform(-0.5, 0.5, size=(1000, 2)).astype(np.float32)

    lead, rhythm = split_lead_rhythm(guitar)

    assert lead.shape == guitar.shape
    assert rhythm.shape == guitar.shape
    np.testing.assert_allclose(lead + rhythm, guitar, atol=1e-6)


def test_centered_signal_lands_entirely_in_lead():
    """A signal identical in both channels (centered) has no side component,
    so it should end up entirely in `lead`, with `rhythm` ~ silent.
    """
    t = np.linspace(0, 1, 2000, dtype=np.float32)
    centered = np.sin(2 * np.pi * 220 * t).astype(np.float32)
    guitar = np.stack([centered, centered], axis=1)

    lead, rhythm = split_lead_rhythm(guitar)

    np.testing.assert_allclose(lead[:, 0], centered, atol=1e-6)
    np.testing.assert_allclose(lead[:, 1], centered, atol=1e-6)
    assert np.max(np.abs(rhythm)) < 1e-6


def test_hard_panned_opposite_signal_lands_entirely_in_rhythm():
    """A signal that's the exact inverse between channels (hard-panned,
    out-of-phase) has no mid component, so it should end up entirely in
    `rhythm`, with `lead` ~ silent.
    """
    t = np.linspace(0, 1, 2000, dtype=np.float32)
    x = np.sin(2 * np.pi * 220 * t).astype(np.float32)
    guitar = np.stack([x, -x], axis=1)

    lead, rhythm = split_lead_rhythm(guitar)

    assert np.max(np.abs(lead)) < 1e-6
    np.testing.assert_allclose(rhythm, guitar, atol=1e-6)


def test_mono_input_has_no_rhythm_to_extract():
    guitar = np.ones((500, 1), dtype=np.float32) * 0.3

    lead, rhythm = split_lead_rhythm(guitar)

    np.testing.assert_allclose(lead, guitar)
    assert np.max(np.abs(rhythm)) == 0.0
