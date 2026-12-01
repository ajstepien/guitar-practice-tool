"""Best-effort lead/rhythm guitar split via mid/side stereo decomposition.

This is NOT true source separation -- no AI model does lead-vs-rhythm
guitar separation locally or for free (it's a musical-role distinction,
not a distinct timbre, so standard stem-separation models like Demucs
can't key on it). This is a stereo-position heuristic instead:

- "lead_guitar" = the mid (center) signal: content that's identical in
  both channels.
- "rhythm_guitar" = the side (difference) signal: content that differs
  between channels, reconstructed back out to stereo.

This works decently when a mix pans a double-tracked rhythm guitar hard
left/right and keeps a lead line centered -- a common convention in rock
and metal mixing. It produces a muddy or near-silent split on mono guitar
audio, or on mixes where both guitars sit at the same pan position.

The split is lossless: lead + rhythm always reconstructs the original
guitar stem exactly (mid+side = left, mid-side = right), so muting
nothing from both tracks together is equivalent to not splitting at all.
"""

import numpy as np


def split_lead_rhythm(guitar: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a (T, C) guitar stem into (lead, rhythm) tracks of the same shape.

    Mono input (C == 1) has no stereo position to decompose by -- returned
    as-is for `lead`, with `rhythm` all silence, since there's nothing to
    extract.
    """
    if guitar.ndim != 2:
        raise ValueError(f"Expected a (T, C) array, got shape {guitar.shape}.")

    if guitar.shape[1] < 2:
        return guitar.copy(), np.zeros_like(guitar)

    left = guitar[:, 0]
    right = guitar[:, 1]
    mid = (left + right) / 2.0
    side = (left - right) / 2.0

    lead = np.stack([mid, mid], axis=1).astype(np.float32)
    rhythm = np.stack([side, -side], axis=1).astype(np.float32)
    return lead, rhythm
