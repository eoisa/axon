"""Shape and scale contract shared by both LoRA writers."""

import numpy as np


def basis_rows(direction, width, *, ffn=False):
    rows = np.ascontiguousarray(np.atleast_2d(direction), dtype=np.float32)
    if rows.ndim == 3 and rows.shape[0] == 2:
        # A separate basis at the attention/SSM and feed-forward stages.
        rows = rows[int(ffn)]
    if (
        rows.ndim != 2
        or rows.shape[1] != width
        or not 1 <= len(rows) <= 16
        or not np.isfinite(rows).all()
    ):
        raise ValueError("Invalid projection vector or rank")
    return rows


def scales(directions, width, strength):
    ranks = {len(basis_rows(d, width, ffn=kind)) for d in directions.values() for kind in (False, True)}
    if len(ranks) != 1:
        raise ValueError("Provide nonempty layers of the same rank")
    rank = ranks.pop()
    value = np.asarray(strength, dtype=np.float32)
    if value.shape not in [(), (rank,)] or not np.isfinite(value).all() or (value < 0).any():
        raise ValueError("Provide a finite nonnegative strength for each direction")
    return np.broadcast_to(value, (rank,)).copy()
