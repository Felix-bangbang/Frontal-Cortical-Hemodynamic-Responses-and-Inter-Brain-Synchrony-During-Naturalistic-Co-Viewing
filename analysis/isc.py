"""Pairwise inter-subject correlation (ISC): Fisher z of the Pearson correlation between two
participants' signals, per channel, leaving out real partners and channels that failed SCI in either."""
import numpy as np


def pairwise_isc(data, good, partner):
    """Fisher z of the Pearson correlation for every pair of participants and channel.

    data: participants x channels x samples; good: participants x channels.
    Returns channels x participants x participants, NaN on the diagonal, for real partners and
    where a channel is missing in either participant.
    """
    n_people, n_chan, n_time = data.shape
    z = (data - data.mean(axis=2, keepdims=True)) / data.std(axis=2, keepdims=True)
    allowed = ~np.eye(n_people, dtype=bool)
    allowed[np.arange(n_people), partner] = False
    out = np.full((n_chan, n_people, n_people), np.nan)
    for k in range(n_chan):
        g = good[:, k]
        x = np.where(g[:, None], z[:, k, :], 0.0)                  # missing participants contribute 0
        r = x @ x.T / n_time
        valid = allowed & g[:, None] & g[None, :]
        out[k][valid] = np.arctanh(np.clip(r[valid], -0.999999, 0.999999))
    return out
