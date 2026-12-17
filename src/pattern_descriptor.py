"""Outline-free, rotation-invariant description of WHERE failing dies sit on a wafer.

Polar grid on the normalised wafer (r in [0,1] per axis): 6 radial rings x 16 angular sectors; each cell
holds the share of its on-wafer dies that fail. Per ring we keep the angular mean and the magnitudes of the
first 4 angular Fourier harmonics (rotation changes only the phase, so magnitudes are rotation-invariant). Plus overall
density and clumping (neighbour lift). 6 x 5 + 2 = 32 dims. The wafer outline itself is not an input."""
import numpy as np
import torch, torch.nn.functional as F

NR, NA = 6, 16
_Y, _X = np.mgrid[:32, :32]
K8 = torch.ones(1, 1, 3, 3); K8[0, 0, 1, 1] = 0


def describe(maps_u8):
    a = np.asarray(maps_u8); B = len(a); out = np.zeros((B, NR * 5 + 2), np.float32)
    w = a > 0; f = a == 2
    ft = torch.from_numpy(f[:, None].astype(np.float32)); wt = torch.from_numpy(w[:, None].astype(np.float32))
    nbf = F.conv2d(ft, K8, padding=1); nbw = F.conv2d(wt, K8, padding=1)
    dens = f.sum((1, 2)) / np.maximum(w.sum((1, 2)), 1)
    lift = ((nbf / nbw.clamp(min=1)) * ft).sum((1, 2, 3)).numpy() / np.maximum(f.sum((1, 2)), 1) - dens
    for i in range(B):
        yy, xx = np.nonzero(w[i])
        if len(yy) == 0: continue
        cy, cx = yy.mean(), xx.mean(); ry, rx = max(np.abs(yy - cy).max(), .5), max(np.abs(xx - cx).max(), .5)
        dy, dx = (_Y - cy) / ry, (_X - cx) / rx
        rb = np.minimum((np.hypot(dy, dx) * NR).astype(int), NR - 1)
        ab = ((np.arctan2(dy, dx) + np.pi) / (2 * np.pi) * NA).astype(int) % NA
        cell = rb * NA + ab
        nw = np.bincount(cell[w[i]], minlength=NR * NA); nf = np.bincount(cell[f[i]], minlength=NR * NA)
        g = (nf / np.maximum(nw, 1)).reshape(NR, NA)
        spec = np.abs(np.fft.rfft(g, axis=1))[:, :5] / NA     # harmonic 0 = ring mean, 1..4 = angular structure
        out[i, :NR * 5] = spec.ravel()
    out[:, -2] = dens; out[:, -1] = lift
    return out
