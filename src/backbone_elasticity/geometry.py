"""Four-Cα Frenet geometry; bends/pi, signed torsions in radians, distances in Å."""
from __future__ import annotations

import numpy as np


def ideal_helix():
    """Four Cα positions in Å: radius 2.3, rise 1.5, rotation 100 degrees."""
    i = np.arange(4, dtype=float)
    return np.column_stack((2.3*np.cos(np.deg2rad(100)*i),
                            2.3*np.sin(np.deg2rad(100)*i), 1.5*i))


def proper_rmsd(coords):
    """RMSD in Å after translation and proper rotation (reflections excluded)."""
    coords = np.asarray(coords, dtype=float)
    if coords.shape[-2:] != (4, 3):
        raise ValueError('Expected [..., 4, 3] coordinates in Angstrom')
    template = ideal_helix()
    xc = coords - coords.mean(axis=-2, keepdims=True)
    yc = template - template.mean(axis=0)
    finite = np.isfinite(xc).all(axis=(-2, -1))
    safe = np.where(finite[..., None, None], xc, 0.)
    cov = np.swapaxes(safe, -1, -2) @ yc
    u, _, vh = np.linalg.svd(cov)
    correction = np.ones(u.shape[:-2] + (3,))
    correction[..., -1] = np.where(np.linalg.det(u @ vh) < 0, -1., 1.)
    rot = (u*correction[..., None, :]) @ vh
    error = safe @ rot - yc
    rmsd = np.sqrt(np.sum(error*error, axis=(-2, -1))/4)
    return np.where(finite, rmsd, np.nan)


def four_coordinates(lengths, x_left, x_right, tau):
    """Build [...,4,3] coordinates using Å lengths and the signed Frenet convention.

    All leading dimensions broadcast. For N rows and Q torsions use
    lengths[:,None,:], x_left[:,None], x_right[:,None], tau[None,:].
    """
    lengths = np.asarray(lengths, dtype=float)
    if lengths.ndim < 1 or lengths.shape[-1] != 3:
        raise ValueError('Expected [..., 3] bond lengths in Angstrom')
    x, xp, tau, _ = np.broadcast_arrays(
        np.asarray(x_left, float), np.asarray(x_right, float),
        np.asarray(tau, float), lengths[..., 0])
    length = np.broadcast_to(lengths, x.shape + (3,))
    k, kp = np.pi*x, np.pi*xp
    c, s = np.cos(k), np.sin(k)
    cp, sp = np.cos(kp), np.sin(kp)
    t1 = np.stack((c, s, np.zeros_like(c)), axis=-1)
    n1 = np.stack((-s, c, np.zeros_like(c)), axis=-1)
    b1 = np.zeros_like(t1)
    b1[..., 2] = 1.
    normal = np.cos(tau)[..., None]*n1 + np.sin(tau)[..., None]*b1
    t2 = cp[..., None]*t1 + sp[..., None]*normal
    coords = np.zeros(x.shape + (4, 3))
    coords[..., 1, 0] = length[..., 0]
    coords[..., 2, :] = coords[..., 1, :] + length[..., 1, None]*t1
    coords[..., 3, :] = coords[..., 2, :] + length[..., 2, None]*t2
    return coords


def helix_mask(lengths, x_left, x_right, tau):
    """Broadcastable proper-four-Cα RMSD <=0.5 Å at fixed lengths and bends.

    This is the geometric event alone; apply observe()['valid'] separately
    when integrating predictions for observed windows.
    """
    lengths = np.asarray(lengths, dtype=float)
    if lengths.ndim < 1 or lengths.shape[-1] != 3:
        raise ValueError('Expected [..., 3] bond lengths in Angstrom')
    x, y, t, _ = np.broadcast_arrays(np.asarray(x_left, float),
        np.asarray(x_right, float), np.asarray(tau, float), lengths[..., 0])
    size = np.broadcast_to(lengths, x.shape+(3,))
    mask = np.empty(x.size, dtype=bool)
    for start in range(0, x.size, 4096):
        stop = min(start+4096, x.size)
        points = four_coordinates(size.flat[3*start:3*stop].reshape(-1, 3),
            x.flat[start:stop], y.flat[start:stop], t.flat[start:stop])
        mask[start:stop] = proper_rmsd(points) <= .5
    return mask.reshape(x.shape)


def observe(ca, *, units='nm', device='cpu'):
    """Observe [frames,residues,3] Cα chains (at least four residues).

    Returns [frames,residues-3] x_left/x_right (turn/pi), tau (radians),
    valid, h, rmsd (Å), and lengths [...,3] (Å). Valid windows have each
    length strictly between 2.5 and 4.5 Å and bends in (1e-6,pi-1e-6).
    Input chains must already be continuous across periodic boundaries.
    """
    if str(device) != 'cpu':
        raise ValueError('Geometry uses the NumPy CPU backend; use device="cpu"')
    unit = str(units).lower()
    if unit not in ('nm', 'angstrom', 'angstroms', 'a', 'å'):
        raise ValueError('units must be nm or angstrom')
    points = np.asarray(ca, dtype=np.float64)
    if points.ndim != 3 or points.shape[1] < 4 or points.shape[2] != 3:
        raise ValueError('Expected [frames, residues>=4, 3] C-alpha coordinates')
    if unit == 'nm':
        points = points*10.
    delta = np.diff(points, axis=1)
    distances = np.linalg.norm(delta, axis=-1)
    with np.errstate(invalid='ignore', divide='ignore'):
        t = delta/np.maximum(distances[..., None], 1e-300)
        cross = np.cross(t[:, :-1], t[:, 1:])
        sine = np.linalg.norm(cross, axis=-1)
        cosine = np.sum(t[:, :-1]*t[:, 1:], axis=-1)
        bend = np.arctan2(sine, cosine)
        normals = cross/np.maximum(sine[..., None], 1e-300)
        signed = np.sum(np.cross(normals[:, :-1], normals[:, 1:])*t[:, 1:-1], axis=-1)
        tau = np.arctan2(signed, np.sum(normals[:, :-1]*normals[:, 1:], axis=-1))
    lengths = np.stack((distances[:, :-2], distances[:, 1:-1], distances[:, 2:]), axis=-1)
    valid = (np.all((lengths > 2.5) & (lengths < 4.5), axis=-1)
             & (bend[:, :-1] > 1e-6) & (bend[:, :-1] < np.pi-1e-6)
             & (bend[:, 1:] > 1e-6) & (bend[:, 1:] < np.pi-1e-6)
             & np.isfinite(tau))
    windows = np.stack((points[:, :-3], points[:, 1:-2], points[:, 2:-1], points[:, 3:]), axis=-2)
    rmsd = proper_rmsd(windows)
    return dict(x_left=bend[:, :-1]/np.pi, x_right=bend[:, 1:]/np.pi,
                tau=tau, valid=valid, h=(rmsd <= .5) & valid,
                rmsd=rmsd, lengths=lengths)
