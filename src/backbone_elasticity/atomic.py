"""Atomic API: backbone_plan, phi_psi, hydrogen_bonds, bend_match, material_angle.

Coordinates/distances are nm; angles radians. Occupancy: H--O < 0.25 nm and
N--H--O > 120 degrees, without periodic wrapping. Material moments describe the
projected CA-to-N orientation; torsion moments describe CA shape separately.
"""
from collections import defaultdict
import numpy as np

AA = set("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL HID HIE HIP HSD HSE HSP".split())


def backbone_plan(mapping, *, bonds=None):
    """Original atom identities preserve CHARMM cap mergers.

    Optional bonds are protein-index pairs from the actual topology. Otherwise
    use contiguous original peptide/cap connectivity and original N-bound H names.
    """
    atoms = sorted(mapping["atoms"], key=lambda a: a["protein_index"])
    if [a["protein_index"] for a in atoms] != list(range(len(atoms))):
        raise ValueError("Protein mapping must be contiguous and ordered")
    groups = defaultdict(list)
    for a in atoms:
        groups[a["original_residue_index"]].append(a)
    keys = sorted(groups)
    named = {k: {a["original_atom"]: a["protein_index"] for a in groups[k]} for k in keys}
    peptide = [k for k in keys if groups[k][0]["original_residue_name"] in AA]
    neighbors = defaultdict(set)
    if bonds is not None:
        for a, b in bonds:
            neighbors[int(a)].add(int(b)); neighbors[int(b)].add(int(a))
    else:
        for i, k in enumerate(keys):
            if "N" not in named[k]:
                continue
            n = named[k]["N"]
            for h in ("H", "H1", "H2", "H3", "HN", "HN1", "HN2", "HN3"):
                if h in named[k]:
                    neighbors[n].add(named[k][h])
            if i and "C" in named[keys[i-1]] and groups[keys[i-1]][0]["original_chain_id"] == groups[k][0]["original_chain_id"]:
                c = named[keys[i-1]]["C"]
                neighbors[n].add(c); neighbors[c].add(n)
    phi, psi, triples, unavailable = [], [], [], []
    for i, k in enumerate(peptide):
        names = named[k]
        n, ca, c = (names[x] for x in ("N", "CA", "C"))
        prev = [a for a in neighbors[n] if atoms[a]["original_residue_index"] != k and atoms[a]["original_atom"] == "C"]
        nxt = [a for a in neighbors[c] if atoms[a]["original_residue_index"] != k and atoms[a]["original_atom"] == "N"]
        if len(prev) > 1 or len(nxt) > 1:
            raise ValueError("Ambiguous peptide connectivity")
        phi.append([prev[0], n, ca, c] if prev else [-1]*4)
        psi.append([n, ca, c, nxt[0]] if nxt else [-1]*4)
        for separation in (-5, -4, -3, 3, 4, 5):
            j = i + separation
            if not 0 <= j < len(peptide):
                continue
            donor = named[peptide[j]]["N"]
            hs = sorted(a for a in neighbors[donor] if atoms[a]["element"] == "H")
            if not hs:
                unavailable.append(dict(acceptor_position=i+1, donor_position=j+1))
            for name in ("O", "OXT"):
                if name in names:
                    for h in hs:
                        triples.append(dict(acceptor_position=i+1, donor_position=j+1, separation=separation,
                                            acceptor_atom=names[name], donor_atom=donor, hydrogen_atom=h))
    ca = [named[k]["CA"] for k in peptide]
    if ca != mapping.get("ca_protein_indices", mapping.get("ca_indices")):
        raise ValueError("Backbone identities disagree with CA mapping")
    return dict(ca_indices=ca, material_n_indices=[named[k]["N"] for k in peptide[1:-2]],
                phi_atoms=phi, psi_atoms=psi, hbond_triples=triples, hbond_unavailable=unavailable)


def dihedrals(xyz_nm, indices):
    """Conventional signed atom dihedrals; absent/degenerate entries are NaN."""
    xyz = np.asarray(xyz_nm, dtype=float)
    indices = np.asarray(indices, dtype=int).reshape(-1, 4)
    result = np.full((len(xyz), len(indices)), np.nan)
    available = np.all(indices >= 0, axis=1)
    if not available.any():
        return result
    p = xyz[:, indices[available]]
    b0, b1, b2 = p[:, :, 0]-p[:, :, 1], p[:, :, 2]-p[:, :, 1], p[:, :, 3]-p[:, :, 2]
    norm = np.linalg.norm(b1, axis=-1, keepdims=True)
    axis = b1 / np.maximum(norm, 1e-15)
    v = b0-np.sum(b0*axis, axis=-1, keepdims=True)*axis
    w = b2-np.sum(b2*axis, axis=-1, keepdims=True)*axis
    angle = np.arctan2(np.sum(np.cross(axis, v)*w, axis=-1), np.sum(v*w, axis=-1))
    good = (norm[..., 0] > 1e-12) & (np.linalg.norm(v, axis=-1) > 1e-12) & (np.linalg.norm(w, axis=-1) > 1e-12)
    result[:, available] = np.where(good, angle, np.nan)
    return result


def phi_psi(xyz_nm, plan):
    return {n+"_rad": dihedrals(xyz_nm, plan[n+"_atoms"]) for n in ("phi", "psi")}


def hydrogen_bonds(xyz_nm, plan):
    xyz = np.asarray(xyz_nm, dtype=float)
    triples = np.asarray([[b["donor_atom"], b["hydrogen_atom"], b["acceptor_atom"]]
                          for b in plan["hbond_triples"]], dtype=int).reshape(-1, 3)
    p = xyz[:, triples]
    nh, oh = p[:, :, 0]-p[:, :, 1], p[:, :, 2]-p[:, :, 1]
    no, ho = np.linalg.norm(p[:, :, 0]-p[:, :, 2], axis=-1), np.linalg.norm(oh, axis=-1)
    denominator = np.linalg.norm(nh, axis=-1)*ho
    angle = np.arccos(np.clip(np.sum(nh*oh, axis=-1)/np.maximum(denominator, 1e-30), -1, 1))
    valid = np.isfinite(no) & np.isfinite(ho) & np.isfinite(angle) & (denominator > 1e-24)
    angle = np.where(valid, angle, np.nan)
    return dict(hb_no_nm=no, hb_ho_nm=ho, hb_nho_rad=angle, hb_valid=valid,
                hb_occ=valid & (ho < .25) & (angle > np.deg2rad(120)))


def hbond_occupancy(features, plan, *, weights=None):
    """A residue pair is occupied if any of its valid triples is occupied."""
    groups = defaultdict(list)
    for i, t in enumerate(plan["hbond_triples"]):
        groups[(t["acceptor_position"], t["donor_position"])].append(i)
    valid, occupied = features["hb_valid"], features["hb_occ"]
    weight = np.ones(len(valid)) if weights is None else np.asarray(weights, dtype=float)
    rows = []
    for (acceptor, donor), columns in sorted(groups.items()):
        keep = np.any(valid[:, columns], axis=1)
        hit = np.any(occupied[:, columns] & valid[:, columns], axis=1)
        total = float(weight[keep].sum())
        rows.append(dict(acceptor_position=acceptor, donor_position=donor, exposure=total,
                         occupancy=float(np.sum(weight*hit)/total) if total > 0 else None))
    return rows


def material_angle(xyz_nm, ca_indices, n_indices, *, valid=None):
    xyz = np.asarray(xyz_nm, dtype=float)
    points = xyz[:, ca_indices]
    bonds_ca = np.diff(points, axis=1)
    tangents = bonds_ca/np.maximum(np.linalg.norm(bonds_ca, axis=-1, keepdims=True), 1e-15)
    shared = tangents[:, 1:-1]
    binormal = np.cross(tangents[:, :-2], shared)
    bn = np.linalg.norm(binormal, axis=-1, keepdims=True)
    binormal /= np.maximum(bn, 1e-15)
    normal = np.cross(binormal, shared)
    material = xyz[:, n_indices]-points[:, 1:-2]
    projected = material-np.sum(material*shared, axis=-1, keepdims=True)*shared
    angle = np.arctan2(np.sum(projected*binormal, axis=-1), np.sum(projected*normal, axis=-1))
    good = (np.linalg.norm(projected, axis=-1) > 1e-12) & (bn[..., 0] > 1e-12)
    if valid is not None:
        good &= valid
    return np.where(good, angle, np.nan)


def material_moments(x_left, x_right, material_d_rad, *, weights=None):
    """Normalized [r,r2,r cos d,r sin d,r2 cos d,r2 sin d,cos d,sin d]."""
    r = np.asarray(x_left, dtype=float)*np.asarray(x_right, dtype=float)
    d = np.asarray(material_d_rad, dtype=float)
    weight = np.ones_like(r) if weights is None else np.broadcast_to(weights, r.shape)
    keep = np.isfinite(r) & np.isfinite(d) & np.isfinite(weight) & (weight > 0)
    if not keep.any():
        raise ValueError("No finite material observations with positive weight")
    r, d, weight = r[keep], d[keep], weight[keep]
    c, s = np.cos(d), np.sin(d)
    return np.average(np.column_stack((r, r*r, r*c, r*s, r*r*c, r*r*s, c, s)), axis=0, weights=weight)


def bend_match(x_left, x_right, tau, *, tolerance=.02):
    """Match negative cases to nearest nonnegative controls, with replacement.

    Max-norm distance uses the two bends divided by pi. Inputs describe one
    window in one system/forcefield pool. Returned original indices keep identity.
    """
    from scipy.spatial import cKDTree
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    points = np.column_stack((x_left, x_right)).astype(float)
    tau = np.asarray(tau)
    finite = np.isfinite(points).all(axis=1) & np.isfinite(tau)
    negative = np.flatnonzero(finite & (tau < 0))
    positive = np.flatnonzero(finite & (tau >= 0))
    if not len(negative) or not len(positive):
        return dict(case_index=np.empty(0, dtype=int), control_index=np.empty(0, dtype=int),
                    distance=np.empty(0), control_reuse_weight=np.empty(0))
    distance, index = cKDTree(points[positive]).query(points[negative], p=np.inf,
                     distance_upper_bound=np.nextafter(tolerance, np.inf), workers=1)
    good = np.isfinite(distance) & (index < len(positive)) & (distance <= tolerance+1e-12)
    cases, controls = negative[good], positive[index[good]]
    unique, reuse = np.unique(controls, return_counts=True)
    counts = dict(zip(unique.tolist(), reuse.tolist()))
    return dict(case_index=cases, control_index=controls, distance=distance[good],
                control_reuse_weight=np.asarray([1./counts[int(i)] for i in controls]))


def describe_pair(case, control, kind, weights=None):
    valid = np.isfinite(case) & np.isfinite(control)
    if not valid.any():
        return dict(valid_pairs=0, case_mean=None, control_mean=None, difference=None)
    a, b = case[valid].astype(float), control[valid].astype(float)
    weight = np.ones(len(a)) if weights is None else weights[valid]
    weight = weight/weight.sum()
    if kind == 'angle':
        ca, sa = np.sum(weight*np.cos(a)), np.sum(weight*np.sin(a))
        cb, sb = np.sum(weight*np.cos(b)), np.sum(weight*np.sin(b))
        ma, mb = np.arctan2(sa, ca), np.arctan2(sb, cb)
        delta = np.arctan2(np.sin(a-b), np.cos(a-b))
        return dict(valid_pairs=int(valid.sum()), case_mean=float(ma), control_mean=float(mb),
                    difference=float(np.arctan2(np.sin(ma-mb), np.cos(ma-mb))),
                    case_R=float(np.hypot(ca, sa)), control_R=float(np.hypot(cb, sb)),
                    paired_difference_mean=float(np.arctan2(np.sum(weight*np.sin(delta)), np.sum(weight*np.cos(delta)))))
    return dict(valid_pairs=int(valid.sum()), case_mean=float(np.sum(weight*a)),
                control_mean=float(np.sum(weight*b)), difference=float(np.sum(weight*(a-b))))


def projection(moment):
    """Project r*cos(d) and r*sin(d) on span{1,r}, where r=x_left*x_right.

    Residual fraction is the remaining squared norm divided by E[r squared].
    The supplied eight moments are normalized over the same material samples.
    """
    r, r2, rc, rs, r2c, r2s, c, s = moment
    gram = np.array([[1., r], [r, r2]])
    inverse = np.linalg.pinv(gram, rcond=1e-12)
    a, b = np.array([rc, r2c]), np.array([rs, r2s])
    if r2 <= 0 or not np.isfinite(moment).all():
        raise ValueError("Material Gram diagnostic requires finite moments and positive E[r squared]")
    residual = float(r2-a @ inverse @ a-b @ inverse @ b)
    return dict(residual_fraction=float(np.clip(residual/r2, 0., 1.)),
                residual_norm_squared=residual, total_norm_squared=float(r2),
                material_mean_rad=float(np.arctan2(s, c)), material_R=float(np.hypot(c, s)),
                gram=gram.tolist(), raw_moments=list(moment))


material_projection = projection


def iter_atomic(source, *, data_root=None, start_ns=5.0, stop_ns=500.0, stride=1, bonds=None):
    """Stream atomic features with original frame, time and repeat identities.

    ``bonds`` optionally supplies actual protein connectivity. CA windows are
    evaluated by the shared geometry API; no elastic model is duplicated here.
    """
    from .trajectories import Trajectory
    from . import geometry
    trajectory = source if isinstance(source, Trajectory) else Trajectory(source, data_root=data_root)
    plan = backbone_plan(trajectory.mapping, bonds=bonds)
    for chunk in trajectory.iter_chunks(start_ns=start_ns, stop_ns=stop_ns, stride=stride):
        observed = geometry.observe(chunk.xyz_nm[:, plan["ca_indices"]], units="nm", device="cpu")
        valid = observed["valid"] if isinstance(observed, dict) else observed[3]
        features = phi_psi(chunk.xyz_nm, plan)
        features.update(hydrogen_bonds(chunk.xyz_nm, plan))
        features["material_d_rad"] = material_angle(chunk.xyz_nm, plan["ca_indices"], plan["material_n_indices"], valid=valid)
        features.update(time_ns=chunk.time_ns, frame_index=chunk.frame_index,
                        source_frame=chunk.source_frame, source_member=chunk.member,
                        exposure_ns=chunk.exposure_ns, trajectory=trajectory.identity, plan=plan)
        yield features
