"""Portable OpenMM worker; coordinates nm, time ps, energies kJ/mol.

Preserves the original physical protocol, ordered full-H inputs, transactional
chunk commits and native checkpoint/RNG restoration. Partial directories remain
uncredited; each report boundary is 10 ps and each production chunk at most 1 ns.
"""

import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
import platform as host_platform
import random
import re
import signal
import socket
import sys
import time
import traceback
import uuid

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "OPENMM_CPU_THREADS"):
    os.environ[_key] = "1"

import numpy as np

WALL_START, CPU_START = time.monotonic(), time.process_time()
FF_FILES = {
    "amber99_explicit": ("amber99sbildn.xml", "tip3p.xml"),
    "charmm36m_2024_explicit": ("charmm36_2024.xml", "charmm36_2024/water.xml"),
}
RESTRAINT = "hd16_restraint_k"
PHASES = (("NVT_RESTRAINED", 50000, 0, 1000.0),
          ("NPT_RESTRAINED", 250000, 25, 1000.0),
          ("NPT_UNRESTRAINED", 500000, 25, 0.0))
EQUIL_STEPS = sum(p[1] for p in PHASES)
STOP_SIGNAL = 0
PHYSICAL_PROTOCOL = dict(temperature_K=300, pressure_bar=1, friction_per_ps=1,
                         dt_ps=0.002, cutoff_nm=1.2, switch_nm=1.0,
                         padding_nm=1.2, report_ps=10, chunk_ns=1)
PREPARATION = dict(restraint_k_kj_mol_nm2=1000, restrained_nvt_ns=0.1,
                   restrained_npt_ns=0.5, unrestrained_npt_ns=1.0)
AA_CODES = dict(zip(('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE '
                     'PRO SER THR TRP TYR VAL').split(), 'ARNDCQEGHILKMFPSTWYV'))
SYSTEM_LENGTHS = dict(fs=21, aaqaa=15, hp35=35)
AA_CODES.update(HID='H', HIE='H', HIP='H', HSD='H', HSE='H', HSP='H')
CAPS = ('ACE', 'NME', 'NHE', 'NH2')


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def request_stop(signum, _frame):
    global STOP_SIGNAL
    STOP_SIGNAL = signum


def write_bytes(path, data):
    path = Path(path)
    with path.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def write_json(path, data):
    path = Path(path)
    tmp = path.with_name("." + path.name + "." + uuid.uuid4().hex + ".tmp")
    write_bytes(tmp, (json.dumps(data, indent=2, allow_nan=False) + "\n").encode())
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sync_dir(path):
    if os.name == "nt":
        return
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(partial, target):
    sync_dir(partial)
    if target.exists():
        raise FileExistsError(target)
    os.rename(partial, target)
    sync_dir(target.parent)


def write_npz(path, **arrays):
    with Path(path).open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())


def chemical_signature(top):
    return (tuple(a.element.symbol for a in top.atoms()),
            sorted(tuple(sorted((b[0].index, b[1].index))) for b in top.bonds()))


def prefix_signature(top, count):
    return (tuple(a.element.symbol for a in list(top.atoms())[:count]),
            sorted(tuple(sorted((b[0].index, b[1].index))) for b in top.bonds()
                   if b[0].index < count and b[1].index < count))


def read_input_pdb(app, path):
    """Undo PDBFile's NHE->NH2 alias without changing atoms, order or bonds."""
    pdb = app.PDBFile(str(path))
    for residue in pdb.topology.residues():
        if residue.name == 'NH2':
            residue.name = 'NHE'
    return pdb


def peptide_info(top, task):
    residues = list(top.residues())
    peptide = [r for r in residues if r.name not in CAPS]
    if len(list(top.chains())) != 1 or len(peptide) != SYSTEM_LENGTHS[task['system']]:
        raise ValueError("Expected one peptide chain with the specified system length")
    if any(r.name not in AA_CODES for r in peptide):
        raise ValueError("Input must use standard amino acid residue names")
    sequence = ''.join(AA_CODES[r.name] for r in peptide)
    if task['system'] == 'aaqaa' and sequence != 'AAQAA' * 3:
        raise ValueError("AAQAA3 sequence must be (AAQAA)3")
    if task.get('sequence', sequence) != sequence or task.get('n_residues', len(peptide)) != len(peptide):
        raise ValueError("Input sequence/residue count differs from manifest")
    expected = {'fs': ('ACE', 'NME'), 'aaqaa': ('ACE', 'NHE'), 'hp35': (None, None)}[task['system']]
    adjacency = {a.index: [] for a in top.atoms()}
    for a, b in top.bonds():
        adjacency[a.index].append(b)
        adjacency[b.index].append(a)
    histidines = []
    for residue in peptide:
        if AA_CODES[residue.name] == 'H':
            nitrogens = {a.name: a for a in residue.atoms() if a.name in ('ND1', 'NE2')}
            if set(nitrogens) != {'ND1', 'NE2'}:
                raise ValueError("Histidine requires both ND1 and NE2 heavy atoms")
            attached = {name: sum(a.element.symbol == 'H' for a in adjacency[nitrogen.index])
                        for name, nitrogen in nitrogens.items()}
            variant = {(1, 0): 'HID', (0, 1): 'HIE', (1, 1): 'HIP'}.get((attached['ND1'], attached['NE2']))
            if variant is None:
                raise ValueError("Incomplete or unsupported histidine protonation")
            histidines.append(dict(input_residue_index=residue.index, input_residue_name=residue.name,
                                   peptide_residue_index=peptide.index(residue), variant=variant,
                                   ring_nitrogen_hydrogens=attached))
    if task['system'] == 'hp35':
        if len(residues) != 35 or sequence[26] != 'H':
            raise ValueError("HP35 input must be the 35-residue 1YRF N68H (peptide N27H) variant")
        if not any(h['peptide_residue_index'] == 26 and h['variant'] == 'HIE' for h in histidines):
            raise ValueError("HP35 peptide H27 must retain the prepared neutral HIE protonation")
        first = next((a for a in peptide[0].atoms() if a.name == 'N'), None)
        terminal_o = [a for a in peptide[-1].atoms() if a.name in ('O', 'OXT')]
        neighbors = adjacency[first.index] if first else []
        if (first is None or sum(a.element.symbol == 'H' for a in neighbors) != 3
                or len(terminal_o) != 2
                or any(a.element.symbol == 'H' for oxygen in terminal_o for a in adjacency[oxygen.index])):
            raise ValueError("HP35 requires complete charged NH3+/COO- free termini")
    elif (len(residues) != len(peptide) + 2 or residues[0].name != expected[0]
          or ('NHE' if residues[-1].name == 'NH2' else residues[-1].name) != expected[1]):
        raise ValueError(f"Expected {expected[0]} / peptide / {expected[1]} caps")
    if task['system'] != 'hp35':
        cap_names = {'ACE': {'C', 'O', 'CH3', 'H1', 'H2', 'H3'},
                     'NME': {'N', 'H', 'C', 'H1', 'H2', 'H3'},
                     'NHE': {'N', 'HN1', 'HN2'}, 'NH2': {'N', 'HN1', 'HN2'}}
        for cap in (residues[0], residues[-1]):
            atoms = list(cap.atoms())
            names = [a.name for a in atoms]
            if len(names) != len(set(names)) or set(names) != cap_names[cap.name]:
                raise ValueError(f"Incomplete {cap.name} cap or missing H; expected {sorted(cap_names[cap.name])}")
            if any(a.element.symbol == 'H' and len(adjacency[a.index]) != 1 for a in atoms):
                raise ValueError("Cap H must have exactly one bond; verify PDB CONECT/standard cap names")
        cap_n = next(a for a in residues[-1].atoms() if a.name == 'N')
        expected_h = 1 if residues[-1].name == 'NME' else 2
        if sum(a.element.symbol == 'H' for a in adjacency[cap_n.index]) != expected_h:
            raise ValueError("C-terminal cap nitrogen has incorrect hydrogen connectivity")
    for residue in peptide:
        names = [a.name for a in residue.atoms()]
        if len(names) != len(set(names)) or any(names.count(n) != 1 for n in ('N', 'CA', 'C', 'O')):
            raise ValueError("Missing or duplicated backbone atoms")
    if not any(a.element and a.element.symbol == 'H' for a in top.atoms()):
        raise ValueError("Missing hydrogens: prepare full-H PDB/npz with Amber ForceField/Modeller first")
    expected_caps = [] if task['system'] == 'hp35' else ['ACE', expected[1]]
    if task.get('caps', expected_caps) != expected_caps:
        raise ValueError("Manifest cap chemistry differs from system definition")
    if task.get('protein_atom_count', top.getNumAtoms()) != top.getNumAtoms():
        raise ValueError("Full-H input atom count differs from task.protein_atom_count")
    return dict(sequence=sequence, n_residues=len(peptide),
                caps=expected_caps, histidine_protonation=histidines,
                identity='1YRF N68H / peptide N27H, free charged termini' if task['system'] == 'hp35'
                else 'ACE / peptide / ' + expected[1])


def charmm_cap_topology(app, old):
    """Rename/regroup only: ACE/CT3 or ACE/CT2, with exact ordered chemistry."""
    residues = list(old.residues())
    if residues[0].name != 'ACE':
        if any(r.name in CAPS for r in residues):
            raise ValueError("Unsupported mixed free/capped chain")
        return old
    if residues[-1].name not in ('NME', 'NHE', 'NH2'):
        raise ValueError("Expected NME or NHE/NH2 C cap")
    new = app.Topology()
    chain = new.addChain(residues[0].chain.id)
    targets = {r.index: new.addResidue(r.name, chain, id=r.id, insertionCode=r.insertionCode)
               for r in residues[1:-1]}
    targets[residues[0].index] = targets[residues[1].index]
    targets[residues[-1].index] = targets[residues[-2].index]
    names = {"ACE": dict(C="CY", O="OY", CH3="CAY", H1="HY1", H2="HY2", H3="HY3"),
             "NME": dict(N="NT", H="HNT", C="CAT", H1="HT1", H2="HT2", H3="HT3"),
             "NHE": dict(N="NT", H1="HT1", H2="HT2", HN1="HT1", HN2="HT2"),
             "NH2": dict(N="NT", H1="HT1", H2="HT2", HN1="HT1", HN2="HT2")}
    atoms = {}
    for atom in old.atoms():
        name = (names[atom.residue.name][atom.name] if atom.residue.name in names
                else "HN" if atom.name == "H" else atom.name)
        atoms[atom.index] = new.addAtom(name, atom.element, targets[atom.residue.index], id=atom.id)
    for bond in old.bonds():
        new.addBond(atoms[bond[0].index], atoms[bond[1].index], type=bond.type, order=bond.order)
    if chemical_signature(old) != chemical_signature(new):
        raise ValueError("Cap conversion changed chemistry or atom order")
    for residue in new.residues():
        atom_names = [a.name for a in residue.atoms()]
        if len(atom_names) != len(set(atom_names)):
            raise ValueError("Cap aliases produced duplicate atom names")
    return new


def topology_data(top, unit):
    return dict(
        chains=[dict(id=c.id) for c in top.chains()],
        residues=[dict(name=r.name, id=r.id, chain=r.chain.index,
                       insertionCode=r.insertionCode) for r in top.residues()],
        atoms=[dict(name=a.name, id=a.id, residue=a.residue.index,
                    element=a.element.atomic_number if a.element else None) for a in top.atoms()],
        bonds=[dict(a=b[0].index, b=b[1].index, order=b.order,
                    type=str(b.type) if b.type else None) for b in top.bonds()],
        box_vectors_nm=np.asarray(top.getPeriodicBoxVectors().value_in_unit(unit.nanometer)).tolist())


def restore_topology(data, app, mm, unit):
    top = app.Topology()
    chains = [top.addChain(c["id"]) for c in data["chains"]]
    residues = [top.addResidue(r["name"], chains[r["chain"]], id=r["id"],
                              insertionCode=r["insertionCode"]) for r in data["residues"]]
    atoms = [top.addAtom(a["name"], app.Element.getByAtomicNumber(a["element"])
                        if a["element"] else None, residues[a["residue"]], id=a["id"])
             for a in data["atoms"]]
    from openmm.app import topology as topology_module
    for b in data["bonds"]:
        bond_type = getattr(topology_module, b["type"], None) if b["type"] else None
        top.addBond(atoms[b["a"]], atoms[b["b"]], type=bond_type, order=b["order"])
    top.setPeriodicBoxVectors(tuple(mm.Vec3(*v) for v in data["box_vectors_nm"]) * unit.nanometer)
    return top


def atom_mapping(original, patched, info):
    old, new = list(original.atoms()), list(patched.atoms())
    if chemical_signature(original) != chemical_signature(patched):
        raise ValueError("Expected unchanged ordered atom chemistry")
    atoms = []
    for a, b in zip(old, new):
        atoms.append(dict(original_index=a.index, protein_index=b.index, solvated_index=b.index,
                          original_atom=a.name, patched_atom=b.name, element=a.element.symbol,
                          original_residue_index=a.residue.index, original_residue_id=a.residue.id,
                          original_insertion_code=a.residue.insertionCode,
                          original_residue_name=a.residue.name, original_chain_id=a.residue.chain.id,
                          patched_residue_index=b.residue.index, patched_residue_id=b.residue.id,
                          patched_residue_name=b.residue.name, patched_chain_id=b.residue.chain.id))
    ca = [a.index for a in old if a.name == "CA"]
    if len(ca) != info['n_residues']:
        raise ValueError("CA count differs from peptide length")
    return dict(schema=2, **info, atoms=atoms, protein_atom_indices=list(range(len(old))), ca_indices=ca,
                input_to_protein_indices=list(range(len(old))), input_to_solvated_indices=list(range(len(old))),
                ca_original_indices=ca, ca_protein_indices=ca, ca_solvated_indices=ca,
                residues=[dict(original_index=r.index, original_id=r.id, original_name=r.name,
                               original_chain_id=r.chain.id,
                               patched_indices=sorted({new[a.index].residue.index for a in r.atoms()}),
                               ca_indices=[a.index for a in r.atoms() if a.name == "CA"])
                          for r in original.residues()])


def steps_for(ps, dt_ps):
    count = round(ps / dt_ps)
    if count <= 0 or not math.isclose(count * dt_ps, ps, rel_tol=0, abs_tol=1e-7):
        raise ValueError("Requested interval is not an integral number of steps")
    return count


def validate(manifest, task_id):
    if manifest["schema"] != 2:
        raise ValueError("Expected manifest schema 2")
    tasks = manifest["tasks"]
    if any(type(t['task_id']) is not int or t['task_id'] < 0 for t in tasks):
        raise ValueError("Task IDs must be nonnegative integers")
    if len({t["task_id"] for t in tasks}) != len(tasks):
        raise ValueError("Duplicate task IDs")
    matches = [t for t in tasks if t["task_id"] == task_id]
    if len(matches) != 1 or task_id < 0:
        raise ValueError("Task ID not found or invalid")
    task = matches[0]
    if task['system'] not in SYSTEM_LENGTHS:
        raise ValueError("system must be fs, aaqaa or hp35")
    if type(task['repeat']) is not int or task['repeat'] < 1 or not task['start_id']:
        raise ValueError("Expected positive integer repeat and nonempty start_id")
    if 'protein_atom_count' in task and (type(task['protein_atom_count']) is not int or task['protein_atom_count'] <= 0):
        raise ValueError("task.protein_atom_count must be a positive integer")
    if task["condition"] not in FF_FILES:
        raise ValueError("Unsupported forcefield")
    if type(task["seed"]) is not int or not 1 <= task["seed"] <= 2147483647:
        raise ValueError("Seed must be a positive 31-bit integer")
    expected = dict(PHYSICAL_PROTOCOL, production_ns=500)
    for key, value in expected.items():
        if not math.isclose(float(manifest[key]), value, rel_tol=0, abs_tol=1e-10):
            raise ValueError(f"Protocol requires {key}={value}")
    if not manifest["code_commit"] or str(manifest["code_commit"]).startswith("PENDING"):
        raise ValueError("Manifest code_commit must be set before launch")
    if manifest['stages_ns'] != [100, 500]:
        raise ValueError("stages_ns must be [100, 500]")
    pilot = float(manifest.get('pilot_ns', 0.2))
    if not math.isfinite(pilot) or not 0 < pilot <= 100:
        raise ValueError("pilot_ns must be positive and at most 100 ns")
    if steps_for(pilot * 1000, 0.002) % steps_for(10, 0.002):
        raise ValueError("pilot_ns must end on a 10 ps report boundary")
    expected['pilot_ns'] = pilot
    for key in ("repo_root", "output_root"):
        if not Path(manifest[key]).is_absolute():
            raise ValueError(f"{key} must be an absolute path")
    for key in ('topology_pdb', 'start_npz'):
        if not Path(task[key]).is_absolute():
            raise ValueError(f"task.{key} must be absolute")
    legacy = task['legacy_task_dir']
    if legacy is not None and (not Path(legacy).is_absolute() or task['system'] != 'fs'):
        raise ValueError("legacy_task_dir must be an absolute Fs source directory or null")
    eq = manifest.get("equilibration", {})
    for key, value in PREPARATION.items():
        if key in eq and not math.isclose(float(eq[key]), value):
            raise ValueError(f"Unsupported equilibration setting {key}")
    return task, dict(schema=2, protocol=expected, equilibration=PREPARATION, stages_ns=[100, 500],
                      task=task, code_commit=manifest["code_commit"],
                      repo_root=manifest["repo_root"], output_root=manifest["output_root"],
                      topology_pdb=task["topology_pdb"],
                      forcefield_files=list(FF_FILES[task["condition"]]))


class Worker:
    def __init__(self, args, manifest, task, config, out, attempt):
        self.args, self.manifest, self.task, self.config = args, manifest, task, config
        self.out, self.attempt = out, attempt
        self.sim = None
        self.production_steps = 0
        self.progress = dict(schema=1, task_id=task["task_id"], status="STARTING",
                             production_steps=0, production_ns=0.0)
        self.account = dict(schema=1, attempt_id=attempt.name, task_id=task["task_id"],
                            mode=args.mode, start_utc=utc(), status="RUNNING", pid=os.getpid(),
                            hostname=socket.gethostname(), code_commit=config["code_commit"],
                            gpu_assigned_count=int(args.platform in ("CUDA", "OpenCL")), gpu_utilization_measured=False,
                            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                            slurm={k: v for k, v in os.environ.items() if k.startswith("SLURM_")})
        self.account["runtime_code_commit"] = manifest.get("runtime_code_commit", config["code_commit"])
        self.account.update(system=task['system'], target_ns=args.target_ns,
                            environment_policy='OpenMM 8.3.1; compatible native checkpoint runtime on resume')
        self.update_account("RUNNING")

    def check_production_progress(self, progress):
        count = progress['production_steps']
        if (progress['phase'] != 'PRODUCTION' or count < 0
                or progress['production_origin_step'] != EQUIL_STEPS
                or not math.isclose(progress['production_origin_time_ps'], EQUIL_STEPS * 0.002, abs_tol=1e-8)
                or progress['state']['simulation_step'] != EQUIL_STEPS + count
                or not math.isclose(progress['state']['time_ps'], (EQUIL_STEPS + count) * 0.002, rel_tol=0, abs_tol=0.05)
                or not math.isclose(progress['production_ns'], count * 0.002 / 1000, rel_tol=0, abs_tol=1e-8)
                or progress['restraint_k_kj_mol_nm2'] != 0 or progress['barostat_frequency'] != 25
                or progress['state']['restraint_k_kj_mol_nm2'] != 0
                or progress['state']['barostat_frequency'] != 25):
            raise ValueError("Committed production protocol/origin/step/time mismatch")

    def audit_system(self, system, integrator, topology, metadata):
        """Inspect original serialized objects, without rebuilding the Hamiltonian."""
        mm, u = self.mm, self.unit
        for key, value in PHYSICAL_PROTOCOL.items():
            if not math.isclose(float(metadata['protocol'][key]), value, rel_tol=0, abs_tol=1e-10):
                raise ValueError(f"Prepared physical protocol differs: {key}")
        expected_eq = [dict(phase=p[0], steps=p[1], barostat_frequency=p[2], restraint_k_kj_mol_nm2=p[3])
                       for p in PHASES]
        if metadata['equilibration'] != expected_eq or metadata['forcefield_files'] != self.config['forcefield_files']:
            raise ValueError("Prepared equilibration or forcefield provenance mismatch")
        if metadata['software']['openmm'] != '8.3.1':
            raise ValueError("Prepared OpenMM must be 8.3.1")
        seed = self.task['seed']
        if (not isinstance(integrator, mm.LangevinMiddleIntegrator)
                or not math.isclose(integrator.getTemperature().value_in_unit(u.kelvin), 300)
                or not math.isclose(integrator.getFriction().value_in_unit(u.picosecond**-1), 1)
                or not math.isclose(integrator.getStepSize().value_in_unit(u.picosecond), 0.002)
                or not math.isclose(integrator.getConstraintTolerance(), 1e-5)
                or integrator.getRandomNumberSeed() != ((seed + 1) % 2147483647 or 1)):
            raise ValueError("Original integrator class/seed/thermodynamic/timestep/constraint protocol differs")
        forces = list(system.getForces())
        bars = [f for f in forces if isinstance(f, mm.MonteCarloBarostat)]
        restraints = [f for f in forces if isinstance(f, mm.CustomExternalForce)
                      and f.getEnergyFunction() == '0.5*hd16_restraint_k*periodicdistance(x,y,z,x0,y0,z0)^2']
        if (len(bars) != 1 or len(restraints) != 1
                or not math.isclose(bars[0].getDefaultPressure().value_in_unit(u.bar), 1)
                or not math.isclose(bars[0].getDefaultTemperature().value_in_unit(u.kelvin), 300)
                or bars[0].getRandomNumberSeed() != ((seed + 3) % 2147483647 or 1)):
            raise ValueError("Original barostat/restraint protocol differs")
        actual = []
        for f in forces:
            if isinstance(f, (mm.NonbondedForce, mm.CustomNonbondedForce)):
                if (not f.getUseSwitchingFunction()
                        or not math.isclose(f.getCutoffDistance().value_in_unit(u.nanometer), 1.2)
                        or not math.isclose(f.getSwitchingDistance().value_in_unit(u.nanometer), 1.0)):
                    raise ValueError("Expected original OpenMM potential switch at 1.0/1.2 nm")
                row = dict(force_type=type(f).__name__, method=int(f.getNonbondedMethod()),
                           cutoff_nm=float(f.getCutoffDistance().value_in_unit(u.nanometer)),
                           use_switching_function=True,
                           switching_distance_nm=float(f.getSwitchingDistance().value_in_unit(u.nanometer)))
                if isinstance(f, mm.NonbondedForce):
                    if f.getNonbondedMethod() != mm.NonbondedForce.PME:
                        raise ValueError("Original electrostatics must use PME")
                    row.update(use_dispersion_correction=bool(f.getUseDispersionCorrection()),
                               ewald_error_tolerance=f.getEwaldErrorTolerance())
                else:
                    if f.getNonbondedMethod() != mm.CustomNonbondedForce.CutoffPeriodic:
                        raise ValueError("Original custom nonbonded force must use periodic cutoff")
                    row['use_long_range_correction'] = bool(f.getUseLongRangeCorrection())
                actual.append(row)
        if not actual or actual != metadata['nonbonded']:
            raise ValueError("Serialized nonbonded settings differ from recorded actual settings")
        if (system.getNumParticles() != topology.getNumAtoms() or system.getNumParticles() != metadata['atom_count']
                or system.getNumConstraints() != metadata['constraint_count']):
            raise ValueError("Original System/Topology particle or constraint counts differ")
        constrained = {tuple(sorted(system.getConstraintParameters(i)[:2])) for i in range(system.getNumConstraints())}
        if any(tuple(sorted((a.index, b.index))) not in constrained for a, b in topology.bonds()
               if a.element.symbol == 'H' or b.element.symbol == 'H'):
            raise ValueError("Original System does not constrain every hydrogen bond (HBonds/rigidWater)")
        for residue in topology.residues():
            atoms = list(residue.atoms())
            if len(atoms) == 3 and sorted(a.element.symbol for a in atoms) == ['H', 'H', 'O']:
                hydrogens = [a.index for a in atoms if a.element.symbol == 'H']
                if tuple(sorted(hydrogens)) not in constrained:
                    raise ValueError("Original TIP3P water must be rigid, including the H-H constraint")
        if [restraints[0].getParticleParameters(i)[0] for i in range(restraints[0].getNumParticles())] != metadata['restraint_indices']:
            raise ValueError("Original restraint particle mapping differs")
        expected_seeds = dict(solvation_python=seed, solvation_numpy=seed,
                              integrator=(seed+1) % 2147483647 or 1,
                              velocities=(seed+2) % 2147483647 or 1,
                              barostat=(seed+3) % 2147483647 or 1)
        if metadata['seeds'] != expected_seeds:
            raise ValueError("Prepared original random seeds do not match task")

    def import_legacy(self):
        if self.task.get("legacy_task_dir"):
            raise ValueError("Historical checkpoints must be restored as a complete compatible run; use fresh mode for new realizations")

    def update_account(self, status):
        elapsed = time.monotonic() - WALL_START
        self.account.update(status=status, updated_utc=utc(), elapsed_wall_seconds=elapsed,
                            process_cpu_seconds=time.process_time() - CPU_START,
                            assigned_gpu_seconds=elapsed * self.account["gpu_assigned_count"], production_steps=self.production_steps,
                            production_ns=self.production_steps * 0.002 / 1000,
                            gpu_time_definition="Selected GPU platform times worker wall time; not measured utilization or scheduler accounting",
                            queue_wait_seconds=None)
        initial = self.account.get('initial_committed_production_steps', 0)
        self.account['advanced_production_steps'] = max(0, self.production_steps - initial)
        self.account['advanced_production_ns'] = self.account['advanced_production_steps'] * 0.002 / 1000
        write_json(self.attempt / "account.json", self.account)

    def announce(self, progress):
        progress = dict(progress, task_id=self.task['task_id'], system=self.task['system'])
        self.progress = progress
        self.production_steps = progress.get("production_steps", 0)
        write_json(self.out / "progress.json", dict(progress, updated_utc=utc(),
                                                    attempt_id=self.attempt.name,
                                                    target_production_steps=getattr(self, "target", None)))
        self.update_account("RUNNING")
        print(json.dumps(dict(task_id=self.task["task_id"], status=progress["status"],
                              production_ns=self.production_steps * 0.002 / 1000,
                              phase=progress.get("phase"), utc=utc())), flush=True)

    def full_state(self):
        state = self.sim.context.getState(getPositions=True, getVelocities=True,
                                          getEnergy=True, getForces=True, getParameters=True,
                                          enforcePeriodicBox=False)
        u = self.unit
        potential = float(state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
        kinetic = float(state.getKineticEnergy().value_in_unit(u.kilojoule_per_mole))
        box = np.asarray(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer))
        arrays = (state.getPositions(asNumpy=True).value_in_unit(u.nanometer),
                  state.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond),
                  state.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer), box)
        if not all(np.isfinite(a).all() for a in arrays) or not np.isfinite([potential, kinetic, potential + kinetic]).all():
            raise FloatingPointError("Nonfinite full-system energy, position, velocity, force or box")
        volume = float(np.linalg.det(box))
        if volume <= 0:
            raise FloatingPointError("Invalid periodic volume")
        log = dict(potential_energy_kj_mol=potential, kinetic_energy_kj_mol=kinetic,
                   total_energy_kj_mol=potential + kinetic, volume_nm3=volume,
                   box_vectors_nm=box.tolist(),
                   time_ps=float(state.getTime().value_in_unit(u.picosecond)),
                   simulation_step=int(self.sim.currentStep),
                   restraint_k_kj_mol_nm2=float(self.sim.context.getParameter(RESTRAINT)),
                   barostat_frequency=self.barostat.getFrequency(),
                   full_system_finite_check=True)
        return state, log

    def write_pdb(self, path, topology, positions, box=None):
        if box is not None:
            topology.setPeriodicBoxVectors(box)
        with Path(path).open("w", encoding="utf-8") as stream:
            self.app.PDBFile.writeFile(topology, positions, stream, keepIds=True)
            stream.flush()
            os.fsync(stream.fileno())

    def snapshot(self, directory, progress, final_pdb=False):
        state, log = self.full_state()
        write_bytes(directory / "state.xml", self.mm.XmlSerializer.serialize(state).encode())
        write_bytes(directory / "checkpoint.chk", self.sim.context.createCheckpoint())
        if final_pdb:
            self.write_pdb(directory / "full_state.pdb", self.sim.topology, state.getPositions(),
                           state.getPeriodicBoxVectors())
        progress = dict(progress, state=log)
        write_json(directory / "progress.json", progress)
        return progress

    def simulation(self, topology, system, integrator, progress):
        bars = [f for f in system.getForces() if isinstance(f, self.mm.MonteCarloBarostat)]
        if len(bars) != 1:
            raise ValueError("Expected one barostat")
        self.barostat = bars[0]
        self.barostat.setFrequency(progress["barostat_frequency"])
        platform = self.mm.Platform.getPlatformByName(self.args.platform)
        selected = {}
        if self.args.platform in ("CUDA", "OpenCL"):
            selected = {"Precision": self.args.precision, "DeviceIndex": self.args.device_index}
        elif self.args.platform == "CPU":
            selected = {"Threads": str(self.args.threads)}
        self.sim = self.app.Simulation(topology, system, integrator, platform, selected)
        properties = {k: platform.getPropertyValue(self.sim.context, k)
                      for k in platform.getPropertyNames()}
        self.account["platform_properties"] = properties

    def initialize(self):
        mm, app, u = self.mm, self.app, self.unit
        seed = self.task["seed"]
        seeds = dict(solvation_python=seed, solvation_numpy=seed,
                     integrator=(seed + 1) % 2147483647 or 1,
                     velocities=(seed + 2) % 2147483647 or 1,
                     barostat=(seed + 3) % 2147483647 or 1)
        random.seed(seed)
        np.random.seed(seed)
        pdb = read_input_pdb(app, self.config["topology_pdb"])
        with np.load(self.task["start_npz"], allow_pickle=False) as archive:
            xyz = np.asarray(archive["xyz_nm"], dtype=np.float64)
        original = pdb.topology
        count = original.getNumAtoms()
        if xyz.shape != (count, 3) or not np.isfinite(xyz).all():
            raise ValueError(f"Expected finite xyz_nm ({count},3), in input PDB atom order")
        info = peptide_info(original, self.task)
        protein = (charmm_cap_topology(app, original)
                   if self.task["condition"] == "charmm36m_2024_explicit" else original)
        mapping = atom_mapping(original, protein, info)
        self.protein_atom_count = count
        restraint_indices = [a.index for a in original.atoms()
                             if a.residue.name not in CAPS and a.name in ("N", "CA", "C", "O")]
        ff = app.ForceField(*self.config["forcefield_files"])
        model = app.Modeller(protein, xyz * u.nanometer)
        model.topology.setPeriodicBoxVectors(None)
        try:
            model.addSolvent(ff, model="tip3p", padding=self.config["protocol"]["padding_nm"] * u.nanometer,
                             boxShape="dodecahedron", neutralize=True, ionicStrength=0 * u.molar)
        except ValueError as exc:
            raise ValueError("Full-H input failed ForceField/Modeller parameterization. Prepare complete "
                             "Amber hydrogens once for both conditions; check heavy atoms, protonation and cap bonds. "
                             f"Original OpenMM error: {exc}") from exc
        if [(a.name, a.element) for a in list(model.topology.atoms())[:count]] != [(a.name, a.element) for a in protein.atoms()]:
            raise ValueError("Solvation changed protein prefix atom ordering")
        system = ff.createSystem(model.topology, nonbondedMethod=app.PME,
                                 nonbondedCutoff=self.config["protocol"]["cutoff_nm"] * u.nanometer,
                                 switchDistance=self.config["protocol"]["switch_nm"] * u.nanometer,
                                 constraints=app.HBonds, rigidWater=True)
        restraint = mm.CustomExternalForce("0.5*hd16_restraint_k*periodicdistance(x,y,z,x0,y0,z0)^2")
        restraint.addGlobalParameter(RESTRAINT, 1000.0)
        for name in ("x0", "y0", "z0"):
            restraint.addPerParticleParameter(name)
        solvated_xyz = np.asarray(model.positions.value_in_unit(u.nanometer))
        for index in restraint_indices:
            restraint.addParticle(index, solvated_xyz[index].tolist())
        system.addForce(restraint)
        barostat = mm.MonteCarloBarostat(1 * u.bar, 300 * u.kelvin, 25)
        barostat.setRandomNumberSeed(seeds["barostat"])
        system.addForce(barostat)
        integrator = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picosecond)
        integrator.setRandomNumberSeed(seeds["integrator"])
        integrator.setConstraintTolerance(1e-5)
        prepared = self.out / "prepared"
        partial = self.out / (".prepared.partial_" + self.attempt.name)
        partial.mkdir()
        write_json(partial / "config.json", self.config)
        write_json(partial / "manifest.json", self.manifest)
        write_json(partial / "atom_mapping.json", mapping)
        write_json(partial / "topology.json", topology_data(model.topology, u))
        write_bytes(partial / "system.xml", mm.XmlSerializer.serialize(system).encode())
        write_bytes(partial / "integrator.xml", mm.XmlSerializer.serialize(integrator).encode())
        self.write_pdb(partial / "solvated_topology.pdb", model.topology, model.positions)
        self.write_pdb(partial / "protein_topology.pdb", protein, model.positions[:count])
        nonbonded = []
        for f in system.getForces():
            if isinstance(f, mm.NonbondedForce):
                nonbonded.append(dict(force_type="NonbondedForce", method=int(f.getNonbondedMethod()),
                                      cutoff_nm=float(f.getCutoffDistance().value_in_unit(u.nanometer)),
                                      use_switching_function=bool(f.getUseSwitchingFunction()),
                                      switching_distance_nm=float(f.getSwitchingDistance().value_in_unit(u.nanometer)),
                                      use_dispersion_correction=bool(f.getUseDispersionCorrection()),
                                      ewald_error_tolerance=f.getEwaldErrorTolerance()))
            elif isinstance(f, mm.CustomNonbondedForce):
                nonbonded.append(dict(force_type="CustomNonbondedForce", method=int(f.getNonbondedMethod()),
                                      cutoff_nm=float(f.getCutoffDistance().value_in_unit(u.nanometer)),
                                      use_switching_function=bool(f.getUseSwitchingFunction()),
                                      switching_distance_nm=float(f.getSwitchingDistance().value_in_unit(u.nanometer)),
                                      use_long_range_correction=bool(f.getUseLongRangeCorrection())))
        metadata = dict(schema=1, seeds=seeds, software=self.software,
                        task=self.task, code_commit=self.config["code_commit"], protocol=self.config["protocol"],
                        forcefield_files=self.config["forcefield_files"],
                        forcefield_sources=[str(Path(app.__file__).parent / "data" / f)
                                            for f in self.config["forcefield_files"]],
                        nonbonded=nonbonded, atom_count=system.getNumParticles(),
                        constraint_count=system.getNumConstraints(), protein_atom_count=count,
                        system_identity=info, input_hydrogens="Full-H Amber/Modeller preparation shared across conditions; no worker atom additions",
                        terminal_representation=("ACE + CT3" if self.task['system'] == 'fs' else "ACE + CT2 (NT,HT1,HT2)"
                                                 if self.task['system'] == 'aaqaa' else "charged NH3+/COO- free termini"),
                        water="Matched forcefield TIP3P-family water; neutralized, no added salt",
                        restraint_indices=restraint_indices, restraint_formula="0.5*k*periodicdistance^2",
                        equilibration=[dict(phase=p[0], steps=p[1], barostat_frequency=p[2],
                                            restraint_k_kj_mol_nm2=p[3]) for p in PHASES],
                        switching="OpenMM built-in potential switching, not CHARMM native force switching",
                        friction_interpretation="1/ps here versus historical implicit 91/ps; no forcefield-only kinetic attribution",
                        frame_schema=dict(xyz_nm="float32 [frames,protein_atoms,3], original input atom order, unwrapped",
                                          time_ps="float64 absolute simulation time including equilibration",
                                          production_time_ps="float64 time since production origin",
                                          box_vectors_nm="float64 [frames,3,3], vectors are rows",
                                          step="int64 absolute simulation integration step"),
                        checkpoint_resume="Original System, Integrator, exact topology and native checkpoint; no portable fallback",
                        signal_handling="SIGTERM/SIGINT/SIGUSR1 commit after next report step if Python and filesystem remain available; SIGKILL unsupported")
        write_json(partial / "metadata.json", metadata)
        self.audit_system(system, integrator, model.topology, metadata)
        progress = dict(schema=1, status="PREPARED", phase="MINIMIZE", phase_steps=0,
                        barostat_frequency=0, restraint_k_kj_mol_nm2=1000.0,
                        production_steps=0, production_ns=0.0)
        self.simulation(model.topology, system, integrator, progress)
        self.sim.context.setPositions(model.positions)
        self.sim.context.setVelocitiesToTemperature(300 * u.kelvin, seeds["velocities"])
        progress = self.snapshot(partial, progress)
        publish(partial, prepared)
        return progress

    def committed_chunks(self):
        chunks = sorted(p for p in (self.out / "chunks").iterdir()
                        if re.fullmatch(r"chunk_\d{6}", p.name))
        end = 0
        latest = None
        report = steps_for(self.manifest["report_ps"], self.manifest["dt_ps"])
        for index, path in enumerate(chunks):
            if path.name != f"chunk_{index:06d}":
                raise ValueError("Gap in committed chunks")
            p = read_json(path / "progress.json")
            if p["chunk_index"] != index or p["production_step_start"] != end or not path.is_dir():
                raise ValueError("Chunk overlap or discontinuity")
            new_end = p["production_steps"]
            if (type(new_end) is not int or new_end <= end or new_end % report
                    or not (path / "checkpoint.chk").is_file() or (path / "checkpoint.chk").stat().st_size == 0
                    or new_end - end > steps_for(1000, 0.002)):
                raise ValueError("Invalid committed chunk")
            self.check_production_progress(p)
            with np.load(path / "frames.npz", allow_pickle=False) as z:
                count = (new_end - end) // report
                arrays = {key: z[key] for key in ('xyz_nm', 'box_vectors_nm', 'time_ps', 'production_time_ps', 'step')}
                expected_steps = EQUIL_STEPS + np.arange(end + report, new_end + 1, report)
                if (arrays['xyz_nm'].shape != (count, self.protein_atom_count, 3)
                        or arrays['xyz_nm'].dtype != np.float32
                        or arrays['box_vectors_nm'].shape != (count, 3, 3)
                        or any(arrays[k].shape != (count,) for k in ('time_ps', 'production_time_ps', 'step'))
                        or any(arrays[k].dtype != np.float64 for k in ('time_ps', 'production_time_ps', 'box_vectors_nm'))
                        or arrays['step'].dtype != np.int64
                        or not np.array_equal(arrays['step'], expected_steps)
                        or not np.allclose(arrays['time_ps'], expected_steps * 0.002, rtol=0, atol=0.05)
                        or not np.allclose(arrays['production_time_ps'], (expected_steps - EQUIL_STEPS) * 0.002, rtol=0, atol=1e-8)
                        or not all(np.isfinite(a).all() for a in arrays.values())
                        or np.any(np.linalg.det(arrays['box_vectors_nm']) <= 0)
                        or p['frame_count'] != count):
                    raise ValueError("Committed frame schema or step sequence mismatch")
            end, latest = new_end, (path, p)
        if end > steps_for(self.manifest['production_ns'] * 1000, 0.002):
            raise ValueError("Committed production exceeds manifest production_ns")
        return chunks, latest

    def restore(self, path, progress):
        prepared = self.out / "prepared"
        metadata = read_json(prepared / "metadata.json")
        if metadata["software"]["openmm"] != self.software["openmm"]:
            raise ValueError("Checkpoint OpenMM version mismatch")
        topology = restore_topology(read_json(prepared / "topology.json"), self.app, self.mm, self.unit)
        system = self.mm.XmlSerializer.deserialize((prepared / "system.xml").read_text())
        integrator = self.mm.XmlSerializer.deserialize((prepared / "integrator.xml").read_text())
        self.audit_system(system, integrator, topology, metadata)
        self.simulation(topology, system, integrator, progress)
        try:
            self.sim.context.loadCheckpoint((path / "checkpoint.chk").read_bytes())
        except Exception as exc:
            raise RuntimeError(f"Native checkpoint incompatible or corrupt: {path / 'checkpoint.chk'}. "
                               "Resume requires OpenMM 8.3.1 and compatible platform/hardware, "
                               "System, Integrator and random state; no XML/velocity/RNG reset fallback is allowed") from exc
        if int(self.sim.currentStep) != progress["state"]["simulation_step"]:
            raise ValueError("Checkpoint step differs from committed progress")
        if not math.isclose(self.sim.context.getParameter(RESTRAINT), progress["restraint_k_kj_mol_nm2"]):
            raise ValueError("Checkpoint restraint parameter mismatch")
        _, state = self.full_state()
        if (not math.isclose(state['time_ps'], progress['state']['time_ps'], rel_tol=0, abs_tol=1e-6)
                or state['barostat_frequency'] != progress['barostat_frequency']):
            raise ValueError("Native checkpoint time/barostat differs from committed progress")

    def equil_snapshot(self, progress):
        root = self.out / "equilibration"
        index = len(list(root.glob("equil_[0-9][0-9][0-9][0-9][0-9][0-9]")))
        partial = root / (f".equil_{index:06d}.partial_" + self.attempt.name)
        partial.mkdir()
        progress = self.snapshot(partial, progress)
        target = root / f"equil_{index:06d}"
        publish(partial, target)
        self.announce(progress)
        return progress

    def equilibrate(self, progress):
        if progress["phase"] == "MINIMIZE":
            if STOP_SIGNAL:
                return progress
            self.sim.minimizeEnergy(maxIterations=1000)
            self.sim.context.applyVelocityConstraints(1e-5)
            progress = self.equil_snapshot(dict(progress, status="EQUILIBRATING",
                                                phase=PHASES[0][0], phase_steps=0))
        if (progress["phase"] == "NVT_RESTRAINED" and progress["phase_steps"] == 0
                and not progress.get("thermalized_after_minimization", False)):
            seed = (self.task["seed"] + 2) % 2147483647 or 1
            self.sim.context.setVelocitiesToTemperature(300 * self.unit.kelvin, seed)
            self.sim.context.applyVelocityConstraints(1e-5)
            progress = self.equil_snapshot(dict(progress, thermalized_after_minimization=True,
                velocity_initialization="Seeded 300 K velocities after minimization, before any NVT integration"))
        report = steps_for(self.manifest["report_ps"], 0.002)
        while progress["phase"] != "PRODUCTION" and not STOP_SIGNAL:
            phase_index = next(i for i, p in enumerate(PHASES) if p[0] == progress["phase"])
            phase, length, frequency, k = PHASES[phase_index]
            while progress["phase_steps"] < length and not STOP_SIGNAL:
                step = min(report, length - progress["phase_steps"])
                self.sim.step(step)
                progress = dict(progress, phase_steps=progress["phase_steps"] + step)
                if progress["phase_steps"] % 50000 == 0 or progress["phase_steps"] == length or STOP_SIGNAL:
                    progress = self.equil_snapshot(progress)
            if STOP_SIGNAL:
                break
            if phase_index + 1 == len(PHASES):
                progress = dict(progress, status="PRODUCTION_READY", phase="PRODUCTION", phase_steps=0,
                                production_origin_time_ps=EQUIL_STEPS * 0.002,
                                production_origin_step=EQUIL_STEPS)
                if int(self.sim.currentStep) != EQUIL_STEPS:
                    raise ValueError("Equilibration step accounting mismatch")
                partial = self.out / (".production_initial.partial_" + self.attempt.name)
                partial.mkdir()
                progress = self.snapshot(partial, progress, final_pdb=True)
                publish(partial, self.out / "production_initial")
                self.announce(progress)
                break
            name, _, frequency, k = PHASES[phase_index + 1]
            if self.barostat.getFrequency() != frequency:
                self.barostat.setFrequency(frequency)
                self.sim.context.reinitialize(preserveState=True)
            self.sim.context.setParameter(RESTRAINT, k)
            progress = self.equil_snapshot(dict(progress, phase=name, phase_steps=0,
                                                barostat_frequency=frequency,
                                                restraint_k_kj_mol_nm2=k))
        return progress

    def production(self, progress, chunks):
        report = steps_for(self.manifest["report_ps"], 0.002)
        chunk_steps = steps_for(self.manifest["chunk_ns"] * 1000, 0.002)
        index = len(chunks)
        while progress["production_steps"] < self.target and not STOP_SIGNAL:
            start = progress["production_steps"]
            end = min((start // chunk_steps + 1) * chunk_steps, self.target)
            partial = self.out / "chunks" / (f".chunk_{index:06d}.partial_" + self.attempt.name)
            partial.mkdir()
            xyz, times, boxes, steps = [], [], [], []
            count = start
            while count < end:
                self.sim.step(report)
                count += report
                state = self.sim.context.getState(getPositions=True, enforcePeriodicBox=False)
                pos = np.asarray(state.getPositions(asNumpy=True).value_in_unit(self.unit.nanometer))[:self.protein_atom_count]
                box = np.asarray(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(self.unit.nanometer))
                if not np.isfinite(pos).all() or not np.isfinite(box).all():
                    raise FloatingPointError("Nonfinite trajectory frame")
                xyz.append(pos.astype(np.float32))
                times.append(float(state.getTime().value_in_unit(self.unit.picosecond)))
                boxes.append(box)
                steps.append(int(self.sim.currentStep))
                if STOP_SIGNAL:
                    break
            frame_steps = np.asarray(steps, dtype=np.int64)
            if not np.array_equal(frame_steps, EQUIL_STEPS + np.arange(start + report, count + 1, report)):
                raise ValueError("Production frame step sequence mismatch")
            write_npz(partial / "frames.npz", xyz_nm=np.asarray(xyz, dtype=np.float32),
                      time_ps=np.asarray(times, dtype=np.float64),
                      production_time_ps=(frame_steps - EQUIL_STEPS).astype(np.float64) * 0.002,
                      box_vectors_nm=np.asarray(boxes, dtype=np.float64), step=frame_steps)
            _, log = self.full_state()
            if log["restraint_k_kj_mol_nm2"] != 0 or log["barostat_frequency"] != 25:
                raise ValueError("Production must be unrestrained NPT")
            write_bytes(partial / "checkpoint.chk", self.sim.context.createCheckpoint())
            progress = dict(progress, status="PRODUCTION", phase="PRODUCTION", chunk_index=index,
                            production_step_start=start, production_steps=count,
                            production_ns=count * 0.002 / 1000, frame_count=len(times),
                            chunk_reason="SIGNAL" if STOP_SIGNAL else "TARGET" if count == self.target else "CHUNK",
                            restraint_k_kj_mol_nm2=0.0, barostat_frequency=25, state=log,
                            frame_schema=1, attempt_id=self.attempt.name)
            write_json(partial / "progress.json", progress)
            publish(partial, self.out / "chunks" / f"chunk_{index:06d}")
            self.announce(progress)
            index += 1
        return progress

    def execute(self):
        import openmm as mm
        from openmm import app, unit
        self.mm, self.app, self.unit = mm, app, unit
        self.software = dict(openmm=mm.__version__, python=sys.version, numpy=np.__version__,
                             os=host_platform.platform(), executable=sys.executable,
                             worker=str(Path(__file__).resolve()))
        self.account["software"] = self.software
        if mm.__version__ != "8.3.1":
            raise ValueError("Use OpenMM 8.3.1")
        self.account["selected_platform"] = self.args.platform
        self.account["selected_device_index"] = self.args.device_index
        for name in ("chunks", "equilibration"):
            (self.out / name).mkdir(exist_ok=True)
        self.import_legacy()
        prepared = self.out / "prepared"
        if prepared.exists() and read_json(prepared / "config.json") != self.config:
            raise ValueError("Manifest task/protocol/commit differs from the original prepared system")
        if prepared.exists():
            metadata = read_json(prepared/'metadata.json')
            mapping = read_json(prepared/'atom_mapping.json')
            self.protein_atom_count = metadata['protein_atom_count']
            if (mapping['protein_atom_indices'] != list(range(self.protein_atom_count))
                    or len(mapping['atoms']) != self.protein_atom_count
                    or mapping['n_residues'] != SYSTEM_LENGTHS[self.task['system']]
                    or len(mapping['ca_indices']) != SYSTEM_LENGTHS[self.task['system']]):
                raise ValueError("Prepared protein/CA mapping mismatch")
        elif any((self.out/'chunks').iterdir()) or (self.out/'production_initial').exists():
            raise ValueError("Committed outputs exist without their original prepared inputs")
        chunks, latest = self.committed_chunks()
        current = latest[1]["production_steps"] if latest else 0
        maximum = steps_for(self.manifest["production_ns"] * 1000, 0.002)
        stage_target = steps_for(self.args.target_ns * 1000, 0.002)
        self.target = (min(current + steps_for(self.config['protocol']['pilot_ns'] * 1000, 0.002), stage_target)
                       if self.args.mode == "pilot" else stage_target)
        self.account.update(initial_committed_production_steps=current,
                            target_production_steps=self.target,
                            target_production_ns=self.target * 0.002 / 1000,
                            pilot_semantics="Additional pilot_ns from latest committed production, capped at --target-ns")
        partials = sorted(str(p.relative_to(self.out)) for parent in (self.out, self.out/'chunks', self.out/'equilibration', self.out/'final_states')
                          if parent.is_dir() for p in parent.iterdir() if re.fullmatch(r'\..*\.partial_.*', p.name))
        self.account["ignored_retained_partial_directories"] = partials
        self.update_account("RUNNING")
        if latest:
            path, progress = latest
            if not prepared.exists():
                raise ValueError("Chunks exist without original prepared inputs")
            self.restore(path, progress)
        elif (self.out / "production_initial").exists():
            path = self.out / "production_initial"
            progress = read_json(path / "progress.json")
            self.restore(path, progress)
        elif prepared.exists():
            snapshots = sorted((self.out / "equilibration").glob("equil_[0-9][0-9][0-9][0-9][0-9][0-9]"))
            path = snapshots[-1] if snapshots else prepared
            progress = read_json(path / "progress.json")
            self.restore(path, progress)
        else:
            progress = self.initialize()
        self.announce(progress)
        if progress["phase"] != "PRODUCTION":
            progress = self.equilibrate(progress)
        if progress["phase"] == "PRODUCTION":
            progress = self.production(progress, chunks)
        reached = progress["production_steps"] >= self.target and progress["phase"] == "PRODUCTION"
        status = ('COMPLETE' if progress['production_steps'] >= maximum else 'STAGE_COMPLETE'
                  if progress['production_steps'] >= steps_for(100000, 0.002) else 'PILOT_READY') if reached else 'INTERRUPTED'
        if reached:
            final_root = self.out / "final_states"
            final_root.mkdir(exist_ok=True)
            target = final_root / f"{progress['production_steps']:012d}_{self.attempt.name}"
            partial = final_root / ("." + target.name + ".partial_" + self.attempt.name)
            partial.mkdir()
            final_progress = self.snapshot(partial, dict(progress, status=status), final_pdb=True)
            publish(partial, target)
            progress = dict(final_progress, final_state_directory=str(target))
        progress = dict(progress, status=status, target_production_steps=self.target,
                        target_production_ns=self.target * 0.002 / 1000, signal=STOP_SIGNAL or None)
        self.announce(progress)
        write_json(self.attempt / "result.json", progress)
        write_json(self.out / "result.json", progress)
        return 0 if reached else 128 + (STOP_SIGNAL or signal.SIGTERM)


def task_accounting(out):
    records = [read_json(p) for p in sorted((out / "attempts").glob("*/account.json"))]
    write_json(out / "accounting.json", dict(schema=1, updated_utc=utc(), attempts=records,
               total_recorded_wall_seconds=sum(r.get("elapsed_wall_seconds", 0) for r in records),
               total_recorded_cpu_seconds=sum(r.get("process_cpu_seconds", 0) for r in records),
               total_recorded_assigned_gpu_seconds=sum(r.get("assigned_gpu_seconds", 0) for r in records),
               scope="This explicit task only; no old shared budget or ledger is read or written",
               limitation="A killed attempt retains its last flushed counters; elapsed time after that is unknown"))


def acquire_lock(handle):
    if os.name == "nt":
        import msvcrt
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(" ")
            handle.flush()
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise BlockingIOError("Another worker holds the task lock") from exc
    else:
        import fcntl
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


def main(argv=None):
    for name in ('SIGTERM', 'SIGINT', 'SIGUSR1'):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), request_stop)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--task", type=int, required=True)
    parser.add_argument("--mode", choices=("pilot", "run"), default="run")
    parser.add_argument("--target-ns", choices=(100, 500), type=int, default=500)
    parser.add_argument("--platform", choices=("CUDA", "OpenCL", "CPU", "Reference"), required=True)
    parser.add_argument("--device-index", default="0")
    parser.add_argument("--precision", choices=("single", "mixed", "double"), default="mixed")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    manifest = read_json(args.manifest)
    task, config = validate(manifest, args.task)
    out = Path(manifest["output_root"]) / f"task_{args.task:02d}"
    for item in manifest['tasks']:
        if item.get('legacy_task_dir') is not None:
            source = Path(item['legacy_task_dir']).resolve()
            destination = out.resolve()
            if destination == source or source in destination.parents or destination in source.parents:
                raise ValueError("Output task directory overlaps a legacy source; source must remain read-only")
    destination = out.resolve()
    for name in ('attempts', 'worker.lock', 'progress.json', 'result.json', 'accounting.json',
                 'exception.json', 'chunks', 'equilibration', 'prepared', 'legacy_import', 'final_states'):
        child = (out/name).resolve()
        if child != destination and destination not in child.parents:
            raise ValueError(f"Writable output namespace escapes this task directory: {out/name}")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "worker.lock").open("a+") as lock:
        try:
            acquire_lock(lock)
        except BlockingIOError:
            print("Another worker already holds this task lock", file=sys.stderr)
            return 75
        attempt = out / "attempts" / (dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S")
                                      + f"_{os.getpid()}_" + uuid.uuid4().hex[:8])
        attempt.mkdir(parents=True)
        worker = None
        try:
            worker = Worker(args, manifest, task, config, out, attempt)
            code = worker.execute()
            worker.update_account(worker.progress["status"])
            return code
        except Exception as exc:
            failure = dict(schema=1, status="FAILED", utc=utc(), attempt_id=attempt.name,
                           task_id=args.task, error_type=type(exc).__name__, error=str(exc),
                           traceback=traceback.format_exc(), manifest=str(args.manifest),
                           last_progress=worker.progress if worker else None,
                           checkpoint_policy="Emergency and partial outputs are retained but never credited on resume")
            if worker and worker.sim:
                try:
                    write_bytes(attempt / "emergency_uncommitted.chk", worker.sim.context.createCheckpoint())
                    failure["emergency_checkpoint"] = str(attempt / "emergency_uncommitted.chk")
                except Exception as checkpoint_error:
                    failure["emergency_checkpoint_error"] = str(checkpoint_error)
            write_json(attempt / "failure.json", failure)
            write_json(attempt / "result.json", failure)
            write_json(out / "exception.json", failure)
            write_json(out / "result.json", failure)
            if worker:
                worker.update_account("FAILED")
                write_json(out / "progress.json", dict(worker.progress, status="FAILED",
                                                        failure_file=str(attempt / "failure.json")))
            else:
                write_json(attempt / "account.json", dict(status="FAILED", task_id=args.task,
                           attempt_id=attempt.name, elapsed_wall_seconds=time.monotonic() - WALL_START,
                           process_cpu_seconds=time.process_time() - CPU_START,
                           assigned_gpu_seconds=(time.monotonic() - WALL_START) * int(args.platform in ("CUDA", "OpenCL")),
                           gpu_assigned_count=int(args.platform in ("CUDA", "OpenCL")), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                           slurm={k: v for k, v in os.environ.items() if k.startswith("SLURM_")}))
            print(failure["traceback"], file=sys.stderr, flush=True)
            return 1
        finally:
            task_accounting(out)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        print(json.dumps(dict(status="FAILED_BEFORE_TASK_SETUP", traceback=traceback.format_exc())),
              file=sys.stderr, flush=True)
        raise SystemExit(1)
