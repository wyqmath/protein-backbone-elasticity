"""Acquire only official reference parameters and BackboneDBN source; no trajectories."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

FB5_URL = "https://journals.plos.org/ploscompbiol/article/file?id=10.1371/journal.pcbi.0020131.sd001&type=supplementary"
UPSTREAM = "https://downloads.sourceforge.net/project/phaistos/BackboneDBN/{version}/backboneDBN-{version}.tar.gz"
FB5_NAME = "journal.pcbi.0020131.sd001.txt"
TORUS_NAME = "parameters_torus_2008.txt"


def default_cache():
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "protein-backbone-elasticity/references"


def download(url, destination):
    request = Request(url, headers={"User-Agent": "protein-backbone-elasticity-reference-setup/1"})
    with urlopen(request, timeout=120) as response, destination.open("xb") as stream:
        shutil.copyfileobj(response, stream, length=65536)


def extract_source(archive, destination, version):
    """Extract regular files/directories under one known root; reject links and traversal."""
    expected = f"backboneDBN-{version}"
    with tarfile.open(archive, "r:gz") as bundle:
        for member in bundle:
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts or not path.parts or path.parts[0] != expected:
                raise ValueError(f"Unexpected archive path: {member.name}")
            if "\\" in member.name or ":" in member.name:
                raise ValueError("Archive path is not portable")
            target = destination.joinpath(*path.parts)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.extractfile(member) as inp, target.open("xb") as out:
                    shutil.copyfileobj(inp, out, length=65536)
                target.chmod(member.mode & 0o777)
            else:
                raise ValueError(f"Unsupported archive member: {member.name}")
    return destination / expected


def acquire(args):
    cache = args.cache_dir.expanduser().absolute()
    configured = os.environ.get("BACKBONE_ELASTICITY_REFERENCE_DATA")
    data = (args.data_dir or (Path(configured) if configured else cache / "data")).expanduser().absolute()
    cache.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    receipt = {"retrieved_utc": datetime.now(timezone.utc).isoformat(), "files": {}}
    selected = {"fb5", "torus", "library"} if args.only == "all" else {args.only}
    targets = {"fb5": data / FB5_NAME, "torus": data / TORUS_NAME,
               "library": cache / "backboneDBN-0.24"}
    for name in selected:
        if targets[name].exists():
            raise FileExistsError(f"Already exists; preserve or select another destination: {targets[name]}")
    with tempfile.TemporaryDirectory(prefix="reference-acquisition-", dir=cache) as temporary:
        work = Path(temporary)
        if "fb5" in selected:
            downloaded = work / FB5_NAME
            if args.fb5_file:
                shutil.copyfile(args.fb5_file, downloaded)
            else:
                download(FB5_URL, downloaded)
            xml = ET.parse(downloaded).getroot()
            if xml.findtext("Size") != "75" or xml.find("FB5_Emission") is None:
                raise ValueError("FB5 download is not the 75-state Dataset S1 XML")
            with targets["fb5"].open("xb") as out, downloaded.open("rb") as inp:
                shutil.copyfileobj(inp, out, length=65536)
            receipt["files"][FB5_NAME] = {"source_url": FB5_URL, "citation": "10.1371/journal.pcbi.0020131",
                                          "identity": "published_2006_Dataset_S1", "bytes": downloaded.stat().st_size}
        if "torus" in selected:
            archive = args.torus_archive
            if archive is None:
                archive = work / "backboneDBN-0.23.tar.gz"
                download(UPSTREAM.format(version="0.23"), archive)
            unpacked = extract_source(archive, work / "v023", "0.23")
            parameters = unpacked / "parameters/parameters_torus.txt"
            text = parameters.read_text(encoding="utf-8")
            if "#DOUBLE_55x55_DISCRETE_HIDDEN_TRANSITION" not in text or "#DOUBLE_55x3_TORUS_TORUS_KAPPA" not in text:
                raise ValueError("Expected complete published 55-state Torus parameters from version 0.23")
            with targets["torus"].open("xb") as out, parameters.open("rb") as inp:
                shutil.copyfileobj(inp, out, length=65536)
            # Retain the source release and every upstream notice without selecting a new license.
            archives = cache / "archives"
            archives.mkdir(exist_ok=True)
            archive_copy = archives / "backboneDBN-0.23.tar.gz"
            if not archive_copy.exists():
                shutil.copyfile(archive, archive_copy)
            receipt["files"][TORUS_NAME] = {"source_url": UPSTREAM.format(version="0.23"),
                "archive_member": "backboneDBN-0.23/parameters/parameters_torus.txt",
                "identity": "published_2008_55_state", "citation": "10.1073/pnas.0801715105",
                "bytes": parameters.stat().st_size}
        if "library" in selected:
            archive = args.library_archive
            if archive is None:
                archive = work / "backboneDBN-0.24.tar.gz"
                download(UPSTREAM.format(version="0.24"), archive)
            unpacked = extract_source(archive, work / "v024", "0.24")
            for name in ("configure", "COPYING", "COPYING.LESSER", "src/backboneDBN_torus.h", "src/backboneDBN_fb5.h"):
                if not (unpacked / name).is_file():
                    raise ValueError(f"Incomplete BackboneDBN 0.24 source: {name}")
            shutil.copytree(unpacked, targets["library"])
            receipt["files"]["backboneDBN-0.24"] = {"source_url": UPSTREAM.format(version="0.24"),
                                                    "identity": "original_0.24_source_unmodified"}
    # Separate receipts retain earlier setup records when acquisitions are split.
    name = "source_receipt_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json"
    (cache / name).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"data_directory": str(data), "source_directory": str(targets["library"]),
                      "receipt": str(cache / name), "acquired": sorted(selected)}, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("all", "fb5", "torus", "library"), default="all")
    parser.add_argument("--cache-dir", type=Path, default=default_cache())
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--fb5-file", type=Path, help="Offline original Dataset S1 XML")
    parser.add_argument("--torus-archive", type=Path, help="Offline official BackboneDBN 0.23 tar.gz")
    parser.add_argument("--library-archive", type=Path, help="Offline official BackboneDBN 0.24 tar.gz")
    acquire(parser.parse_args(argv))


if __name__ == "__main__":
    main()
