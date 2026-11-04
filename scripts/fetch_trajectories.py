"""Download selected public trajectory ZIPs; defaults to metadata listing only."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

RECORD_ID = "23895045"
API = "https://zenodo.org/api/records/" + RECORD_ID


def _get(url):
    return urlopen(Request(url, headers={"User-Agent": "protein-backbone-elasticity/trajectory-fetch"}), timeout=120)


def fetch(data_root, *, names=(), download_all=False, overwrite=False):
    """Return remote file metadata; download only explicit names or --all.

    Complete files are atomically renamed from .part after length/checksum
    verification. Existing files are reused only if byte count and MD5 agree.
    """
    with _get(API) as response:
        record = json.load(response)
    files = {f["key"]: f for f in record["files"] if f["key"].endswith(".zip")}
    chosen = list(files) if download_all else list(names)
    unknown = set(chosen)-files.keys()
    if unknown:
        raise ValueError("Unknown trajectory ZIPs: " + ", ".join(sorted(unknown)))
    root = Path(data_root)
    if chosen:
        root.mkdir(parents=True, exist_ok=True)
    for name in chosen:
        if Path(name).name != name or "/" in name or "\\" in name:
            raise ValueError("Unsafe filename")
        metadata = files[name]
        checksum = metadata["checksum"]
        algorithm, expected = checksum.split(":", 1)
        if algorithm != "md5":
            raise ValueError("Unsupported Zenodo checksum algorithm: " + algorithm)
        target = root / name
        if target.exists() and not overwrite:
            digest = hashlib.md5()
            with target.open("rb") as stream:
                for block in iter(lambda: stream.read(1024*1024), b""):
                    digest.update(block)
            if target.stat().st_size == metadata["size"] and digest.hexdigest() == expected:
                continue
            raise FileExistsError(f"Existing file differs from Zenodo: {target}; use --overwrite")
        partial = root / (name + ".part")
        digest = hashlib.md5()
        size = 0
        link = metadata["links"].get("self") or metadata["links"]["download"]
        with _get(link) as response, partial.open("wb") as stream:
            while True:
                block = response.read(1024*1024)
                if not block:
                    break
                stream.write(block)
                digest.update(block)
                size += len(block)
        if size != metadata["size"] or digest.hexdigest() != expected:
            raise ValueError(f"Incomplete or corrupt download retained at {partial}")
        partial.replace(target)
    return [{"name": k, "bytes": v["size"], "checksum": v["checksum"]} for k, v in sorted(files.items())]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--name", action="append", default=[])
    parser.add_argument("--all", action="store_true", dest="download_all")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    files = fetch(args.data_root, names=args.name, download_all=args.download_all, overwrite=args.overwrite)
    print(json.dumps(files, indent=2))


if __name__ == "__main__":
    main()
