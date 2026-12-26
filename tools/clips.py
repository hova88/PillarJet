"""Acquire pinned official demo data. No raw frames are shipped with PillarJet."""

import argparse
import hashlib
import shutil
import subprocess
import tarfile
from pathlib import Path

from .mini import convert
from .waymo_clip import waymo

SOURCES = {
    "waymo": (
        "maps.tfrecord",
        "https://raw.githubusercontent.com/waymo-research/waymo-open-dataset/99a4cb3ff07e2fe06c2ce73da001f850f628e45a/tutorial/frames_with_maps.tfrecord",
        "3d8c565c6522e6c84d2fe7d7f9c85ef70363e0a7c7791c3d9859e414ba13309b",
    ),
    "nuscenes": (
        "mini.tgz",
        "https://www.nuscenes.org/data/v1.0-mini.tgz",
        "943037abbb3b26b3070dc76504a43eb440503b00baf9ac2f1538d9c03fc9298f",
    ),
}


def download(key):
    name, url, digest = SOURCES[key]
    file = Path("data/sources") / name
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file if file.exists() else file.with_suffix(".part")
    if tmp != file:
        print("Downloading", url, flush=True)
        subprocess.run(
            [
                "curl",
                "-fL",
                "--retry",
                "3",
                "--connect-timeout",
                "20",
                url,
                "-o",
                str(tmp),
            ],
            check=True,
        )
    sha = hashlib.sha256()
    with tmp.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            sha.update(chunk)
    if sha.hexdigest() != digest:
        raise ValueError("SHA-256 mismatch for " + str(tmp))
    if tmp != file:
        tmp.replace(file)
    return file


def extract(file, root):
    with tarfile.open(file, "r|gz") as archive:
        for member in archive:
            path = Path(member.name)
            if not member.isfile() or ".." in path.parts or path.is_absolute():
                continue
            if path.parent not in (Path("samples/LIDAR_TOP"), Path("v1.0-mini")):
                continue
            dest = root / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as f, dest.open("wb") as out:
                shutil.copyfileobj(f, out)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("dataset", choices=["waymo", "nuscenes", "both"])
    a.add_argument(
        "--mini-root", type=Path, help="Use an already extracted official mini split"
    )
    args = a.parse_args()
    if args.dataset != "nuscenes":
        print(
            "Waymo tutorial frames for local research. See https://waymo.com/open/terms/"
        )
        waymo(download("waymo"), Path("data/demo/waymo"))
    if args.dataset != "waymo":
        print("nuScenes mini research data. See https://www.nuscenes.org/terms-of-use")
        root = args.mini_root or Path("data/sources/nuscenes")
        if not args.mini_root:
            extract(download("nuscenes"), root)
        convert(root, Path("data/demo/nuscenes"), [])


if __name__ == "__main__":
    main()
