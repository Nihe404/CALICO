"""Download the public Kelmarsh wind-farm SCADA data (2019, CC-BY-4.0, Zenodo record 16807551).

    python -m calico.wind.download                 # -> data/kelmarsh/scada2019/Turbine_Data_Kelmarsh_*.csv

Only the six `Turbine_Data_*.csv` files (about 0.8 GB unpacked) are extracted from the 311 MB archive.
"""
from __future__ import annotations

import argparse
import hashlib
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
URL = "https://zenodo.org/api/records/16807551/files/Kelmarsh_SCADA_2019_3085.zip/content"
MD5 = "14348a1572b722e1be10e53cd145c39a"


def md5(path, block=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data" / "kelmarsh"))
    a = ap.parse_args()
    root = Path(a.data)
    root.mkdir(parents=True, exist_ok=True)
    zpath = root / "Kelmarsh_SCADA_2019_3085.zip"
    if not zpath.exists() or md5(zpath) != MD5:
        print(f"downloading {URL}", flush=True)
        req = urllib.request.Request(URL, headers={"User-Agent": "calico-reproduction/1.0"})
        with urllib.request.urlopen(req) as r, open(zpath, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
    assert md5(zpath) == MD5, "checksum mismatch, delete the archive and retry"
    out = root / "scada2019"
    out.mkdir(exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            if Path(name).name.startswith("Turbine_Data_Kelmarsh_"):
                (out / Path(name).name).write_bytes(z.read(name))
    print(f"extracted {len(list(out.glob('Turbine_Data_*.csv')))} turbine files to {out}")


if __name__ == "__main__":
    main()
