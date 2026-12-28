"""Fetch a PhysioNet dataset from its official open S3 mirror, checking every file's SHA-256.

physionet.org itself can be very slow. The checksums come from physionet.org, the bytes from the mirror.
"""
import argparse, hashlib, os, re, shutil, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MIRROR = "https://physionet-open.s3.amazonaws.com"
SETS = {"sleep-edf": ("sleep-edfx/1.0.0", r"sleep-cassette/SC4.*\.edf$"),
        "hmc": ("hmc-sleep-staging/1.1", r"recordings/SN\d+(_sleepscoring)?\.edf$")}
MIN_FREE_GB = 4


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(url, dest, digest, tries=6):
    if dest.exists() and sha256(dest) == digest:
        return "already here"
    part = dest.with_name(dest.name + ".part")
    for k in range(tries):
        try:
            if shutil.disk_usage(dest.parent).free < MIN_FREE_GB * 1e9:
                raise SystemExit("Stopped: disk almost full")
            with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            if sha256(part) != digest:
                raise OSError("checksum mismatch")
            os.replace(part, dest)                 # a file with its final name is always complete
            return "downloaded"
        except OSError as e:
            error = e; time.sleep(5 * (k + 1))
    return f"FAILED: {error}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=SETS)
    p.add_argument("--folder", required=True)
    p.add_argument("--connections", type=int, default=8)
    a = p.parse_args()
    root, pattern = SETS[a.dataset]
    out = Path(a.folder); out.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"https://physionet.org/files/{root}/SHA256SUMS.txt", timeout=60) as r:
        listed = [line.split(maxsplit=1) for line in r.read().decode().splitlines() if line.strip()]
    files = [(d, f.strip()) for d, f in listed if re.search(pattern, f)]
    # sort by recording, annotations first, so a signal never arrives without its labels
    files.sort(key=lambda t: (re.search(r"SC4\d{3}|SN\d+", t[1]).group(), "PSG" in t[1] or "scoring" not in t[1] and "Hyp" not in t[1]))
    with ThreadPoolExecutor(a.connections) as pool:
        jobs = [(f, pool.submit(fetch, f"{MIRROR}/{root}/{f}", out / Path(f).name, d)) for d, f in files]
        results = []
        for f, j in jobs:
            results.append(j.result()); print(f, results[-1], flush=True)
    bad = sum(r.startswith("FAILED") for r in results)
    print(f"{len(files)} files listed, {len(files) - bad} verified, {bad} failed")
    raise SystemExit(bad > 0)


if __name__ == "__main__":
    main()
