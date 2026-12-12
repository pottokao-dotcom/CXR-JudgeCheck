#!/usr/bin/env python3
"""Fetch and verify the 315 NIH ChestX-ray14 images used by this exam.

Default: pull only the needed files out of the remote zips with HTTP range
requests (about 130 MB instead of the full 40+ GB). Alternative: --zip-dir with
the official NIH zips images_001.zip ... images_012.zip. Standard library only.
"""
import argparse, hashlib, io, json, os, struct, sys, time, urllib.request, zipfile, zlib
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # repository root
MIRROR = ("https://huggingface.co/datasets/alkzar90/NIH-Chest-X-ray-dataset"
          "/resolve/main/data/images/images_%03d.zip")
UA = "python-urllib-range-reader"
NOTICE = """Data: NIH ChestX-ray14, provided by the NIH Clinical Center.
  Official download: https://nihcc.app.box.com/v/ChestXray-NIHCC
  Please cite: Wang X. et al., "ChestX-ray8: Hospital-scale Chest X-ray Database
  and Benchmarks ...", CVPR 2017.
Default mode reads the same files from a public mirror (Hugging Face); every
file is checked against the sha256 in exam_files.json. Use --zip-dir to read
the official NIH zips instead."""
STATS = {"bytes": 0}


def http_range(url, a, b, tries=6):
    """Return bytes a..b (inclusive) and the total size, retrying with backoff."""
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}", "User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.status != 206:
                    raise IOError(f"server ignored range request (HTTP {r.status})")
                data = r.read(); STATS["bytes"] += len(data)
                return data, int(r.headers["Content-Range"].split("/")[-1])
        except Exception as e:
            if k == tries - 1:
                raise
            print(f"  retry in {2 ** k}s ({type(e).__name__}: {e})", flush=True)
            time.sleep(2 ** k)


class RemoteFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests (used for the zip directory)."""
    def __init__(self, url):
        self.url, self.pos, self.size = url, 0, http_range(url, 0, 0)[1]
    def readable(self): return True
    seekable = readable
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = {0: 0, 1: self.pos, 2: self.size}[whence] + off
        return self.pos
    def readinto(self, buf):
        if self.pos >= self.size:
            return 0
        data = http_range(self.url, self.pos, min(self.size, self.pos + len(buf)) - 1)[0]
        buf[:len(data)] = data; self.pos += len(data)
        return len(data)


def remote_member(url, info):
    """Fetch one zip member with a single range request and decompress it."""
    end = info.header_offset + 30 + len(info.orig_filename.encode()) + 1024 + info.compress_size
    blob = http_range(url, info.header_offset, end - 1)[0]
    if blob[:4] != b"PK\x03\x04":
        raise IOError("bad local file header")
    n, m = struct.unpack("<HH", blob[26:30])
    raw = blob[30 + n + m: 30 + n + m + info.compress_size]
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise IOError(f"unsupported compression {info.compress_type}")
    data = raw if info.compress_type == zipfile.ZIP_STORED else zlib.decompressobj(-15).decompress(raw)
    if zlib.crc32(data) & 0xFFFFFFFF != info.CRC:
        raise IOError("CRC mismatch")
    return data


def sha256(data): return hashlib.sha256(data).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "img"), help="output folder (default: img/ at the repository root)")
    ap.add_argument("--zip-dir", help="folder with the official NIH images_0NN.zip files")
    ap.add_argument("--workers", type=int, default=4, help="parallel downloads (max 4)")
    args = ap.parse_args()
    print(NOTICE + "\n", flush=True)
    files = json.load(open(os.path.join(ROOT, "exam", "exam_files.json")))
    os.makedirs(args.out, exist_ok=True)
    def present(fn):
        p = os.path.join(args.out, fn)
        return os.path.exists(p) and sha256(open(p, "rb").read()) == files[fn]["sha256"]

    todo = [fn for fn in sorted(files) if not present(fn)]
    print(f"{len(files) - len(todo)} already present and verified, {len(todo)} to fetch", flush=True)
    by_zip = {}
    for fn in todo: by_zip.setdefault(files[fn]["zip"], []).append(fn)
    failed = {}

    def save(fn, data):
        if sha256(data) != files[fn]["sha256"]:
            raise IOError("sha256 mismatch")
        tmp = os.path.join(args.out, fn + ".part")
        with open(tmp, "wb") as f: f.write(data)
        os.replace(tmp, os.path.join(args.out, fn))

    for z in sorted(by_zip):
        names = by_zip[z]
        try:
            if args.zip_dir:
                path = os.path.join(args.zip_dir, "images_%03d.zip" % z)
                if not os.path.exists(path):
                    failed.update({fn: f"missing zip {os.path.basename(path)}" for fn in names})
                    print(f"images_{z:03d}.zip: not found, skipping {len(names)} files", flush=True)
                    continue
                with zipfile.ZipFile(path) as zf:
                    for fn in names:
                        try: save(fn, zf.read(files[fn]["member"]))
                        except Exception as e: failed[fn] = str(e)
            else:
                url = MIRROR % z
                with zipfile.ZipFile(io.BufferedReader(RemoteFile(url), 1 << 16)) as zf:
                    infos = {fn: zf.getinfo(files[fn]["member"]) for fn in names}

                def one(fn):
                    try: save(fn, remote_member(url, infos[fn]))
                    except Exception as e: failed[fn] = str(e)
                with ThreadPoolExecutor(max(1, min(4, args.workers))) as ex:
                    list(ex.map(one, names))
        except Exception as e:
            for fn in names: failed.setdefault(fn, f"images_{z:03d}.zip: {e}")
        print(f"images_{z:03d}.zip: {len(names) - sum(fn in failed for fn in names)}/{len(names)} ok", flush=True)

    ok = sum(present(fn) for fn in files)
    if not args.zip_dir: print(f"downloaded {STATS['bytes'] / 1e6:.1f} MB")
    print(f"{ok}/{len(files)} OK")
    for fn in sorted(failed): print(f"  FAILED {fn}: {failed[fn]}")
    sys.exit(0 if ok == len(files) and not failed else 1)


if __name__ == "__main__":
    main()
