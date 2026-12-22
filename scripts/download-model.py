#!/usr/bin/env python3
"""
Zero-dependency, parallel, resumable Hugging Face downloader for
Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw (~161 GiB).

Uses HTTP Range resumption, verifies exact file sizes, and issues
POSIX_FADV_DONTNEED every 64 MiB so downloading 161 GiB never pollutes
the Linux page cache or pushes active workloads into swap.
"""

import argparse
import concurrent.futures
import json
import os
import sys
import time
import urllib.request

DEFAULT_REPO = "Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw"
CHUNK = 16 * 1024 * 1024


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def make_headers(extra=None):
    h = {"User-Agent": "Strata-NemoChonk-EXL3-V100/1.0"}
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        h["Authorization"] = f"Bearer {tok.strip()}"
    if extra:
        h.update(extra)
    return h


def sort_key(s):
    fn = s["rfilename"]
    if not fn.endswith(".safetensors"):
        return (0, fn)
    if "00001-of-" in fn:
        return (1, fn)
    if "model-mtp" in fn:
        return (2, fn)
    return (3, fn)


def download_one(repo: str, out_dir: str, item: dict):
    rfn = item["rfilename"]
    expected = item.get("size", 0)
    dst = os.path.join(out_dir, rfn)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst) and expected > 0 and os.path.getsize(dst) == expected:
        return (rfn, expected, 0.0, "cached")

    part = dst + ".part"
    url = f"https://huggingface.co/{repo}/resolve/main/{rfn}"
    for attempt in range(8):
        try:
            have = os.path.getsize(part) if os.path.exists(part) else 0
            if expected > 0 and have > expected:
                os.remove(part)
                have = 0
            extra = {"Range": f"bytes={have}-"} if have > 0 else None
            t0 = time.time()
            req = urllib.request.Request(url, headers=make_headers(extra))
            with urllib.request.urlopen(req, timeout=60) as resp:
                code = resp.getcode()
                mode = "ab" if (have > 0 and code == 206) else "wb"
                if mode == "wb":
                    have = 0
                with open(part, mode) as f:
                    fd = f.fileno()
                    written_since_advise = 0
                    while True:
                        buf = resp.read(CHUNK)
                        if not buf:
                            break
                        f.write(buf)
                        have += len(buf)
                        written_since_advise += len(buf)
                        if written_since_advise >= 64 * 1024 * 1024:
                            f.flush()
                            if hasattr(os, "posix_fadvise"):
                                try:
                                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                                except OSError:
                                    pass
                            written_since_advise = 0
                    f.flush()
                    if hasattr(os, "posix_fadvise"):
                        try:
                            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                        except OSError:
                            pass
            if expected > 0 and os.path.getsize(part) != expected:
                raise RuntimeError(f"size mismatch {os.path.getsize(part)} != {expected}")
            os.replace(part, dst)
            dt = max(time.time() - t0, 1e-3)
            log(f"DONE {rfn} ({expected / (1024**2):.1f} MiB in {dt:.1f}s)")
            return (rfn, expected, dt, "ok")
        except Exception as e:
            log(f"RETRY {rfn} attempt {attempt + 1}/8: {e}")
            time.sleep(min(2 ** attempt, 15))
    raise RuntimeError(f"Failed to download {rfn} after 8 retries")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=DEFAULT_REPO, help="Hugging Face model repository ID")
    ap.add_argument("--out-dir", required=True, help="Destination directory for model files")
    ap.add_argument("--workers", type=int, default=4, help="Parallel shard download threads (default: 4)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    api_url = f"https://huggingface.co/api/models/{args.repo}?blobs=true"
    req = urllib.request.Request(api_url, headers=make_headers())
    with urllib.request.urlopen(req, timeout=30) as r:
        meta = json.loads(r.read().decode("utf-8"))

    siblings = meta.get("siblings", [])
    files = [
        s for s in sorted(siblings, key=sort_key)
        if not s["rfilename"].startswith("assets/") and not s["rfilename"].startswith(".")
    ]
    total_bytes = sum(s.get("size", 0) for s in files)
    log(f"Repo: {args.repo} | {len(files)} files ({total_bytes / (1024**3):.2f} GiB) -> {args.out_dir}")

    small = [f for f in files if not f["rfilename"].endswith(".safetensors")]
    large = [f for f in files if f["rfilename"].endswith(".safetensors")]

    for s in small:
        download_one(args.repo, args.out_dir, s)

    t_start = time.time()
    done_bytes = sum(s.get("size", 0) for s in small)
    dl_bytes = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {ex.submit(download_one, args.repo, args.out_dir, item): item for item in large}
        for fut in concurrent.futures.as_completed(futs):
            rfn, sz, dt, status = fut.result()
            done_bytes += sz
            if status != "cached":
                dl_bytes += sz
            elapsed = max(time.time() - t_start, 1e-3)
            pct = 100.0 * done_bytes / max(total_bytes, 1)
            rate = (dl_bytes / (1024**2)) / elapsed
            if status == "cached":
                log(f"CACHED {rfn} ({pct:.1f}%)")
            else:
                log(f"PROGRESS {pct:.1f}% ({done_bytes / (1024**3):.2f}/{total_bytes / (1024**3):.2f} GiB, avg {rate:.1f} MiB/s)")

    log("All model files downloaded and verified!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
