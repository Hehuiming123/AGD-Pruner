#!/usr/bin/env python3
import argparse
import os
import time
import urllib.request


def head_size(url: str, timeout: int) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return int(r.headers["Content-Length"])


def download_range(url: str, start: int, end: int, timeout: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--chunk_mb", type=int, default=8)
    parser.add_argument("--retries", type=int, default=20)
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    total = head_size(args.url, args.timeout)
    chunk = args.chunk_mb * 1024 * 1024
    tmp = args.output + ".part"
    done = os.path.getsize(tmp) if os.path.exists(tmp) else 0
    if done > total:
        done = 0

    t0 = time.time()
    with open(tmp, "ab") as f:
        pos = done
        while pos < total:
            end = min(pos + chunk, total) - 1
            for attempt in range(1, args.retries + 1):
                try:
                    data = download_range(args.url, pos, end, args.timeout)
                    expected = end - pos + 1
                    if len(data) != expected:
                        raise RuntimeError(f"short range {pos}-{end}: got {len(data)} expected {expected}")
                    f.write(data)
                    f.flush()
                    os.fsync(f.fileno())
                    pos = end + 1
                    mb = pos / (1024 * 1024)
                    speed = mb / max(time.time() - t0, 1e-6)
                    print(f"[range-download] {mb:.1f}/{total/(1024*1024):.1f} MiB speed={speed:.2f} MiB/s", flush=True)
                    break
                except Exception as exc:
                    print(f"[range-download] retry {attempt}/{args.retries} for {pos}-{end}: {exc}", flush=True)
                    time.sleep(min(60, 2 * attempt))
            else:
                raise RuntimeError(f"failed to download range {pos}-{end}")
    os.replace(tmp, args.output)
    print(f"[range-download] done {args.output} bytes={total}", flush=True)


if __name__ == "__main__":
    main()
