"""Populate pinned RoboLab LFS objects from GitHub's media endpoint, checking each SHA-256.

The media endpoint avoids the slow signed-object route on some cloud networks.
Git's own LFS metadata remains the authority for both size and content hash.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time
from urllib.parse import quote
from urllib.request import urlopen


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkout", type=Path, required=True)
    p.add_argument("--commit", required=True)
    p.add_argument("--workers", type=int, default=24)
    args = p.parse_args()
    root = args.checkout.resolve()
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if head != args.commit:
        raise SystemExit(f"Checkout is {head}, expected {args.commit}")
    files = json.loads(subprocess.check_output(["git", "-C", str(root), "lfs", "ls-files", "--json"]))["files"]

    def fetch(item):
        name, sha, size = item["name"], item["oid"], item["size"]
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or len(sha) != 64:
            raise ValueError(f"Invalid LFS metadata: {name}")
        cache = root / ".git/lfs/objects" / sha[:2] / sha[2:4] / sha
        target = root / relative
        if not (cache.is_file() and cache.stat().st_size == size and digest(cache) == sha):
            cache.parent.mkdir(parents=True, exist_ok=True)
            partial = cache.with_suffix(".media-partial")
            url = f"https://media.githubusercontent.com/media/NVlabs/RoboLab/{head}/{quote(name)}"
            for attempt in range(5):
                try:
                    # Bypass intermediary caches that truncate large binary responses.
                    request_url = f"{url}?fast_rua_lfs={sha}&attempt={attempt}"
                    with urlopen(request_url, timeout=90) as response, partial.open("wb") as output:
                        shutil.copyfileobj(response, output, 1024 * 1024)
                    if partial.stat().st_size != size or digest(partial) != sha:
                        raise ValueError(f"LFS size/hash mismatch: {name}")
                    partial.replace(cache)
                    break
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(attempt + 1)
        if not (target.is_file() and target.stat().st_size == size and digest(target) == sha):
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + ".media-partial")
            shutil.copyfile(cache, temporary)
            temporary.replace(target)
        return name

    # Multiple paths can reference one LFS object. Fetch unique objects first so
    # workers never write the same cached object concurrently, then materialize aliases.
    unique, aliases = {}, []
    for item in files:
        if item["oid"] in unique:
            aliases.append(item)
        else:
            unique[item["oid"]] = item
    print(f"{len(files)} paths, {len(unique)} unique pinned LFS objects", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fetch, item) for item in unique.values()]
        for n, done in enumerate(as_completed(futures), 1):
            name = done.result()
            if n % 25 == 0 or n == len(futures):
                print(f"verified {n}/{len(futures)}: {name}", flush=True)
    for item in aliases:
        fetch(item)
    print("All RoboLab LFS assets verified and materialized", flush=True)


if __name__ == "__main__":
    main()
