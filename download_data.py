"""Download the public benchmark files and check their recorded SHA-256 digests."""
from __future__ import annotations

import hashlib
import urllib.request

from common import DATA, HASHES, checked_path

URLS = {
    "har.zip": "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",
}


def main() -> None:
    if set(URLS) != set(HASHES):
        raise ValueError("Download URLs and checksums do not match")
    DATA.mkdir(parents=True, exist_ok=True)
    for name, url in URLS.items():
        path = DATA / name
        if path.exists():
            checked_path(name)
            print(f"Verified existing {name}", flush=True)
            continue
        temporary = path.with_name(path.name + ".part")
        created = False
        try:
            with temporary.open("xb") as target:
                created = True
                digest = hashlib.sha256()
                with urllib.request.urlopen(url, timeout=120) as response:
                    while chunk := response.read(1024 * 1024):
                        digest.update(chunk)
                        target.write(chunk)
            if digest.hexdigest() != HASHES[name]:
                raise ValueError(f"Checksum mismatch: {name}")
            if path.exists():
                raise FileExistsError(f"Destination appeared during download: {path}")
            temporary.rename(path)
            print(f"Downloaded {name}", flush=True)
        finally:
            if created and temporary.exists():
                temporary.unlink()


if __name__ == "__main__":
    main()
