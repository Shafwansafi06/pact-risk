"""Download the AgentRisk data at the pinned revision and verify SHA-256 hashes.

  python scripts/fetch_data.py

The dataset is NOT redistributed in this repository (its card states no license);
this script fetches it from Hugging Face into data/raw/.
"""
import hashlib
import sys
import time
import urllib.request
from pathlib import Path

REPO = "AgentRisk/agentrisk-data-2027"
REV = "8aad17eb835bde22a8d093e0c8f12734d2f1881a"
FILES = {  # local name: (path in the HF repo, sha256)
    "train.jsonl": ("data/train.jsonl", "6b29bd16a1a41d22db78fabe0e77eb4ca64e10ccc7f57216f83c3e09c21bc08b"),
    "dev.jsonl": ("data/dev.jsonl", "27922c8974c458d6dd481eba5d8a3a99f2ceca63fef5863030e38543fa8b9dd8"),
    "split_manifest.jsonl": ("metadata/split_manifest.jsonl", "239f8e041b8a9694b6853f1db9bc3d8fa6b95b27d0c6acdfa90adc8a35dc2c99"),
    "README.md": ("README.md", None),
}
OUT = Path(__file__).resolve().parents[1] / "data" / "raw"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ok = True
    for name, (path, sha) in FILES.items():
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{path}"
        for attempt in range(4):  # the HF CDN occasionally resets TLS connections
            try:
                data = urllib.request.urlopen(url, timeout=120).read()
                break
            except OSError as err:
                print(f"retry {name}: {err}")
                time.sleep(3 * (attempt + 1))
        else:
            raise SystemExit(f"could not download {name}")
        got = hashlib.sha256(data).hexdigest()
        if sha and got != sha:
            print(f"HASH MISMATCH {name}: {got}")
            ok = False
            continue
        (OUT / name).write_bytes(data)
        print(f"ok  {name}  {len(data):,} bytes")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
