"""Prepare the first 100 rows of the official SWE-bench Verified test split."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from pyarrow import BufferReader
from pyarrow.parquet import read_table


REVISION = "78f471bf655a3137b2e8a75af1501690ec009ec3"
SHA256 = "030cfd7f2a704c4c0226e7f104c725a3b41230b1d3517f9c915ad7ea5be3fa25"
URL = (
    "https://huggingface.co/datasets/SWE-bench/SWE-bench_Verified/resolve/"
    f"{REVISION}/data/test-00000-of-00001.parquet"
)
OUTPUT = Path(__file__).resolve().parent / "data" / "verified-first100.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Use a local copy of the official Parquet file.")
    args = parser.parse_args()
    if args.source is None:
        with urlopen(URL, timeout=60) as response:
            data = response.read()
    else:
        data = args.source.read_bytes()

    if sha256(data).hexdigest() != SHA256:
        raise SystemExit(f"SHA-256 mismatch for SWE-bench Verified revision {REVISION}.")

    rows = read_table(BufferReader(data)).slice(0, 100).to_pylist()
    payload = (json.dumps(rows, ensure_ascii=False, indent=2) + "\n").encode()
    if OUTPUT.exists() and OUTPUT.read_bytes() != payload:
        raise SystemExit(f"Existing data differs from the official first 100 rows: {OUTPUT}")
    if not OUTPUT.exists():
        OUTPUT.parent.mkdir(exist_ok=True)
        with NamedTemporaryFile(dir=OUTPUT.parent, delete=False) as temporary:
            temporary.write(payload)
        Path(temporary.name).replace(OUTPUT)
    print(f"{len(rows)} tasks: {OUTPUT}")


if __name__ == "__main__":
    main()
