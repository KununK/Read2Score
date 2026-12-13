"""Prepare the new Verified manifest from the pinned parquet and the historical workbook."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from urllib.request import urlopen
from xml.etree import ElementTree
from zipfile import ZipFile

from pyarrow import BufferReader
from pyarrow.parquet import read_table

from prepare_data import OUTPUT, REVISION, SHA256, URL


ROOT = OUTPUT.parents[1]
WORKBOOK = ROOT.parent / "report/Read2Score/11_24/逐题对照.xlsx"
HELDOUT = OUTPUT.with_name("verified-clean-heldout150.json")
SEED = 20261210
SIZE = 150


def previous_ids():
    with ZipFile(WORKBOOK) as archive:
        strings = []
        if "xl/sharedStrings.xml" in archive.namelist():
            strings = ["".join(s.itertext()) for s in ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))]
        sheet = ElementTree.fromstring(archive.read("xl/worksheets/sheet2.xml"))
        values = []
        for row in sheet.findall(".//{*}row"):
            cell = row.find("{*}c")
            if cell is None or not cell.get("r").startswith("A"):
                raise ValueError("Expected historical task IDs in column A")
            text = "".join(cell.itertext())
            values.append(strings[int(text)] if cell.get("t") == "s" else text)
    if values[0] != "任务 ID" or len(values) != 151 or len(set(values[1:])) != 150:
        raise ValueError("Historical task ID column differs from the 150-task workbook")
    return set(values[1:])


def build(data):
    if sha256(data).hexdigest() != SHA256:
        raise ValueError("Unexpected Verified revision or file contents")
    rows = read_table(BufferReader(data)).to_pylist()
    first = json.loads(OUTPUT.read_text())
    by_id = {r["instance_id"]: r for r in rows}
    if len(rows) != 500 or len(by_id) != 500 or rows[:100] != first:
        raise ValueError("Verified rows do not match the current experiment")
    old = previous_ids()
    current = {r["instance_id"] for r in first}
    excluded = current | old
    if not excluded <= by_id.keys():
        raise ValueError("Historical IDs missing from Verified")
    pools = defaultdict(list)
    totals = Counter(r["repo"] for r in rows)
    for uid, row in by_id.items():
        if uid not in excluded:
            pools[row["repo"]].append(uid)
    remaining = len(rows) - len(excluded)
    # Hamilton allocation, with alphabetical tie-breaking.
    quotas = {repo: SIZE * len(pools[repo]) // remaining for repo in totals}
    order = sorted(totals, key=lambda repo: (-(SIZE * len(pools[repo]) % remaining), repo))
    for repo in order[:SIZE - sum(quotas.values())]:
        quotas[repo] += 1
    rng = Random(SEED)
    selected = []
    for repo in sorted(totals):
        selected.extend(rng.sample(sorted(pools[repo]), quotas[repo]))
    rng.shuffle(selected)
    if len(set(selected)) != SIZE or set(selected) & excluded:
        raise ValueError("Held-out tasks duplicated or previously seen")
    metadata = {
        "revision": REVISION, "parquet_sha256": SHA256, "seed": SEED,
        "old": len(old), "current": len(current), "overlap": len(current & old),
        "excluded": len(excluded), "remaining": remaining, "selected": SIZE,
        "repositories": {repo: {"total": totals[repo], "eligible": len(pools[repo]),
                                "selected": quotas[repo]} for repo in sorted(totals)},
    }
    return [by_id[uid] for uid in selected], metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Local copy of the pinned Verified parquet")
    args = parser.parse_args()
    if args.source:
        data = args.source.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            data = response.read()
    rows, metadata = build(data)
    payload = (json.dumps(rows, ensure_ascii=False, indent=2) + "\n").encode()
    metadata["manifest_sha256"] = sha256(payload).hexdigest()
    if HELDOUT.exists():
        if HELDOUT.read_bytes() != payload:
            raise FileExistsError(f"Refusing to replace {HELDOUT}")
    else:
        with HELDOUT.open("xb") as file:
            file.write(payload)
    stats = WORKBOOK.parent.parent / "12_10/heldout.json"
    stats.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print(stats.read_text())


if __name__ == "__main__":
    main()
