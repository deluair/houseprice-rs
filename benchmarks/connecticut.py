"""Run from repo root with the pinned raw export at target/ct.csv."""
import csv
import gzip
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

source = Path("target/ct.csv")
assert hashlib.sha256(source.read_bytes()).hexdigest() == "ec4a18a2064de19612e8578c8eac6fe138c7b657fabcaf5b2c7026350ab7bcec"
by_home = defaultdict(list)
with source.open(newline="") as f:
    for r in csv.DictReader(f):
        address = " ".join(r["address"].upper().split())
        year = int(r["listyear"])
        if not (2006 <= year <= 2024 and r["residentialtype"] and not r["nonusecode"]
                and address and address[0].isdigit() and " " in address and r["town"]
                and 20000 <= float(r["saleamount"]) <= 10000000):
            continue
        key = r["town"], address, r["residentialtype"]
        by_home[key].append((year - 2006, r["saleamount"]))

lines = ["id,period,price,kind\n"]
homes = 0
types = Counter()
for key, events in sorted(by_home.items()):
    if len(events) < 2 or len({t for t, _ in events}) != len(events):
        continue
    homes += 1
    types[key[2]] += len(events)-1
    for t, price in sorted(events):
        lines.append(f"{homes},{t},{price},P\n")
with gzip.GzipFile("data/ct.csv.gz", "wb", mtime=0) as out:
    out.write("".join(lines).encode())
print(homes, len(lines)-1, len(lines)-1-homes, types)
