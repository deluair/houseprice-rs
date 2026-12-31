"""Optional regeneration from hpiR. Requires pandas and rdata."""
import hashlib
import io
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
import rdata

url = "https://raw.githubusercontent.com/cran/hpiR/master/data/ex_sales.rda"
raw = urlopen(url, timeout=30).read()
assert hashlib.sha256(raw).hexdigest() == "c7fcf6dd0a71a4c67d9ee454cab9347dd2cc0d46ba70f5ca1a5bebda24435fde"
d = rdata.read_rda(io.BytesIO(raw))["ex_sales"].sort_values(["pinx", "sale_date"])
t = pd.to_datetime(d.sale_date, unit="D")
d["q"] = (t.dt.year-2010)*4+t.dt.quarter-1
a = d.groupby("pinx")[["q", "sale_price"]].shift()
b = pd.concat([a, d[["q", "sale_price"]]], axis=1)[a.q < d.q].astype(int)
root = Path(__file__).parent
b.to_csv(root/"seattle.csv", header=False, index=False, lineterminator="\n")
d["year"] = t.dt.year-2010
d["id"] = pd.factorize(d.pinx)[0]
d["kind"] = "P"
h = d.drop_duplicates(["id", "year"]).dropna(subset=["longitude", "latitude", "tot_sf"]).iloc[:240]
h[["id", "year", "sale_price", "kind", "longitude", "latitude", "tot_sf"]].to_csv(
    root/"homes.csv", index=False, header=False, float_format="%.6f", lineterminator="\n")
