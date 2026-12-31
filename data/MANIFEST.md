# Empirical inputs

Counts exclude CSV headers. SHA-256 values identify the committed bytes.

| File | Vintage | Rows | Columns | SHA-256 |
|---|---|---:|---:|---|
| `data/ct.csv.gz` | Connecticut grand lists 2006–2024 | 150,594 | 4 | `a505a33b227eb9191c04479a75ffe10a77902c93a334141415bcf7f69d612d7b` |
| `data/sipp1991_401k.csv` | 1991 SIPP | 9,915 | 14 | `d4d4a8a4a06f7ebf89b9b9b96139ef0c2ca31178be728770d6c747f8dc8f51c4` |
| `benchmarks/homes.csv` | Seattle 2010–2016 | 240 | 7 | `d209e914002f39b73e58c5fd195f92d6692a146176083b680b55cca04bcc5c24` |
| `benchmarks/seattle.csv` | Seattle 2010 Q1–2016 Q4 | 604 | 4 | `b2603eb3264e16f13c0691af9a29aaecf631b6b41bb205ae12b615f06b2886a5` |

## Connecticut

[Connecticut Office of Policy and Management, Real Estate Sales 2001–2024 GL](https://catalog.data.gov/dataset/real-estate-sales-2001-2023-gl), dataset 5mzw-sjtu. The [Socrata export](https://data.ct.gov/resource/5mzw-sjtu.csv?$limit=1500000) retrieved 2026-12-31 had 1,188,997 rows and 14 columns, SHA-256 `ec4a18a2064de19612e8578c8eac6fe138c7b657fabcaf5b2c7026350ab7bcec`. The live endpoint can change. Rebuild from that exact snapshot with Python 3.12.13.

```sh
mkdir -p target
curl -fLsS 'https://data.ct.gov/resource/5mzw-sjtu.csv?$limit=1500000' -o target/ct.csv
python3 benchmarks/connecticut.py
```

[Extraction code](../benchmarks/connecticut.py) keeps residential-type records with blank non-use code, a town, a multi-token address starting with a digit and nominal sale amount in USD 20,000–10,000,000 inclusive. Residential type was unavailable before GL 2006. The key is town, uppercased address with whitespace collapsed, and residential type. Drop singleton keys and entire keys with more than one retained sale in any list year. Assign ordinals in sorted key order and sort each history by list year. No names or street addresses are exported.

The four columns are ordinal ID, period (list year minus 2006), nominal price and purchase flag. Each list year runs from October of the named year through the following September. The 70,472 keys yield 80,122 consecutive pairs including 60,616 single-family, 15,431 condo, 2,527 two-family, 1,295 three-family and 253 four-family pairs. No replication or simulated prices. SHA-256 of the decompressed CSV is `c6bb4e146c6e660a0ff313d496809627bea387c29e053be3884af2c69e100d66`.

Address matching can merge units or miss spelling changes. A blank non-use code does not prove an arm's-length sale. The full-window exclusions select on later activity, so a truncated fit is a revision exercise on a fixed extract, not an archived publication vintage.

## SIPP and Seattle

The CSV is a byte copy of `/tmp/sota-data/sipp1991_401k.csv`. Verified that pandas 3.1.2 `read_stata(...).to_csv(index=False)` on [VC2015/DMLonGitHub sipp1991.dta](https://raw.githubusercontent.com/VC2015/DMLonGitHub/master/sipp1991.dta) reproduces its SHA-256. The Stata file has SHA-256 `1123d5f0abf6adae1d8e200f756d2a22b0ce0ce30cb228e69342a0098e57b4b2`. Use the housing tenure indicator `hown` only for a separate unweighted sample statistic. No SIPP record is used as a sale.

The two Seattle fixtures come from King County Assessor sales via [hpiR ex_sales](https://github.com/cran/hpiR/blob/master/data/ex_sales.rda), original SHA-256 `c7fcf6dd0a71a4c67d9ee454cab9347dd2cc0d46ba70f5ca1a5bebda24435fde`. See [extraction details](../benchmarks/README.md) and [script](../benchmarks/extract.py). The repository software license does not grant additional rights over source data.
