"""Independent numerical checks and same-process kernel timings."""
import hashlib
import json
import platform
import subprocess
import time
from statistics import median
from pathlib import Path

import numpy as np
import scipy
import scipy.linalg as la
from scipy.optimize import linprog, nnls
from scipy.sparse import csr_matrix, eye, hstack

root = Path("benchmarks")
raw = (root / "seattle.csv").read_bytes()
a, p, b, q = np.loadtxt(root / "seattle.csv", delimiter=",", dtype=int).T
n = 28
y = np.log(q / p)
m = len(y)
assert m == 604
# Pair-local keys preserve exactly the already-linked edges.
panel = "".join(f"{i},{s},{u},P\n{i},{t},{v},P\n"
                for i, (s, u, t, v) in enumerate(zip(a, p, b, q))).encode()


def cli(method, *args, data=panel, periods=n):
    out = subprocess.check_output(["target/release/houseprice", method,
                                   str(periods), *map(str, args)], input=data)
    return np.loadtxt(out.splitlines()[1:], delimiter=",").T[1]


def native(binary):
    out = subprocess.check_output([binary], input=raw)
    vals = np.fromstring(out, sep=" ")
    assert len(vals) == n + 9 and np.all(vals[:9] > 0)
    return vals[:9].tolist(), vals[9:]


def fit():
    # Direct scatter by endpoint via histogram reduction, then dense SPD solve.
    gram = -np.bincount(edges, minlength=n*n).reshape(n, n).astype(float)
    gram[diag] = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    rhs = np.bincount(b, y, n) - np.bincount(a, y, n)
    rhs[0] = 0
    rhs[1:] = la.solve(gram[1:, 1:], rhs[1:], lower=True, assume_a="pos",
                       check_finite=False)
    return rhs


edges = b*n+a
diag = np.diag_indices(n)
runs, vectors = {}, {}
for lang, binary in [("rust", "target/release/kernel"), ("c", "target/reference")]:
    runs[lang], vectors[lang] = native(binary)
runs["scipy"] = []
for run in range(10):
    start = time.perf_counter_ns()
    for _ in range(2000):
        x = fit()
    elapsed = time.perf_counter_ns() - start
    if run:
        runs["scipy"].append(elapsed / 2000)
vectors["scipy"] = x
# Compare the full vector and require an identical integer fixed-point checksum.
checksums = {}
for lang, v in vectors.items():
    np.testing.assert_allclose(v, x, atol=2e-13, rtol=0)
    checksums[lang] = int(np.arange(1, n+1) @ np.rint(v * 1e10).astype(np.int64))
assert len(set(checksums.values())) == 1

D = (np.eye(n)[b] - np.eye(n)[a])[:, 1:]
beta = la.lstsq(D, y)[0]
np.testing.assert_allclose(cli("bmn"), 100*np.exp(np.r_[0, beta]), rtol=1e-11)
e2 = (y-D@beta)**2
for method in ["cs", "purchase", "all", "arithmetic", "value"]:
    deg = 2 if method in ("purchase", "all") else 1
    Z = np.vander(b-a, deg+1)
    w = 1/np.maximum(Z @ la.lstsq(Z, e2)[0], max(1e-14, e2.mean()*1e-6))
    if method in ("arithmetic", "value"):
        P = np.eye(n)[b]*q[:, None] - np.eye(n)[a]*p[:, None]
        if method == "arithmetic":
            P /= p[:, None]
        M = D.T @ (w[:, None]*P)
        expected = 100/np.r_[1, la.solve(M[:, 1:], -M[:, 0])]
    else:
        s = np.sqrt(w)
        expected = 100*np.exp(np.r_[0, la.lstsq(D*s[:, None], y*s)[0]])
    np.testing.assert_allclose(cli(method), expected, rtol=1e-10)

for tau in (0.25, 0.5, 0.75):
    lp = linprog(np.r_[np.zeros(n-1), np.full(m, tau), np.full(m, 1-tau)],
                 A_eq=hstack([csr_matrix(D), eye(m), -eye(m)]), b_eq=y,
                 bounds=[(None, None)]*(n-1)+[(0, None)]*(2*m), method="highs")
    assert lp.success
    residual = y - D @ np.log(cli("quantile", tau)[1:]/100)
    np.testing.assert_allclose(np.maximum(tau*residual, (tau-1)*residual).sum(),
                               lp.fun, atol=2e-6, rtol=0)

homes = (root / "homes.csv").read_bytes()
ids, t, prices, lon, lat, area = np.loadtxt(homes.splitlines(), delimiter=",",
                                             usecols=(0, 1, 2, 4, 5, 6)).T
t = t.astype(int)
X = np.column_stack([np.eye(7)[t], area])
V = (ids[:, None] == ids) * (0.2 + 0.03*np.minimum.outer(t, t)) + 0.05*np.eye(len(t))
L = la.cholesky(V, lower=True)
coef = la.lstsq(la.solve_triangular(L, X, lower=True),
                la.solve_triangular(L, np.log(prices), lower=True))[0]
np.testing.assert_allclose(cli("hybrid", .2, .03, .05, data=homes, periods=7),
                           100*np.exp(coef[:7]-coef[0]), rtol=1e-9)
s = np.maximum(0, 1-((lon+122.30)**2+(lat-47.61)**2)/.05**2)
coef = la.lstsq(X*s[:, None], np.log(prices)*s)[0]
np.testing.assert_allclose(cli("spatial", -122.30, 47.61, .05, data=homes, periods=7),
                           100*np.exp(coef[:7]-coef[0]), rtol=1e-9)
# Independently fit the variance moments, then solve dense GLS.
err = np.log(prices) - X @ la.lstsq(X, np.log(prices))[0]
prev = np.flatnonzero(ids[:-1] == ids[1:])
moments = np.column_stack([np.ones(len(t)+len(prev)), np.r_[t, t[prev]],
                           np.r_[np.ones(len(t)), np.zeros(len(prev))]])
quality, walk, noise = nnls(moments, np.r_[err**2, err[prev]*err[prev+1]])[0]
V = (ids[:, None] == ids)*(quality+walk*np.minimum.outer(t, t))
V += max(noise, 1e-12)*np.eye(len(t))
L = la.cholesky(V, lower=True)
coef = la.lstsq(la.solve_triangular(L, X, lower=True),
                la.solve_triangular(L, np.log(prices), lower=True))[0]
np.testing.assert_allclose(cli("fgls", data=homes, periods=7),
                           100*np.exp(coef[:7]-coef[0]), rtol=1e-8)

train = t < 6
errors = []
for i in np.flatnonzero(~train):
    s = np.maximum(0, 1-((lon-lon[i])**2+(lat-lat[i])**2)/.2**2)[train]
    design = X[train][:, [0, 1, 2, 3, 4, 5, 7]]
    coef = la.lstsq(design*s[:, None], np.log(prices[train])*s)[0]
    errors.append(coef[5]+area[i]*coef[-1]-np.log(prices[i]))
e = np.array(errors)
ape = abs(np.expm1(e))
scores = subprocess.check_output(["target/release/houseprice", "backtest", "7", "6", ".2"],
                                 input=homes).splitlines()[1]
np.testing.assert_allclose(np.fromstring(scores, sep=","), [len(e), e.mean(), abs(e).mean(),
                           np.sqrt((e**2).mean()), ape.mean(), np.median(ape)], rtol=1e-9)
med = {k: median(v) for k, v in runs.items()}


def version(*cmd):
    return subprocess.check_output(cmd, text=True).splitlines()[0]


report = dict(kernel="BMN log levels", pairs=m, periods=n, warmup_batches=1,
              fits_per_batch=2000, sha256=hashlib.sha256(raw).hexdigest(),
              host=platform.platform(), machine=platform.machine(),
              cpu=version("sysctl", "-n", "machdep.cpu.brand_string")
              if platform.system() == "Darwin" else platform.processor() or platform.machine(),
              rustc=version("rustc", "-V"), clang=version("clang", "--version"),
              python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
              samples_ns=runs, median_ns=med, checksums=checksums,
              speedup_vs={k: v/med["rust"] for k, v in med.items() if k != "rust"},
              log_levels={k: v.tolist() for k, v in vectors.items()})
(root / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
print("Parity passed", checksums, "Median ns/fit", med)
