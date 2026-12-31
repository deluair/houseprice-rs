"""Independent numerical checks on Seattle and Connecticut."""
import subprocess
from pathlib import Path

import numpy as np
import scipy.linalg as la
from scipy.optimize import linprog, nnls
from scipy.sparse import csr_matrix, eye, hstack

root = Path("benchmarks")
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

# Independent rectangular regressions and block adjustments, including
# properties with multiple linked pairs, on the complete Connecticut sample.
from statsmodels.regression.linear_model import OLS, WLS

ct = Path('data/ct.csv.gz')
ids, periods, price = np.loadtxt(ct, delimiter=',', skiprows=1, usecols=(0,1,2)).T
ix = np.flatnonzero(ids[1:] == ids[:-1])
t = periods.astype(int)
a, b = t[ix], t[ix+1]
X = (np.eye(19)[b]-np.eye(19)[a])[:,1:]
y = np.log(price[ix+1]/price[ix])
clusters = ids[ix]
ols = OLS(y,X).fit()


def check_se(cov, expected, method='bmn'):
    out = subprocess.check_output(['target/release/houseprice',method,'19',
                                   '--se',cov,'--input',ct])
    se = np.loadtxt(out.splitlines()[1:], delimiter=',')[:,2]
    np.testing.assert_allclose(se,np.r_[0,expected],atol=1e-10,rtol=0)


for cov in ('hc0','hc1','hc2','hc3'):
    check_se(cov,ols.get_robustcov_results(cov_type=cov).bse)
check_se('crv1',ols.get_robustcov_results(cov_type='cluster',groups=clusters).bse)
Z = np.vander(b-a,3)
weights = 1/np.maximum(Z @ la.lstsq(Z,ols.resid**2)[0],max(1e-14,np.mean(ols.resid**2)*1e-6))
check_se('hc3',WLS(y,X,weights=weights).fit().HC3_se,'purchase')
bread = np.linalg.inv(X.T@X)
calendar = np.zeros((19,X.shape[1]))
np.add.at(calendar,b,(X@bread)*ols.resid[:,None])
bartlett = np.maximum(0,1-np.abs(np.subtract.outer(np.arange(19),np.arange(19)))/4)
check_se('hac:3',np.sqrt(np.diag(calendar.T@bartlett@calendar)))
_, starts, sizes = np.unique(clusters,return_index=True,return_counts=True)
for method, power in [('crv2',-.5),('crv3',-1.)]:
    variance = np.zeros(X.shape[1])
    for d in np.unique(sizes):
        ix = starts[sizes==d,None]+np.arange(d)
        design = X[ix]
        H = design@bread@design.swapaxes(1,2)
        val, vec = np.linalg.eigh(np.eye(d)-H)
        adjustment = (vec*val[:,None,:]**power)@vec.swapaxes(1,2)
        scores = (bread@design.swapaxes(1,2)@adjustment@ols.resid[ix,None])[:,:,0]
        variance += (scores**2).sum(axis=0)
    if method=='crv3':
        variance *= (len(sizes)-1)/len(sizes)
    check_se(method, np.sqrt(variance))
print("Seattle point estimates, objectives, AVM and Connecticut inference passed")
