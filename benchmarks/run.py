"""Time equivalent reductions on sorted, prelinked log returns. Run via verify.sh."""
import csv
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime, timezone
import platform
import shutil
from statistics import median
import subprocess
import sys
import time

import numpy as np
import scipy
import scipy.linalg as la
import statsmodels
from statsmodels.regression.linear_model import WLS

root = Path('benchmarks')
panel = Path('data/ct.csv.gz')
files = [panel, Path('data/sipp1991_401k.csv'), root/'homes.csv', root/'seattle.csv']
hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
manifest = Path('data/MANIFEST.md').read_text()
assert all(v in manifest for v in hashes.values())
ids, period, price = np.loadtxt(panel, delimiter=',', skiprows=1, usecols=(0,1,2)).T
period = period.astype(int)
n = 19
idx = np.flatnonzero(ids[1:] == ids[:-1])
idx = idx[np.argsort(period[idx]*n+period[idx+1], kind='stable')]
i, j = period[idx], period[idx+1]
y = np.log(price[idx+1]/price[idx])
assert (len(ids), len(y), len(np.unique(ids))) == (150594, 80122, 70472)
assert np.all(i < j)
path = Path('target/edges.csv')
np.savetxt(path, np.column_stack([i,j,y]), delimiter=',', fmt=['%d','%d','%.17g'])
start = np.r_[0, np.flatnonzero(np.diff(i*n+j))+1]
a, b = i[start], j[start]
freq = np.diff(np.r_[start, len(i)])
D = (np.eye(n)[b]-np.eye(n)[a])[:,1:].copy()
h = (b-a)/n
Z = np.column_stack([np.ones_like(h), h, h*h])


def solve(X, w, sy):
    return la.solve(X.T @ (X*w[:, None]), X.T @ sy,
                    assume_a='pos', check_finite=False)


def wls(X, w, sy):
    # Equivalent rectangular least squares on the frequency-weighted means.
    return WLS(sy/w, X, weights=w, hasconst=False).fit().params


def fit(wrs, solve):
    sy = np.add.reduceat(y, start)
    beta = solve(D, freq, sy)
    if wrs:
        residual = y-np.repeat(D @ beta, freq)
        ss = np.add.reduceat(residual*residual, start)
        coef = solve(Z, freq, ss)
        w = 1/np.maximum(Z @ coef, max(1e-14, 1e-6*ss.sum()/len(y)))
        beta = solve(D, freq*w, sy*w)
    return np.r_[0., beta]


def version(*cmd):
    return subprocess.check_output(cmd, text=True).splitlines()[0]


kernels = ['bmn', 'fhfa']
samples = {k:{} for k in kernels}
vectors = {k:{} for k in kernels}
reps = dict(rust=2000, clang=2000, scipy=200, statsmodels=100)
commands = {'rust':['target/release/kernel', str(n), str(reps['rust'])],
            'clang':['target/reference',str(reps['clang'])]}
if shutil.which('Rscript'):
    reps['R'] = 50
    commands['R'] = ['Rscript','--vanilla',str(root/'reference.R'),str(path),str(reps['R']),str(n)]
for lang, cmd in commands.items():
    raw = panel.read_bytes() if lang == 'rust' else path.read_bytes() if lang=='clang' else b''
    out = subprocess.check_output(cmd, input=raw)
    vals = np.fromstring(out, sep=' ').reshape(2, 9+n)
    for k, row in zip(kernels, vals):
        samples[k][lang] = row[:9].tolist()
        vectors[k][lang] = row[9:]
for k in kernels:
    for engine, solver in [('scipy',solve),('statsmodels',wls)]:
        times = []
        for run in range(10):
            t = time.perf_counter_ns()
            for _ in range(reps[engine]):
                x = fit(k=='fhfa', solver)
            ms = (time.perf_counter_ns()-t)*1e-6/reps[engine]
            if run:
                times.append(ms)
        samples[k][engine] = times
        vectors[k][engine] = x

host = dict(platform=platform.platform(),machine=platform.machine(),logical_cpus=os.cpu_count())
if platform.system()=='Darwin':
    host.update(cpu=version('sysctl','-n','machdep.cpu.brand_string'),
                memory_bytes=int(version('sysctl','-n','hw.memsize')),
                physical_cpus=int(version('sysctl','-n','hw.physicalcpu')))
else:
    host.update(cpu=platform.processor() or platform.machine())
versions = dict(rustc=version('rustc','-V'), clang=version('clang','--version'),
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                statsmodels=statsmodels.__version__, R=version('Rscript','--version') if 'R' in reps else None)
report = dict(measured_utc=datetime.now(timezone.utc).isoformat(), host=host, versions=versions, sha256=hashes, sales=len(ids), pairs=len(y),
              properties=len(ids)-len(y), periods=n, blocks=len(start), warmup_batches=1,
              fits_per_batch=reps, rustflags=os.environ.get('RUSTFLAGS'),
              clang_flags=os.environ['CFLAGS'], kernels={})
table = ['| Kernel | Engine | Median ms/fit | Time ÷ Rust | Max abs log diff vs Rust | Checksum |',
         '|---|---|---:|---:|---:|---:|']
for k in kernels:
    med = {e:median(ts) for e,ts in samples[k].items()}
    speed = {e:t/med['rust'] for e,t in med.items()}
    diff = {}
    checks = {}
    for e, v in vectors[k].items():
        diff[e] = float(np.max(abs(v-vectors[k]['rust'])))
        assert diff[e] <= 1e-10 and min(samples[k][e]) > 0
        checks[e] = int(np.arange(1,n+1) @ np.rint(v*1e10).astype(np.int64))
        table.append(f'| {k.upper()} | {e} | {med[e]:.8f} | {speed[e]:.2f}× | {diff[e]:.4g} | {checks[e]} |')
    assert len(set(checks.values())) == 1
    report['kernels'][k] = dict(samples_ms=samples[k], median_ms=med, speedup_vs=speed,
                                checksum=checks, max_abs_log_diff=diff,
                                log_levels={e:v.tolist() for e,v in vectors[k].items()})
print('\n'.join(table))


def cli(method,*args):
    result = subprocess.check_output(['target/release/houseprice',method,str(n),*args,'--input',panel])
    return np.loadtxt(result.splitlines()[1:],delimiter=',')


empirical = {}
for method in ['bmn','purchase','cs','value','arithmetic']:
    curve = cli(method)[:,1]
    if method in ('bmn','purchase'):
        k = 'bmn' if method=='bmn' else 'fhfa'
        np.testing.assert_allclose(np.log(curve/100),vectors[k]['rust'],rtol=0,atol=1e-10)
    empirical[method] = curve.tolist()
for tau in ('0.25','0.5','0.75'):
    empirical['quantile_'+tau] = cli('quantile',tau)[:,1].tolist()
empirical['value_boot_99_seed1701_log_se'] = cli('value','--se','boot:99:1701')[:,2].tolist()
empirical['bmn_crv2_log_se'] = cli('bmn','--se','crv2')[:,2].tolist()
empirical['vintage_cut15'] = cli('vintage','15').tolist()
early = idx[period[idx+1]<15]
design = (np.eye(15)[period[early+1]]-np.eye(15)[period[early]])[:,1:]
old = np.r_[0.,la.lstsq(design,np.log(price[early+1]/price[early]))[0]]
full = vectors['bmn']['scipy']
rev = full[:15]-old
np.testing.assert_allclose(empirical['vintage_cut15'],[15,rev.mean(),abs(rev).mean(),
                           np.sqrt(np.mean(rev**2)),np.std(np.diff(full),ddof=1)],atol=1e-10,rtol=0)
with files[1].open() as f:
    hown = [int(r['hown']) for r in csv.DictReader(f)]
assert len(hown)==9915 and sum(hown)==6298
empirical['sipp'] = dict(rows=len(hown), homeowners=sum(hown), share=sum(hown)/len(hown))
report['empirical'] = empirical
output = json.dumps(report, indent=2, allow_nan=False)+'\n'
Path('target/results.json').write_text(output)
if '--record' in sys.argv:
    (root/'results.json').write_text(output)
    readme = Path('README.md')
    before, rest = readme.read_text().split('<!-- timings -->')
    _, after = rest.split('<!-- end timings -->')
    readme.write_text(before+'<!-- timings -->\n'+'\n'.join(table)+'\n<!-- end timings -->'+after)
