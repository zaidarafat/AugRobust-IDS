# AugRobust-IDS full run on Kaggle (GPU T4 x2, Internet on). Attach two private datasets:
#   - the HostDP data dataset (data.tar.xz.part0..3)
#   - the AugRobust code dataset (augrobust_code.zip)
# Three processes; graceful stop at 11h15m. Re-running the notebook resumes: finished
# (seed, method) rows in results/*.jsonl are skipped if the old outputs are attached as input.
import os, glob, json, subprocess, time
os.chdir('/kaggle/working')
part = glob.glob('/kaggle/input/**/data.tar.xz.part0', recursive=True)
assert part, 'data.tar.xz.part0 not found: attach the HostDP data dataset'
z = glob.glob('/kaggle/input/**/augrobust_code.zip', recursive=True)
if z:
    os.system(f'rm -rf augrobust configs; unzip -o -q {z[0]}')
else:  # Kaggle may have auto-extracted the zip
    d = os.path.dirname(glob.glob('/kaggle/input/**/constraints.py', recursive=True)[0])
    os.makedirs('augrobust', exist_ok=True); os.system(f'cp {d}/*.py augrobust/')
    c = os.path.dirname(glob.glob('/kaggle/input/**/main_2018.json', recursive=True)[0])
    os.makedirs('configs', exist_ok=True); os.system(f'cp {c}/*.json configs/')
assert os.path.exists('augrobust/run_experiment.py')
os.makedirs('results', exist_ok=True)
for old in glob.glob('/kaggle/input/**/main_201[78]*.jsonl', recursive=True):  # resume
    os.system(f'cp -n "{old}" results/')
os.makedirs('/tmp/flat', exist_ok=True)
os.system(f'cat {os.path.dirname(part[0])}/data.tar.xz.part* > /tmp/d.tar.xz && tar -xJf /tmp/d.tar.xz -C /tmp/flat')
for sub, pat in (('cicids2018', 's_*.csv'), ('cicids2017', 'p17_*.csv')):
    os.makedirs(f'data/{sub}', exist_ok=True); os.system(f'cp /tmp/flat/{pat} data/{sub}/')
os.system('pip install -q ctgan imbalanced-learn')
jobs = [('A', 'configs/main_2018.json', [0, 1, 2], 0),
        ('B', 'configs/main_2018.json', [3, 4], 1),
        ('C', 'configs/main_2017.json', [0, 1, 2, 3, 4], 1)]
procs = []
for name, cfg, seeds, gpu in jobs:
    out = json.load(open(cfg))['out'].replace('.jsonl', f'_{name}.jsonl')
    procs.append(subprocess.Popen(
        f"CUDA_VISIBLE_DEVICES={gpu} OMP_NUM_THREADS=1 python -W ignore -m augrobust.run_experiment --config {cfg} "
        f"--set 'seeds={json.dumps(seeds)}' 'out=\"{out}\"' > results/run_{name}.log 2>&1", shell=True))
t0 = time.time()
while any(p.poll() is None for p in procs) and time.time() - t0 < 11.25 * 3600:
    time.sleep(60)
for p in procs:
    if p.poll() is None: p.kill()

# compact summary to paste back
rows = [json.loads(l) for p in sorted(glob.glob('results/main_*.jsonl')) for l in open(p)]
def mino(d, m): return round(sum(d[c] for c in m if c in d) / max(1, sum(c in d for c in m)), 4)
with open('results/summary.txt', 'w') as f:
    for r in rows:
        o = {'ds': r['dataset'][:8], 's': r['seed'], 'm': r['method']}
        for mn, v in r['models'].items():
            o[mn] = {k: (mino(x, r['minority']) if isinstance(x, dict) else round(x, 4)) for k, x in v.items()}
        f.write(json.dumps(o) + '\n')
print(len(rows), 'rows; elapsed h =', round((time.time() - t0) / 3600, 2))
for n in 'ABC': print(n, open(f'results/run_{n}.log').read()[-1200:])
