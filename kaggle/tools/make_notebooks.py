"""Generate the Kaggle notebooks (notebooks/NBxx_*.ipynb). Edit cell text HERE, never in the .ipynb files:
    python3 tools/make_notebooks.py
One boot cell for every platform (code zip from the private
HF state repo or an attached Kaggle dataset; token from the Kaggle secret HF_TOKEN), and a two-GPU cell
(GPU 1 = background `python -m qk.cli`, GPU 0 = this kernel) on Kaggle T4 x2.
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "notebooks"
OUT.mkdir(exist_ok=True)

BOOT = r'''# 1. Load the toolkit (run first, every session). Works on Kaggle, Colab, Lightning and a local machine.
import os, sys, glob, time, zipfile, importlib.util
SESSION_START = time.time()
def _is_colab():
    try:
        return importlib.util.find_spec('google.colab') is not None
    except (ImportError, ValueError):
        return False
if os.path.isdir('/kaggle/working'): PLATFORM = 'kaggle'
elif os.path.isdir('/teamspace'): PLATFORM = 'lightning'
elif _is_colab(): PLATFORM = 'colab'
else: PLATFORM = 'local'
# Kaggle GPU sessions end after 12 h: every run checkpoints and stops before this deadline (both GPU processes share it).
HOURS = {'kaggle': 11.3, 'colab': 11.0}.get(PLATFORM, 1e6)
DEADLINE = SESSION_START + HOURS * 3600
ZIP = 'QTL_Revision_code.zip'
ROOT = {'kaggle': '/kaggle/working/QTL_Revision', 'colab': '/content/QTL_Revision',
        'lightning': '/teamspace/studios/this_studio/QTL_Revision'}.get(PLATFORM, os.path.expanduser('~/QTL_Revision'))
CODE = ROOT + '/code'
STAMP = CODE + '/.zip_stamp'
print('platform:', PLATFORM, '| state root:', ROOT)

def _token(ask=True):
    # env HF_TOKEN -> Kaggle / Colab secret HF_TOKEN -> hidden input box (asked once; kept in this session only)
    tok = os.environ.get('HF_TOKEN')
    if not tok and PLATFORM == 'kaggle':
        try:
            from kaggle_secrets import UserSecretsClient
            tok = UserSecretsClient().get_secret('HF_TOKEN')     # Add-ons > Secrets > HF_TOKEN (attach it to this notebook)
        except Exception:
            pass
    if not tok and PLATFORM == 'colab':
        try:
            from google.colab import userdata
            tok = userdata.get('HF_TOKEN')
        except Exception:
            pass
    if not tok and ask:
        import getpass
        print('No HF_TOKEN secret attached to this notebook (Kaggle: Add-ons > Secrets > tick HF_TOKEN for EACH notebook).')
        tok = getpass.getpass('Paste your Hugging Face token (hidden; used for this session only): ').strip() or None
    if tok:
        os.environ['HF_TOKEN'] = tok                               # never printed
    return tok

def _hf_zip():
    tok = _token()
    if not tok:
        print('No Hugging Face token: cannot fetch the toolkit from your state repo.')
        return None
    try:
        from huggingface_hub import HfApi, hf_hub_download
        user = os.environ.get('HF_USER') or HfApi(token=tok).whoami()['name']
        os.environ['HF_USER'] = user
        return hf_hub_download(user + '/qtl-revision-state', 'code/' + ZIP, repo_type='dataset', token=tok)
    except Exception as e:
        print('could not fetch the toolkit from Hugging Face:', type(e).__name__, str(e)[:200])
        return None

cands = [h for p in ['/kaggle/input/*/' + ZIP, '/kaggle/input/*/*/' + ZIP, ROOT + '/' + ZIP, './' + ZIP,
                     os.path.expanduser('~/' + ZIP)] for h in glob.glob(p)]
h = _hf_zip()
if h:
    cands.append(h)
if cands:
    z = max(cands, key=os.path.getmtime)
    old = float(open(STAMP).read()) if os.path.exists(STAMP) else 0.0
    if not os.path.exists(CODE + '/qk/__init__.py') or os.path.getmtime(z) > old:
        os.makedirs(CODE, exist_ok=True)
        zipfile.ZipFile(z).extractall(CODE)
        open(STAMP, 'w').write(str(os.path.getmtime(z)))
        print('toolkit unpacked from', z)
if not os.path.exists(CODE + '/qk/__init__.py'):
    raise FileNotFoundError('Toolkit missing: add ' + ZIP + ' as a Kaggle dataset (Add Input > Upload), or push it to your '
                            'HF state repo with tools/hf_state.py push-code and attach the HF_TOKEN secret. See README.md.')
sys.path.insert(0, CODE)
for _m in [k for k in sys.modules if k == 'qk' or k.startswith('qk.')]:
    del sys.modules[_m]
from qk import env
P = env.init()
env.ensure(__STAGES__)
env.banner()
print('code hash:', open(CODE + '/CODE_HASH').read().strip() if os.path.exists(CODE + '/CODE_HASH') else '?')
if P.sync:
    from qk import sync
    try:
        sync.pull()
    except Exception as e:
        print('[sync] could not pull the shared state yet:', type(e).__name__, e)'''


def boot(*stages):
    return BOOT.replace("__STAGES__", ", ".join(repr(s) for s in ("core",) + stages))


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)}


def head(nb, title, answers, needs, inputs, time_, gives, accel="GPU T4 x2"):
    return md(f"""# {nb} · {title}

| | |
|---|---|
| Answers | {answers} |
| Needs first | {needs} |
| Kaggle inputs to attach | {inputs} |
| Accelerator | {accel} |
| Time (estimate) | {time_} |
| You get | {gives} |

**Kaggle settings:** Accelerator **{accel}**, Internet **On**, secret **HF_TOKEN** attached (Add-ons > Secrets; tick it for
THIS notebook). **If the session ends:** start a new session and *Run All*: finished runs are skipped and unfinished runs
resume from their last checkpoint in the private weights repo. For long jobs use *Save Version > Save & Run All (Commit)*
so the run continues with the browser closed.
""")


NBS = {}

NBS["NB00_setup_selftest_benchmark"] = [
    head("NB00", "Setup, CPU self-test, GPU speed benchmark", "(infrastructure)", "code zip in the HF state repo (README step 1)",
         "none", "GPU T4 x2", "10 min", "ALL PASSED; measured s/epoch and the projected GPU-hours of every plan"),
    code(boot("pennylane", "eval")),
    md("## 2. Self-test (must end with ALL PASSED; it includes the PennyLane cross-check of the circuit simulator)"),
    code('''import subprocess
r = subprocess.run([sys.executable, CODE + '/tools/selftest_cpu.py'], capture_output=True, text=True,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONPATH=CODE))
print(r.stdout[-5000:]); print(r.stderr[-2000:])
assert r.returncode == 0, "self-test failed"'''),
    md("## 3. GPU benchmark: training images/s per variant (random tensors, AMP, batch 32)"),
    code('''import torch, time, json
from qk import train, store
dev = torch.device('cuda')
bench = {}
for name, cfg in [('none', train.make_cfg(variant='none')), ('classical4', train.make_cfg(variant='classical')),
                  ('quantum4x2', train.make_cfg()), ('quantum16x4', train.make_cfg(n_qubits=16, n_layers=4)),
                  ('quantum4x2_noskip', train.make_cfg(skips=False))]:
    m = train.build_model(cfg).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], 1e-4)
    sc = torch.amp.GradScaler('cuda')
    x = torch.rand(32, 3, 128, 128, device=dev).contiguous(memory_format=torch.channels_last)
    y = (torch.rand(32, 1, 128, 128, device=dev) > 0.98).float()
    for i in range(45):
        if i == 15: torch.cuda.synchronize(); t = time.time()
        with torch.autocast('cuda', dtype=torch.float16):
            out = m(x)
        loss = train._loss(out, y); opt.zero_grad(); sc.scale(loss).backward(); sc.step(opt); sc.update()
    torch.cuda.synchronize(); bench[name] = 30 * 32 / (time.time() - t)
    print(f'{name:20s} {bench[name]:7.0f} img/s'); del m, opt
n_train = 0.8 * 0.85 * 47880                      # BraTS training slices per epoch (full pool)
proj = {}
for plan, runs, key in [('E1_seeds', 30, 'quantum4x2'), ('E3_defects', 35, 'quantum4x2_noskip'), ('E2_scale', 25, 'quantum16x4'),
                        ('E5_noskip', 10, 'quantum4x2_noskip')]:
    h = runs * 15 * (n_train / bench[key] + 12) / 3600          # + ~12 s/epoch of val + test evaluation
    proj[plan] = round(h, 1)
proj['E4_lgg'] = round(30 * 40 * (0.8 * 0.85 * 3900 / bench['quantum4x2'] + 2) / 3600, 1)
print('projected single-T4 GPU-hours:', proj, '| total', round(sum(proj.values()), 1), '| wall-clock with 2 GPUs ~', round(sum(proj.values()) / 2, 1))
store.save_result('BENCHMARK', {'img_per_s': bench, 'projected_t4_hours': proj})'''),
]

NBS["NB01_build_caches"] = [
    head("NB01", "Build the BraTS and LGG caches once, push them to the private HF data repo",
         "R2 'additional cohorts' (LGG), and the data for everything else", "NB00",
         "`awsaf49/brats2020-training-data` and `mateuszbuda/lgg-mri-segmentation` (Add Input > Datasets)",
         "30-45 min (57k h5 files; CPU only, saves GPU quota)",
         "`qtl-revision-data/{brats,lgg}/` (private), `splits/brats_test.json`, `splits/lgg_folds.json`", accel="None (CPU)"),
    code(boot("data", "eval")),
    code('''from qk import data
import numpy as np, json
meta_b = data.build_brats(P.data / 'brats')
# The submitted results used a cache with exactly these numbers (data/cache/manifest.json on the PC):
assert meta_b['n'] == 47880 and meta_b['patients'] == 369, meta_b
meta_l = data.build_lgg(P.data / 'lgg')
print(meta_l['n'], 'LGG slices,', meta_l['patients'], 'patients')'''),
    md("## Sanity figure: one BraTS and one LGG slice, channel by channel (both should read FLAIR | T1 | T1ce)"),
    code('''import matplotlib.pyplot as plt
fig, ax = plt.subplots(2, 4, figsize=(10, 5))
for r, name in enumerate(('brats', 'lgg')):
    c = data.load_cache(name)
    i = int(np.argmax((np.asarray(c['masks'][::50]) > 0).sum((1, 2)))) * 50
    for k in range(3):
        ax[r, k].imshow(c['images'][i][..., k], cmap='gray'); ax[r, k].set_title(f"{name} ch{k} {['FLAIR','T1','T1ce'][k]}")
    ax[r, 3].imshow(c['masks'][i], cmap='gray'); ax[r, 3].set_title('mask')
for a in ax.ravel(): a.axis('off')
plt.show()'''),
    code('''for name in ('brats', 'lgg'):
    data.push_cache(name, P.data / name)
pats = np.load(P.data / 'brats' / 'patients.npy')
data.brats_test_patients(pats); data.lgg_folds(np.load(P.data / 'lgg' / 'patients.npy'))
for seed in (0,):
    for mode in ('patient', 'slice'):
        print(mode, data.leak_audit(pats, data.make_split('brats', pats, seed, mode)))
if P.sync:
    sync.push(note='caches + splits')'''),
]


def train_nb(nb, title, plan, answers, needs, time_, gives, note=""):
    return [
        head(nb, title, answers, needs, "none (data comes from the private HF data repo)", time_, gives),
        code("SMOKE = True   # True: 2 epochs on a few hundred slices for the first 4 runs (minutes). Then set False."),
        code(f'PLAN = "{plan}"   # plans: E1_seeds, E3_defects, E2_scale, E4_lgg, E5_noskip, ALL (see qk/queue.py)'
             + (f"\n# {note}" if note else "")),
        code(boot()),
        md("## 2. What is left in this plan"),
        code('''import pandas as pd
from qk import queue
pd.DataFrame(queue.table(PLAN, smoke=SMOKE))'''),
        md("## 3. Start the second T4\nGPU 1 runs every second run of the plan (`--part 1/2`) in a background process; "
           "this kernel trains the other half on GPU 0. Log: `/kaggle/working/gpu1_<plan>.log`."),
        code('''import subprocess, torch
USE_GPU1 = torch.cuda.device_count() >= 2
PROC = None
if USE_GPU1:
    env.hf_token()
    _cmd = [sys.executable, '-m', 'qk.cli', 'queue', '--plan', PLAN, '--part', '1/2', '--deadline', str(DEADLINE)]
    _cmd += ['--smoke'] if SMOKE else []
    _env = dict(os.environ, CUDA_VISIBLE_DEVICES='1', PYTHONPATH=CODE + os.pathsep + os.environ.get('PYTHONPATH', ''))
    LOG1 = f'/kaggle/working/gpu1_{PLAN}.log' if PLATFORM == 'kaggle' else f'{P.logs}/gpu1_{PLAN}.log'
    PROC = subprocess.Popen(_cmd, env=_env, stdout=open(LOG1, 'w'), stderr=subprocess.STDOUT)
    print(f'GPU 1: part 1/2 of {PLAN} (pid {PROC.pid}); log {LOG1}')
else:
    print('one GPU: this kernel runs the whole plan')'''),
        md("## 4. Train on GPU 0 (this kernel)"),
        code('''queue.run_plan(PLAN, (0, 2) if USE_GPU1 else (0, 1), deadline=DEADLINE, smoke=SMOKE)
if PROC is not None:
    print('GPU 0 finished its part; waiting for GPU 1 ...')
    print('GPU 1 exit code:', PROC.wait())
    print(open(LOG1).read()[-3000:])'''),
        md("## 5. Push the small state and show the table"),
        code('''if P.sync:
    sync.push(note=f'{PLAN} session end')
pd.DataFrame(queue.table(PLAN, smoke=SMOKE))'''),
    ]


NBS["NB02_train_E1_seeds"] = train_nb(
    "NB02", "E1: 10 seeds x {quantum, classical, none}, held-out test patients", "E1_seeds",
    "R1.2 (more seeds, equivalence test), R2 (seeds, uncertainty of paired Dice differences); also R2 cohorts (zero-shot LGG)",
    "NB01", "~14 T4-hours (~7 h on T4 x2)", "`runs/B_*` and `final.pt` per run")
NBS["NB03_train_E3_defects"] = train_nb(
    "NB03", "E3: 2x2x2 factorial over the three audited defects x 5 seeds", "E3_defects",
    "R1.5 (Dice before and after each defect fix), R2 (separate effects of each implementation correction)",
    "NB01 (E1 can run in parallel: they share 5 runs)", "~15 T4-hours (~7.5 h on T4 x2)", "`runs/B_q4l2*_*`")
NBS["NB04_train_E2_scale"] = train_nb(
    "NB04", "E2: larger circuits (4q x 8L, 8q x 4L, 12q x 4L) vs width-matched classical controls", "E2_scale",
    "R1.3 (does a larger circuit change the conclusion?), R2 (do not generalise beyond the tested circuit)",
    "NB01", "~10 T4-hours (~5 h on T4 x2)", "`runs/B_q4l8*`, `runs/B_q8l4*`, `runs/B_q12l4*`, `runs/B_c8*`, `runs/B_c12*`",
    note="then E5_noskip (optional): bottleneck variants without skip connections")
NBS["NB05_train_E4_lgg"] = train_nb(
    "NB05", "E4: the ablation replicated on a second cohort (TCGA-LGG, 5-fold patient CV x 2 seeds)", "E4_lgg",
    "R2 (extend patient-level evaluation to additional cohorts)", "NB01", "~3.5 T4-hours (~2 h on T4 x2)", "`runs/L*_*`")

NBS["NB06_analysis_and_figures"] = [
    head("NB06", "Statistics, tables and figures from the state repo", "R1.2, R1.3, R1.5, R2 (all quantitative answers)",
         "any finished runs (re-run as more finish)", "none", "minutes", "`results/TABLES/result.json`, `results/FIGURES/*.pdf`",
         accel="None (CPU)"),
    code(boot("eval")),
    code('''import json, numpy as np
from qk import stats, figures, store, data
T = stats.all_tables()
store.save_result('TABLES', T)
def show(x, keys=('n', 'mean', 'sd', 'ci95', 'p_t', 'tost_0.02', 'tost_0.01', 'equivalence_bound', 'mde80', 'sign_consistent')):
    return {k: x.get(k) for k in keys if k in x}
for c in ('quantum-classical', 'quantum-none', 'classical-none'):
    if c in T.get('E1', {}):
        print('E1', c, show(T['E1'][c]['vol']), 'bootstrap', T['E1'][c]['bootstrap_vol'])'''),
    md("## Figures"),
    code('''pats = np.load(data.cache_dir('brats') / 'patients.npy') if data.cache_dir('brats') else None
a = data.leak_audit(pats, data.make_split('brats', pats, 0, 'patient')) if pats is not None else {}
figures.fig_split_diagram(n_patients=369, n_test=a.get('test_patients', 74))
def safe(f, *x, **k):
    try: return f(*x, **k)
    except Exception as e: print('skipped', f.__name__, type(e).__name__, e)
safe(figures.fig_paired, T['E1'], 'BraTS 2020, 10 seeds (paired by seed)', 'fig_paired_E1')
safe(figures.fig_paired, T['E4'], 'TCGA-LGG, 5 folds x 2 seeds', 'fig_paired_E4_lgg')
safe(figures.fig_defects, T['E3'])
safe(figures.fig_scale, T['E2'])
runs = stats.load()
VQ = stats.select(runs, dataset='brats', variant='quantum', n_qubits=4, n_layers=2, skips=True, split='patient', q_trainable=True)
VC = stats.select(runs, dataset='brats', variant='classical', n_qubits=4, skips=True, split='patient')
if 0 in VQ and 0 in VC:
    figures.fig_patient_scatter(VQ, VC, 0)
if P.sync:
    sync.push(note='tables + figures')'''),
    md("Download `results/FIGURES/` and `results/TABLES/result.json` from the state repo (or `tools/hf_state.py pull` on the PC)."),
]

NBS["NB07_segmentation_examples"] = [
    head("NB07", "Segmentation examples (quantum / classical / none) and representative failures",
         "R1.5 (segmentation examples of the three variants), R2 (representative segmentation failures)",
         "E1 seed 0 of all three variants done", "none", "5 min", "`results/FIGURES/fig_examples.pdf`", accel="GPU T4 (or CPU)"),
    code(boot("eval")),
    code('''import torch
from qk import stats, figures, train, store
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
SEED = 0
runs = stats.load()
models, summ = {}, {}
for v in ('quantum', 'classical', 'none'):
    sel = stats.select(runs, dataset='brats', variant=v, n_qubits=4 if v != 'none' else 0, n_layers=2 if v == 'quantum' else 0,
                       skips=True, split='patient', q_trainable=True)
    summ[v] = sel[SEED]
    models[v], _ = train.load_final(sel[SEED]['run_id'], dev)
ex = figures.pick_examples(summ['quantum'], n_typical=3, n_fail=2)
print(ex)
figures.fig_examples(models, ex)
store.save_result('EXAMPLES', {'seed': SEED, 'examples': ex})
if P.sync:
    sync.push(note='examples')'''),
]

NBS["NB09_status"] = [
    head("NB09", "Status of every plan", "(bookkeeping)", "anything", "none", "seconds", "a table", accel="None (CPU)"),
    code(boot()),
    code('''import pandas as pd
from qk import queue
rows = [dict(plan=p, **r) for p in queue.ORDER for r in queue.table(p)]
df = pd.DataFrame(rows)
display(df.groupby(['plan', 'status']).size().unstack(fill_value=0))
df'''),
]


def main():
    for name, cells in NBS.items():
        nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                           "language_info": {"name": "python"},
                                           "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True}},
              "nbformat": 4, "nbformat_minor": 5}
        (OUT / f"{name}.ipynb").write_text(json.dumps(nb, indent=1))
        print("wrote", name)


if __name__ == "__main__":
    main()
