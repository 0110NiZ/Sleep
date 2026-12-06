"""Independent post-run verification and handoff; never trains or selects a model."""
import csv,hashlib,json,shutil
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix,cohen_kappa_score,precision_recall_fscore_support
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.support.shared.project_paths import ROOT, RESULT_ROOT, DATA_DIR, configured
OUT=RESULT_ROOT/'e5_dae';HAND=configured('E5_HANDOVER_DIR', RESULT_ROOT/'e5_handover')
HAND.mkdir(parents=True, exist_ok=True)
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def readcsv(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def save(p,o):p.write_text(json.dumps(o,indent=2,ensure_ascii=False),encoding='utf-8')
def near(a,b):assert np.isclose(float(a),float(b),rtol=1e-10,atol=1e-10),(a,b)
assert load(OUT/'pipeline_status.json')['stage']=='complete'
splits=load(ROOT/'configs/fivefold_subject_splits.json');sels=load(OUT/'all_selections_frozen.json')
conditions=[c['name'] for c in load(ROOT/'configs/noise_conditions_v2.json')['conditions']]
rows=readcsv(OUT/'test_per_fold.csv');assert len(rows)==50
lookup={(int(r['fold']),r['condition']):r for r in rows};assert len(lookup)==50
summary=readcsv(OUT/'test_summary.csv');pooled=load(OUT/'pooled_details.json')
e2={r['condition']:r for r in readcsv(ROOT/'results/E4_wavelet/e2_e4_comparison.csv')}
allpred={n:[[],[]] for n in conditions};total=0;foldrows=[]
stage_rows={(r['condition'],r['stage']):r for r in readcsv(OUT/'stage_summary.csv')};stage_values={}
for f in range(5):
    d=OUT/f'fold{f}';sel=sels[f];hist=load(d/'history.json')
    best=max(hist,key=lambda r:r['validation_macro_f1']);assert best['epoch']==sel['selected_epoch']
    near(best['validation_macro_f1'],sel['validation_macro_f1'])
    assert len(hist)==sel['epochs_run']
    assert hashlib.sha256((d/'best.pth').read_bytes()).hexdigest()==sel['checkpoint_sha256']
    for h in hist:
        vals=load(d/f"validation/epoch{h['epoch']:03d}.json")
        near(np.mean([v['macro_f1'] for v in vals.values()]),h['validation_macro_f1'])
    ids=[];labels=[]
    for name in splits['folds'][f]['test']['files']:
        with np.load(DATA_DIR/name) as z:
            labels.extend(z['y'].tolist());ids.extend(f'{name}:{i}' for i in range(len(z['y'])))
    metrics=load(d/'test_metrics.json')
    for n in conditions:
        with np.load(d/f'predictions_{n}.npz',allow_pickle=False) as z:
            y=z['y_true'];pr=z['y_pred'];assert z['sample_ids'].tolist()==ids;assert y.tolist()==labels
        m=metrics[n];r=lookup[f,n];total+=len(y)
        cm=confusion_matrix(y,pr,labels=range(5));assert cm.tolist()==m['confusion_matrix']
        near(accuracy_score(y,pr),m['accuracy']);near(f1_score(y,pr,average='macro',labels=range(5),zero_division=0),m['macro_f1'])
        near(cohen_kappa_score(y,pr),m['kappa']);near(m['macro_f1']*100,r['macro_f1_pct']);near(m['accuracy']*100,r['accuracy_pct'])
        pp,rr,ff,ss=precision_recall_fscore_support(y,pr,labels=range(5),zero_division=0)
        for i,stage in enumerate(['W','N1','N2','N3','REM']):
            for key,value in [('precision',pp[i]),('recall',rr[i]),('f1',ff[i])]:
                near(value,m['stage_metrics'][stage][key]);stage_values.setdefault((n,stage,key),[]).append(float(value))
        if n=='Clean':assert m['snr_improvement_db'] is None
        else:near(20*np.log10(m['rmse_noisy_uv']/m['rmse_denoised_uv']),m['snr_improvement_db'])
        assert np.isfinite(m['rmse_denoised_uv']) and m['denoise_and_inference_ms_per_epoch']>0
        allpred[n][0].append(y);allpred[n][1].append(pr)
    foldrows.append(dict(fold=f+1,selected_epoch=sel['selected_epoch'],epochs_run=sel['epochs_run'],
        clean_macro_f1_pct=float(lookup[f,'Clean']['macro_f1_pct']),
        noisy_macro_f1_pct=float(np.mean([float(lookup[f,n]['macro_f1_pct']) for n in conditions[1:]]))))
assert total==423080
for (n,stage,key),vals in stage_values.items():
    near(np.mean(vals),stage_rows[n,stage]['mean_'+key]);near(np.std(vals,ddof=1),stage_rows[n,stage]['sd_'+key])
for r in summary:
    n=r['condition'];vals=[float(lookup[f,n]['macro_f1_pct']) for f in range(5)]
    near(np.mean(vals),r['mean_macro_f1_pct']);near(np.std(vals,ddof=1),r['sd_macro_f1_pct'])
    y=np.concatenate(allpred[n][0]);pr=np.concatenate(allpred[n][1])
    assert confusion_matrix(y,pr,labels=range(5)).tolist()==pooled[n]['confusion_matrix']
    near(f1_score(y,pr,labels=range(5),average='macro',zero_division=0),pooled[n]['macro_f1'])
overall=load(OUT/'overall.json');nv=[r['noisy_macro_f1_pct'] for r in foldrows]
near(np.mean(nv),overall['noisy_macro_f1_mean_pct']);near(np.std(nv,ddof=1),overall['noisy_macro_f1_sd_pp'])
HAND.mkdir(parents=True,exist_ok=True);fig=HAND/'figures';fig.mkdir(exist_ok=True)
for name in ['test_per_fold.csv','test_summary.csv','stage_summary.csv','pooled_details.json','overall.json','all_selections_frozen.json','manifest.json','data_audit.json','e2_reproduction.json']:
    shutil.copy2(OUT/name,HAND/name)
for f in range(5):
    dest=HAND/f'fold{f}';dest.mkdir(exist_ok=True)
    for name in ['history.json','selection.json','test_metrics.json']:shutil.copy2(OUT/f'fold{f}'/name,dest/name)
    shutil.copytree(OUT/f'fold{f}/validation',dest/'validation',dirs_exist_ok=True)
audit=dict(status='passed',prediction_files=50,predictions_checked=total,checks=['sample IDs and ground-truth labels against original test NPZ','50 confusion matrices, accuracy, Macro-F1, kappa, stage precision/recall/F1','pooled confusion matrices and Macro-F1','validation selection across all epochs and checkpoint hashes','condition means and sample SD; nine-noise within-fold averaging','RMSE/SNR algebraic consistency; not a fresh signal reconstruction rerun'],folds=foldrows)
save(HAND/'final_verification.json',audit)
comparison=[]
for r in summary:
    n=r['condition'];comparison.append(dict(condition=n,e2=float(e2[n]['e2_mean']),e4=float(e2[n]['e4_mean']),e5=float(r['mean_macro_f1_pct']),e5_sd=float(r['sd_macro_f1_pct']),delta_e5_e2=float(r['mean_macro_f1_pct'])-float(e2[n]['e2_mean'])))
with (HAND/'e2_e4_e5_comparison.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(comparison[0]));w.writeheader();w.writerows(comparison)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig1,ax=plt.subplots(figsize=(12,5));xx=np.arange(10)
for offset,key,label,color in [(-.25,'e2','E2: Noisy baseline','#8894a0'),(0,'e4','E4: Wavelet','#e0a34e'),(.25,'e5','E5: DAE','#315880')]:
    ax.bar(xx+offset,[r[key] for r in comparison],.25,label=label,color=color)
ax.set_xticks(xx,[r['condition'].replace('_','\n') for r in comparison]);ax.set_ylabel('Five-fold mean Macro-F1 (%)');ax.set_ylim(0,100);ax.legend(ncol=3);fig1.tight_layout();fig1.savefig(fig/'condition_comparison.png',dpi=180);plt.close(fig1)
fig1,ax=plt.subplots(figsize=(8,4));means=[58.14146253053502,55.9807818796,62.930486337362495,np.mean(nv)]
ax.bar(['E2 baseline','E3 band-pass','E4 wavelet','E5 DAE'],means,color=['#8894a0','#a8bdc9','#e0a34e','#315880'])
for i,v in enumerate(means):ax.text(i,v+1,f'{v:.2f}%',ha='center')
ax.set_ylim(0,85);ax.set_ylabel('Nine-noise mean Macro-F1 (%)');fig1.tight_layout();fig1.savefig(fig/'overall_comparison.png',dpi=180);plt.close(fig1)
fig1,axs=plt.subplots(1,2,figsize=(11,4))
for f in range(5):
    hist=load(OUT/f'fold{f}/history.json');x=[h['epoch'] for h in hist]
    axs[0].plot(x,[h['train_mse_scaled'] for h in hist],label=f'Fold {f+1}')
    axs[1].plot(x,[h['validation_macro_f1']*100 for h in hist],label=f'Fold {f+1}')
axs[0].set_ylabel('Training MSE / training RMS squared');axs[1].set_ylabel('Ten-condition validation Macro-F1 (%)')
for ax in axs:ax.set_xlabel('Epoch');ax.legend()
fig1.tight_layout();fig1.savefig(fig/'training_validation_curves.png',dpi=180);plt.close(fig1)
fig1,axs=plt.subplots(2,5,figsize=(17,7))
for ax,n in zip(axs.flat,conditions):
    cm=np.asarray(pooled[n]['confusion_matrix']);norm=cm/cm.sum(axis=1,keepdims=True)
    ax.imshow(norm,vmin=0,vmax=1,cmap='Blues');ax.set_title(n.replace('_',' '));ax.set_xticks(range(5),['W','N1','N2','N3','REM'],rotation=45);ax.set_yticks(range(5),['W','N1','N2','N3','REM'])
    for i in range(5):
        for j in range(5):ax.text(j,i,f'{100*norm[i,j]:.0f}',ha='center',va='center',fontsize=7,color='white' if norm[i,j]>.5 else 'black')
fig1.suptitle('Pooled confusion matrices: row percentages (true rows, predicted columns)');fig1.tight_layout();fig1.savefig(fig/'pooled_confusion_matrices.png',dpi=180);plt.close(fig1)
clean = next(row for row in comparison if row['condition'] == 'Clean')
noisy_reference = e2['Nine-noise average']
e2_noisy_mean = float(noisy_reference['e2_mean'])
e4_noisy_mean = float(noisy_reference['e4_mean'])
noisy_mean = np.mean(nv)
noisy_sd = np.std(nv, ddof=1)

lines = [
    '# E5 Denoising Autoencoder Results',
    '',
    f'Across nine simulated noise conditions, the DAE reached **{noisy_mean:.2f}% mean test Macro-F1**. '
    f'The differences were {noisy_mean - e2_noisy_mean:+.2f} percentage points relative to the E2 baseline '
    f'and {noisy_mean - e4_noisy_mean:+.2f} relative to E4 wavelet denoising. '
    f"On clean EEG, E5 scored **{clean['e5']:.2f}%** ({clean['delta_e5_e2']:+.2f} points relative to E2).",
    '',
    '## Results by noise condition',
    '',
    'Scores are five-fold mean Macro-F1 (%). The E5 column also shows the sample standard deviation. '
    'Differences are calculated before rounding and reported in percentage points (pp).',
    '',
    '| Condition | E2 baseline | E4 wavelet | E5 DAE | E5 minus E2 (pp) |',
    '|---|---:|---:|---:|---:|',
]
for row in comparison:
    lines.append(
        f"| {row['condition']} | {row['e2']:.2f} | {row['e4']:.2f} | "
        f"{row['e5']:.2f} ± {row['e5_sd']:.2f} | {row['delta_e5_e2']:+.2f} |"
    )
lines.append(
    f'| Nine-noise average | {e2_noisy_mean:.2f} | {e4_noisy_mean:.2f} | '
    f'{noisy_mean:.2f} ± {noisy_sd:.2f} | {noisy_mean - e2_noisy_mean:+.2f} |'
)
medium_gaussian = next(row for row in summary if row['condition'] == 'Gaussian_Medium')
low_gaussian = next(row for row in summary if row['condition'] == 'Gaussian_Low')
lines.extend([
    '',
    f"Under medium Gaussian noise, the DAE had a mean reconstruction RMSE of "
    f"{float(medium_gaussian['mean_rmse_denoised_uv']):.2f} µV and a sleep-staging Macro-F1 of "
    f"{float(medium_gaussian['mean_macro_f1_pct']):.2f}%. Under low Gaussian noise, the mean change "
    f"in signal-to-noise ratio was {float(low_gaussian['mean_snr_improvement_db']):+.2f} dB.",
    '',
    '## Results by fold',
    '',
    'The noisy score gives each of the nine noise conditions equal weight within a fold. '
    'The selected epoch is the checkpoint chosen on validation data.',
    '',
    '| Fold | Training epochs | Selected epoch | Clean Macro-F1 (%) | Mean noisy Macro-F1 (%) |',
    '|---|---:|---:|---:|---:|',
])
for row in foldrows:
    lines.append(
        f"| {row['fold']} | {row['epochs_run']} | {row['selected_epoch']} | "
        f"{row['clean_macro_f1_pct']:.2f} | {row['noisy_macro_f1_pct']:.2f} |"
    )
training_hours = sum(selection['training_and_validation_seconds'] for selection in sels) / 3600
mean_latency = np.mean([float(row['mean_denoise_and_inference_ms_per_epoch']) for row in summary])
lines.extend([
    '',
    f'Training and validation across all five folds took {training_hours:.2f} hours. CPU denoising '
    f'and classification averaged {mean_latency:.3f} ms per 30-second EEG segment after warm-up, '
    'excluding noise generation and disk reads.',
])
(HAND / 'E5_RESULT_REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print(json.dumps(dict(audit='passed',samples=total,overall=overall,folds=foldrows,handoff=str(HAND)),ensure_ascii=False))
