"""
FULL-RECORD BASELINE FIT (Gate C2 of HANDOFF_TO_CLAUDE_CODE.md)
================================================================
Single best-fit model trained on ALL 28 displacement observations
(train_fraction=1.0 — no train/test split). For §5.1 parameter
identification per D2.

Mirrors STEP 1 of scripts/bootstrap_ensemble.py exactly (same seeds,
same EPOCHS, same lr, same loss, same architecture). Saves to
data/baseline_full.npz.
"""
import os, sys, json, time
import torch
import numpy as np

v5_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Version 5')
sys.path.insert(0, v5_dir)
os.chdir(v5_dir)

from final_correction_minor_creek import (
    DifferentiableGeomechanicsSimulator, load_minor_creek_data,
    set_seed, PhysicalConstants, device,
)

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
os.makedirs(DATA_DIR, exist_ok=True)

EPOCHS = 10000
H_s = PhysicalConstants.H_shear

print("=" * 70)
print("FULL-RECORD BASELINE FIT (all 28 disp obs, no train/test split)")
print("=" * 70)

set_seed(42)
data = load_minor_creek_data(train_fraction=1.0, verbose=False)
model_best = DifferentiableGeomechanicsSimulator(random_init=False).to(device)

optimizer = torch.optim.Adam(model_best.parameters(), lr=5e-3)
scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=2000)

hist = {k: [] for k in ['epoch', 'loss', 'loss_u', 'loss_pw',
                         'phi', 'mu', 'alpha', 'tau_rise', 'tau_fall', 'eta', 'pw_baseline']}

for epoch in range(EPOCHS):
    model_best.train(); optimizer.zero_grad()
    dpw, up, gd, fv, se = model_best(data['precip'], data['t_days'])
    lu = torch.mean((up[data['train_disp_indices']] - data['train_u_obs']) ** 2)
    lp = torch.mean(((dpw[data['train_pw_indices']] - data['delta_pw_obs'][data['train_pw_indices']]) / 10) ** 2)
    ly = 0.01 * torch.mean(torch.nn.functional.relu(-fv) ** 2)
    loss = lp + lu + ly
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model_best.parameters(), 1.0)
    optimizer.step(); scheduler.step()
    if epoch % 50 == 0 or epoch == EPOCHS - 1:
        p = model_best.get_all_params_numpy()
        hist['epoch'].append(epoch)
        hist['loss'].append(loss.item())
        hist['loss_u'].append(lu.item())
        hist['loss_pw'].append(lp.item())
        for k in ['phi', 'mu', 'alpha', 'tau_rise', 'tau_fall', 'eta', 'pw_baseline']:
            hist[k].append(p[k])
    if epoch % 2500 == 0:
        print(f"  Epoch {epoch:5d} | phi={model_best.get_all_params_numpy()['phi']:.2f}")

params_best = model_best.get_all_params_numpy()
print(f"  Done: phi={params_best['phi']:.2f}, alpha={params_best['alpha']:.2f}")

model_best.eval()
with torch.no_grad():
    dpw, up, gd, fv, se = model_best(data['precip'], data['t_days'])

t_np = data['t_days'].cpu().numpy()
prec_np = data['precip'].cpu().numpy()
u_best = up.cpu().numpy()
pw_best = dpw.cpu().numpy()
f_best = fv.cpu().numpy()
gd_best = gd.cpu().numpy()
pw_obs = data['delta_pw_obs'].cpu().numpy()

# All 28 obs are in train; test set is empty
all_idx = data['train_disp_indices'].cpu().numpy()
all_obs = data['train_u_obs'].cpu().numpy()

rmse_full = np.sqrt(np.mean((u_best[all_idx] - all_obs) ** 2))
r_pw = np.corrcoef(pw_best[data['train_pw_indices'].cpu().numpy()],
                    pw_obs[data['train_pw_indices'].cpu().numpy()])[0, 1]

print(f"\n  Full-record (in-sample) metrics:")
print(f"    N obs       = {len(all_obs)}")
print(f"    RMSE        = {rmse_full * 1000:.1f} mm")
print(f"    Pressure r  = {r_pw:.3f}")
print(f"    Yield range = [{f_best.min():.2f}, {f_best.max():.2f}] kPa")

residuals = all_obs - u_best[all_idx]

np.savez(os.path.join(DATA_DIR, 'baseline_full.npz'),
         t_days=t_np, precip=prec_np,
         u_pred=u_best, pw_pred=pw_best, f_val=f_best, gamma_dot=gd_best,
         pw_obs=pw_obs,
         all_disp_idx=all_idx, all_u_obs=all_obs,
         pw_idx=data['train_pw_indices'].cpu().numpy(),
         residuals=residuals,
         rmse_full_mm=np.array(rmse_full * 1000),
         **{f'param_{k}': v for k, v in params_best.items()},
         **{f'hist_{k}': np.array(v) for k, v in hist.items()})
print(f"\n  Saved: data/baseline_full.npz")
print("=" * 70)
print("DONE")
print("=" * 70)
