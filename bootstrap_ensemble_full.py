"""
Full-record bootstrap (all 28 obs, train_fraction=1.0).
Same residual-resampling as bootstrap_ensemble.py but for §5.1 in-sample UQ.
Saves to data/bootstrap_ensemble_full.npz.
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

N_BOOTSTRAP = 20
EPOCHS = 10000
H_s = PhysicalConstants.H_shear

# --- STEP 1: Best-fit on full record ---
print("=" * 70)
print("STEP 1: Best-fit (full record, all 28 obs)")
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

all_idx = data['train_disp_indices'].cpu().numpy()
all_obs = data['train_u_obs'].cpu().numpy()

rmse_best = np.sqrt(np.mean((u_best[all_idx] - all_obs) ** 2))
print(f"  Best-fit in-sample RMSE = {rmse_best * 1000:.1f} mm  (N={len(all_obs)})")

# --- STEP 2: Residuals on the full record ---
u_pred_at_obs = u_best[all_idx]
residuals = all_obs - u_pred_at_obs
print(f"\n  Residuals: mean={residuals.mean()*1000:.2f} mm, std={residuals.std()*1000:.2f} mm")

# --- STEP 3: Bootstrap loop ---
print("\n" + "=" * 70)
print(f"STEP 3: Parametric bootstrap ({N_BOOTSTRAP} replicates, full record)")
print("=" * 70)

scens = {
    'baseline': prec_np,
    'plus_50': prec_np * 1.5,
    'double_peaks': np.where(prec_np > 0.03, prec_np * 2, prec_np),
}

boot_params = {k: [] for k in ['phi', 'mu', 'alpha', 'tau_rise', 'tau_fall', 'eta', 'pw_baseline']}
boot_in_rmse = []
boot_u_baseline = []
boot_stress = {name: {'u': [], 'v': []} for name in scens}

t_start = time.time()

for b in range(N_BOOTSTRAP):
    np.random.seed(2000 + b)
    resamp_idx = np.random.choice(len(residuals), size=len(residuals), replace=True)
    resampled_residuals = residuals[resamp_idx]

    u_star = u_pred_at_obs + resampled_residuals
    u_star = np.maximum(u_star, 0)

    # All 28 obs feed the loss; no held-out split
    u_star_train = torch.tensor(u_star, dtype=torch.float32, device=device)

    set_seed(3000 + b)
    model_b = DifferentiableGeomechanicsSimulator(random_init=True).to(device)
    opt_b = torch.optim.Adam(model_b.parameters(), lr=5e-3)
    sch_b = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt_b, T_0=2000)

    for epoch in range(EPOCHS):
        model_b.train(); opt_b.zero_grad()
        dpw, up_b, gd_b, fv_b, se_b = model_b(data['precip'], data['t_days'])
        u_at_train = up_b[data['train_disp_indices']]
        lu = torch.mean((u_at_train - u_star_train) ** 2)
        pw_train = dpw[data['train_pw_indices']]
        pw_obs_train = data['delta_pw_obs'][data['train_pw_indices']]
        lp = torch.mean(((pw_train - pw_obs_train) / 10) ** 2)
        ly = 0.01 * torch.mean(torch.nn.functional.relu(-fv_b) ** 2)
        loss = lp + lu + ly
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model_b.parameters(), 1.0)
        opt_b.step(); sch_b.step()

    model_b.eval()
    pb = model_b.get_all_params_numpy()
    for k in boot_params:
        boot_params[k].append(pb[k])

    # In-sample RMSE against the ORIGINAL (un-bootstrapped) 28 obs
    with torch.no_grad():
        dpw, up_b, gd_b, fv_b, se_b = model_b(data['precip'], data['t_days'])
    u_b = up_b.cpu().numpy()
    in_rmse = np.sqrt(np.mean((u_b[all_idx] - all_obs) ** 2))
    boot_in_rmse.append(in_rmse)

    boot_u_baseline.append(u_b)

    for name, pr in scens.items():
        pt = torch.tensor(pr, dtype=torch.float32, device=device)
        with torch.no_grad():
            dp2, up2, gd2, fv2, se2 = model_b(pt, data['t_days'])
        boot_stress[name]['u'].append(up2.cpu().numpy())
        boot_stress[name]['v'].append(gd2.cpu().numpy() * H_s * 1000)

    elapsed = time.time() - t_start
    avg = elapsed / (b + 1)
    remaining = avg * (N_BOOTSTRAP - b - 1)
    print(f"  Bootstrap {b + 1:2d}/{N_BOOTSTRAP} | phi={pb['phi']:.2f} | "
          f"mu={pb['mu']:.2e} | alpha={pb['alpha']:.2f} | "
          f"in_RMSE={in_rmse * 1000:.1f}mm | ETA: {remaining / 60:.0f}min")

total_time = time.time() - t_start
print(f"\nBootstrap complete: {total_time / 60:.1f} min")

# --- STEP 4: Stats ---
print("\n" + "=" * 70)
print("STEP 4: Bootstrap statistics (full record)")
print("=" * 70)

print("\n  PARAMETER UNCERTAINTY:")
for k in ['phi', 'mu', 'alpha', 'tau_rise', 'tau_fall', 'eta', 'pw_baseline']:
    vals = np.array(boot_params[k])
    cv = vals.std() / vals.mean() * 100 if vals.mean() != 0 else 0
    print(f"    {k:15s}: {vals.mean():.4f} +/- {vals.std():.4f}  CV={cv:.1f}%")

rmse_arr = np.array(boot_in_rmse) * 1000
print(f"\n  IN-SAMPLE RMSE: Mean: {rmse_arr.mean():.1f} mm, Std: {rmse_arr.std():.1f} mm")
print(f"                  Range: {rmse_arr.min():.1f} - {rmse_arr.max():.1f} mm")

# --- STEP 5: Save ---
ens_save = {
    't_days': t_np,
    'method': 'parametric_bootstrap_residual_resampling_full_record',
    'rmse_kind': 'in_sample',
    'n_bootstrap': N_BOOTSTRAP,
    'test_rmse': np.array(boot_in_rmse),  # alias for downstream-script compat
    'in_sample_rmse': np.array(boot_in_rmse),
    'obs_idx': all_idx,
    'obs_u': all_obs,
}
for k, v in boot_params.items():
    ens_save[f'param_{k}'] = np.array(v)
for name in scens:
    arr_u = np.array(boot_stress[name]['u'])
    arr_v = np.array(boot_stress[name]['v'])
    ens_save[f'{name}_u_all'] = arr_u
    ens_save[f'{name}_v_all'] = arr_v
    ens_save[f'{name}_u_mean'] = arr_u.mean(axis=0)
    ens_save[f'{name}_u_std'] = arr_u.std(axis=0)
    ens_save[f'{name}_u_min'] = arr_u.min(axis=0)
    ens_save[f'{name}_u_max'] = arr_u.max(axis=0)
    ens_save[f'{name}_v_mean'] = arr_v.mean(axis=0)
    ens_save[f'{name}_v_std'] = arr_v.std(axis=0)
    ens_save[f'{name}_v_min'] = arr_v.min(axis=0)
    ens_save[f'{name}_v_max'] = arr_v.max(axis=0)

np.savez(os.path.join(DATA_DIR, 'bootstrap_ensemble_full.npz'), **ens_save)
print(f"\n  Saved: data/bootstrap_ensemble_full.npz")
print("=" * 70)
print("DONE")
print("=" * 70)
