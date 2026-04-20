"""Parametric bootstrap UQ (N=20 residual-resampling replicates) + stress test propagation."""
import os, sys, json, time
import torch
import numpy as np

# --- SETUP ---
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

# --- STEP 1: Train best-fit model ---
print("=" * 70)
print("STEP 1: Training best-fit model")
print("=" * 70)

set_seed(42)
data = load_minor_creek_data(train_fraction=0.33, verbose=False)
model_best = DifferentiableGeomechanicsSimulator(random_init=False).to(device)

optimizer = torch.optim.Adam(model_best.parameters(), lr=5e-3)
scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=2000)

# Training history for baseline figure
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

# Get best-fit predictions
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

tr_idx = data['train_disp_indices'].cpu().numpy()
te_idx = data['test_disp_indices'].cpu().numpy()
tr_u = data['train_u_obs'].cpu().numpy()
te_u = data['test_u_obs'].cpu().numpy()
all_idx = np.concatenate([tr_idx, te_idx])
all_obs = np.concatenate([tr_u, te_u])

rmse_best = np.sqrt(np.mean((u_best[all_idx] - all_obs) ** 2))
r_pw = np.corrcoef(pw_best[data['train_pw_indices'].cpu().numpy()],
                    pw_obs[data['train_pw_indices'].cpu().numpy()])[0, 1]

print(f"\n  Best-fit metrics:")
print(f"    RMSE = {rmse_best * 1000:.1f} mm ({rmse_best / 1.26 * 100:.1f}%)")
print(f"    Pressure r = {r_pw:.3f}")
print(f"    Yield range = [{f_best.min():.2f}, {f_best.max():.2f}] kPa")

# --- STEP 2: Compute residuals at observation points ---
print("\n" + "=" * 70)
print("STEP 2: Computing residuals for bootstrap")
print("=" * 70)

u_pred_at_obs = u_best[all_idx]  # best-fit predictions at observation times
residuals = all_obs - u_pred_at_obs  # observed - predicted

print(f"  N observations: {len(residuals)}")
print(f"  Residual mean: {residuals.mean() * 1000:.2f} mm")
print(f"  Residual std:  {residuals.std() * 1000:.2f} mm")
print(f"  Residual range: [{residuals.min() * 1000:.1f}, {residuals.max() * 1000:.1f}] mm")

# --- STEP 3: Bootstrap resampling + retraining ---
print("\n" + "=" * 70)
print(f"STEP 3: Parametric bootstrap ({N_BOOTSTRAP} replicates)")
print("=" * 70)

# Stress test scenarios
scens = {
    'baseline': prec_np,
    'plus_50': prec_np * 1.5,
    'double_peaks': np.where(prec_np > 0.03, prec_np * 2, prec_np),
}

# Storage
boot_params = {k: [] for k in ['phi', 'mu', 'alpha', 'tau_rise', 'tau_fall', 'eta', 'pw_baseline']}
boot_test_rmse = []
boot_u_baseline = []  # baseline displacement trajectories
boot_stress = {name: {'u': [], 'v': []} for name in scens}

t_start = time.time()

for b in range(N_BOOTSTRAP):
    # --- Bootstrap resample residuals ---
    np.random.seed(2000 + b)
    resamp_idx = np.random.choice(len(residuals), size=len(residuals), replace=True)
    resampled_residuals = residuals[resamp_idx]

    # Create synthetic observations: u*_i = u_pred_best_i + resampled_residual_i
    u_star = u_pred_at_obs + resampled_residuals
    u_star = np.maximum(u_star, 0)  # enforce non-negative displacement

    # Split back into train/test
    n_train = len(tr_idx)
    u_star_train = torch.tensor(u_star[:n_train], dtype=torch.float32, device=device)
    u_star_test = u_star[n_train:]

    # --- Retrain model on synthetic data ---
    set_seed(3000 + b)
    model_b = DifferentiableGeomechanicsSimulator(random_init=True).to(device)
    opt_b = torch.optim.Adam(model_b.parameters(), lr=5e-3)
    sch_b = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt_b, T_0=2000)

    for epoch in range(EPOCHS):
        model_b.train(); opt_b.zero_grad()
        dpw, up_b, gd_b, fv_b, se_b = model_b(data['precip'], data['t_days'])

        # Use BOOTSTRAPPED displacement observations
        u_at_train = up_b[data['train_disp_indices']]
        lu = torch.mean((u_at_train - u_star_train) ** 2)

        # Pore pressure loss unchanged (same observations)
        pw_train = dpw[data['train_pw_indices']]
        pw_obs_train = data['delta_pw_obs'][data['train_pw_indices']]
        lp = torch.mean(((pw_train - pw_obs_train) / 10) ** 2)

        ly = 0.01 * torch.mean(torch.nn.functional.relu(-fv_b) ** 2)
        loss = lp + lu + ly
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model_b.parameters(), 1.0)
        opt_b.step(); sch_b.step()

    # --- Extract results ---
    model_b.eval()
    pb = model_b.get_all_params_numpy()
    for k in boot_params:
        boot_params[k].append(pb[k])

    # Test RMSE against ORIGINAL test observations (not bootstrapped)
    with torch.no_grad():
        dpw, up_b, gd_b, fv_b, se_b = model_b(data['precip'], data['t_days'])
    u_b = up_b.cpu().numpy()
    te_rmse = np.sqrt(np.mean((u_b[te_idx] - te_u) ** 2))
    boot_test_rmse.append(te_rmse)

    # Baseline trajectory
    boot_u_baseline.append(u_b)

    # Stress test scenarios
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
          f"test_RMSE={te_rmse * 1000:.1f}mm | "
          f"ETA: {remaining / 60:.0f}min")

total_time = time.time() - t_start
print(f"\nBootstrap complete: {total_time:.0f}s ({total_time / 60:.1f} min)")

# --- STEP 4: Compute statistics ---
print("\n" + "=" * 70)
print("STEP 4: Bootstrap statistics")
print("=" * 70)

print("\n  PARAMETER UNCERTAINTY (bootstrap):")
for k in ['phi', 'mu', 'alpha', 'tau_rise', 'tau_fall', 'eta', 'pw_baseline']:
    vals = np.array(boot_params[k])
    cv = vals.std() / vals.mean() * 100 if vals.mean() != 0 else 0
    print(f"    {k:15s}: {vals.mean():.4f} +/- {vals.std():.4f}  "
          f"(range: {vals.min():.4f} - {vals.max():.4f}, CV={cv:.1f}%)")

print(f"\n  TEST RMSE (bootstrap):")
rmse_arr = np.array(boot_test_rmse) * 1000
print(f"    Mean: {rmse_arr.mean():.1f} mm, Std: {rmse_arr.std():.1f} mm")
print(f"    Range: {rmse_arr.min():.1f} - {rmse_arr.max():.1f} mm")

print(f"\n  STRESS TEST DISPLACEMENT UNCERTAINTY:")
for name in scens:
    arr = np.array(boot_stress[name]['u'])
    finals = arr[:, -1]
    print(f"    {name:15s}: {finals.mean():.3f} +/- {finals.std():.3f} m  "
          f"(range: {finals.min():.3f} - {finals.max():.3f})")

# --- STEP 5: Save all data ---
print("\n" + "=" * 70)
print("STEP 5: Saving data")
print("=" * 70)

# Baseline data
np.savez(os.path.join(DATA_DIR, 'baseline_year1.npz'),
         t_days=t_np, precip=prec_np,
         u_pred=u_best, pw_pred=pw_best, f_val=f_best, gamma_dot=gd_best,
         pw_obs=pw_obs,
         train_disp_idx=tr_idx, test_disp_idx=te_idx,
         train_u_obs=tr_u, test_u_obs=te_u,
         train_pw_idx=data['train_pw_indices'].cpu().numpy(),
         residuals=residuals,
         **{f'param_{k}': v for k, v in params_best.items()},
         **{f'hist_{k}': np.array(v) for k, v in hist.items()})
print(f"  Saved: data/baseline.npz")

# Stress test data
stress_save = {'t_days': t_np}
for name, pr in scens.items():
    pt = torch.tensor(pr, dtype=torch.float32, device=device)
    with torch.no_grad():
        dp, up2, gd2, fv2, se2 = model_best(pt, data['t_days'])
    stress_save[f'{name}_u'] = up2.cpu().numpy()
    stress_save[f'{name}_v'] = gd2.cpu().numpy() * H_s * 1000
    stress_save[f'{name}_precip'] = pr
    stress_save[f'{name}_rain_total'] = np.sum(pr) * 1000
np.savez(os.path.join(DATA_DIR, 'stress_test.npz'), **stress_save)
print(f"  Saved: data/stress_test.npz")

# Bootstrap ensemble data
ens_save = {
    't_days': t_np,
    'method': 'parametric_bootstrap_residual_resampling',
    'n_bootstrap': N_BOOTSTRAP,
    'test_rmse': np.array(boot_test_rmse),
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
np.savez(os.path.join(DATA_DIR, 'bootstrap_ensemble_year1.npz'), **ens_save)
print(f"  Saved: data/bootstrap_ensemble.npz")

# Summary JSON
summary = {
    'method': 'parametric_bootstrap_residual_resampling',
    'n_bootstrap': N_BOOTSTRAP,
    'best_fit': {k: float(v) for k, v in params_best.items()},
    'best_fit_metrics': {
        'train_rmse_mm': float(np.sqrt(np.mean((u_best[tr_idx] - tr_u) ** 2)) * 1000),
        'test_rmse_mm': float(np.sqrt(np.mean((u_best[te_idx] - te_u) ** 2)) * 1000),
        'overall_rmse_mm': float(rmse_best * 1000),
        'pw_r_train': float(r_pw),
        'f_min': float(f_best.min()),
        'f_max': float(f_best.max()),
    },
    'bootstrap_params': {
        k: {'mean': float(np.mean(v)), 'std': float(np.std(v)),
            'min': float(np.min(v)), 'max': float(np.max(v)),
            'cv_pct': float(np.std(v) / np.mean(v) * 100) if np.mean(v) != 0 else 0}
        for k, v in boot_params.items()
    },
    'bootstrap_test_rmse': {
        'mean_mm': float(rmse_arr.mean()), 'std_mm': float(rmse_arr.std()),
        'min_mm': float(rmse_arr.min()), 'max_mm': float(rmse_arr.max()),
    },
    'stress_test_bootstrap': {
        name: {
            'u_final_mean': float(np.array(boot_stress[name]['u'])[:, -1].mean()),
            'u_final_std': float(np.array(boot_stress[name]['u'])[:, -1].std()),
            'u_final_min': float(np.array(boot_stress[name]['u'])[:, -1].min()),
            'u_final_max': float(np.array(boot_stress[name]['u'])[:, -1].max()),
        }
        for name in scens
    },
}

with open(os.path.join(DATA_DIR, 'metrics_summary.json'), 'w') as f:
    json.dump(summary, f, indent=2)
print(f"  Saved: data/metrics_summary.json")

print("\n" + "=" * 70)
print("ALL DONE")
print("=" * 70)
print(f"Total time: {total_time / 60:.1f} min")
print(f"\nData saved to: {DATA_DIR}/")
print(f"  baseline.npz           — best-fit model + training history")
print(f"  stress_test.npz        — 3 scenarios (best-fit)")
print(f"  bootstrap_ensemble.npz — {N_BOOTSTRAP} bootstrap replicates (all scenarios)")
print(f"  metrics_summary.json   — all key numbers")
print(f"\nUse plot_from_saved.py to generate figures instantly.")
