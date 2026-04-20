"""
Multi-site validation — Boulder Creek + Mud Creek (InSAR only, no piezometry).
Recovers phi and compares against Li et al. (2023) Table 2.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import time
import sys
import os
import openpyxl

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Version 5'))

from final_correction_minor_creek import (
    sigmoid_bounds, inverse_sigmoid_bounds, set_seed, device
)

class SiteConstants:
    def __init__(self, name, H, H_shear, theta_deg, gamma_sat):
        self.name = name
        self.H = H
        self.H_shear = H_shear
        self.theta_deg = theta_deg
        self.theta_rad = np.radians(theta_deg)
        self.gamma_sat = gamma_sat
        self.sigma_total = gamma_sat * H * np.cos(self.theta_rad) ** 2
        self.tau = gamma_sat * H * np.sin(self.theta_rad) * np.cos(self.theta_rad)

BOULDER_CREEK = SiteConstants("Boulder Creek", H=40.0, H_shear=1.0, theta_deg=15.0, gamma_sat=22.0)
MUD_CREEK = SiteConstants("Mud Creek", H=20.0, H_shear=1.0, theta_deg=32.0, gamma_sat=22.0)

def load_site_data(sheet_name, site_constants, excel_path=None, train_fraction=0.5):
    if excel_path is None:
        excel_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data_2_other_landslides.xlsx')
    
    wb = openpyxl.load_workbook(excel_path, data_only=True)
    ws = wb[sheet_name]
    rows = list(ws.iter_rows(values_only=True))
    
    # Parse precipitation (columns A,B) and displacement (columns D/E or E/F)
    if sheet_name == 'Sheet1':  # Boulder Creek
        years_precip = [r[0] for r in rows[1:] if r[0] is not None]
        precip_vals = [r[1] for r in rows[1:] if r[1] is not None]
        years_disp = [r[4] for r in rows[1:] if r[4] is not None]
        disp_vals = [r[5] for r in rows[1:] if r[5] is not None]
    else:  # Mud Creek
        years_precip = [r[0] for r in rows[1:] if r[0] is not None]
        precip_vals = [r[1] for r in rows[1:] if r[1] is not None]
        years_disp = [r[3] for r in rows[1:] if r[3] is not None]
        disp_vals = [r[4] for r in rows[1:] if r[4] is not None]
    
    years_precip = np.array(years_precip, dtype=float)
    precip_vals = np.array(precip_vals, dtype=float)
    years_disp = np.array(years_disp, dtype=float)
    disp_vals = np.array(disp_vals, dtype=float)
    
    # Convert years to days (relative to start of precipitation record)
    t0 = years_precip[0]
    t_days_precip = (years_precip - t0) * 365.25
    t_days_disp = (years_disp - t0) * 365.25
    
    # Interpolate precipitation to regular daily grid
    t_max = max(t_days_precip[-1], t_days_disp[-1])
    t_daily = np.arange(0, t_max + 1, 1.0)  # daily
    precip_daily = np.interp(t_daily, t_days_precip, precip_vals)
    
    # Map displacement observation times to nearest daily index
    disp_indices = np.array([np.argmin(np.abs(t_daily - dt)) for dt in t_days_disp])
    
    # Train/test split
    n_total_disp = len(disp_vals)
    n_train_disp = int(n_total_disp * train_fraction)
    
    train_disp_indices = disp_indices[:n_train_disp]
    train_disp_vals = disp_vals[:n_train_disp]
    test_disp_indices = disp_indices[n_train_disp:]
    test_disp_vals = disp_vals[n_train_disp:]
    
    print(f"  {site_constants.name}: {len(t_daily)} daily pts, "
          f"{n_train_disp} train + {n_total_disp - n_train_disp} test disp obs, "
          f"u_max={disp_vals.max():.3f}m")
    
    return {
        't_days': torch.tensor(t_daily, dtype=torch.float32, device=device),
        'precip': torch.tensor(precip_daily, dtype=torch.float32, device=device),
        'train_disp_indices': torch.tensor(train_disp_indices, dtype=torch.long, device=device),
        'train_u_obs': torch.tensor(train_disp_vals, dtype=torch.float32, device=device),
        'test_disp_indices': torch.tensor(test_disp_indices, dtype=torch.long, device=device),
        'test_u_obs': torch.tensor(test_disp_vals, dtype=torch.float32, device=device),
        't_days_np': t_daily,
        'precip_np': precip_daily,
        'u_obs_np': disp_vals,
        't_disp_np': t_days_disp,
        'disp_indices': disp_indices,
        'train_end_time': t_days_disp[n_train_disp - 1] if n_train_disp > 0 else 0,
        'site': site_constants,
    }

class SiteAdaptiveSimulator(nn.Module):
    """Same architecture as Minor Creek but with site-specific stress geometry."""
    
    def __init__(self, site_constants, random_init=False):
        super().__init__()
        self.site = site_constants
        
        # Hydrological parameters (same structure)
        tau_rise_init = 25.0 + (np.random.uniform(-10, 10) if random_init else 0)
        tau_fall_init = 80.0 + (np.random.uniform(-30, 30) if random_init else 0)
        eta_init = 150.0 + (np.random.uniform(-50, 50) if random_init else 0)
        pw_min_init = 3.0 + (np.random.uniform(-1, 1) if random_init else 0)
        pw_0_init = 1.0 + (np.random.uniform(-0.5, 0.5) if random_init else 0)
        
        tau_rise_init = np.clip(tau_rise_init, 6, 99)
        tau_fall_init = np.clip(tau_fall_init, 21, 199)
        eta_init = np.clip(eta_init, 51, 399)
        pw_min_init = np.clip(pw_min_init, 0.6, 7.9)
        pw_0_init = np.clip(pw_0_init, 0.1, 4.9)
        
        self.raw_tau_rise = nn.Parameter(torch.tensor(
            inverse_sigmoid_bounds(tau_rise_init, 5.0, 100.0), device=device, dtype=torch.float32))
        self.raw_tau_fall = nn.Parameter(torch.tensor(
            inverse_sigmoid_bounds(tau_fall_init, 20.0, 200.0), device=device, dtype=torch.float32))
        self.raw_eta = nn.Parameter(torch.tensor(
            inverse_sigmoid_bounds(eta_init, 50.0, 400.0), device=device, dtype=torch.float32))
        self.raw_pw_min = nn.Parameter(torch.tensor(
            inverse_sigmoid_bounds(pw_min_init, 0.5, 8.0), device=device, dtype=torch.float32))
        self.raw_pw_0 = nn.Parameter(torch.tensor(
            inverse_sigmoid_bounds(pw_0_init, 0.0, 5.0), device=device, dtype=torch.float32))
        
        # Mechanical parameters — WIDER phi bounds for steeper slopes
        phi_max = min(site_constants.theta_deg + 25, 50.0)
        phi_min = max(site_constants.theta_deg - 5, 10.0)
        phi_init = (phi_min + phi_max) / 2
        if random_init:
            phi_init += np.random.uniform(-3, 3)
        phi_init = np.clip(phi_init, phi_min + 0.1, phi_max - 0.1)
        
        mu_init = 1e-3
        alpha_init = 3.0
        pw_baseline_init = 16.0
        
        if random_init:
            mu_init *= np.exp(np.random.uniform(-1, 1))
            alpha_init += np.random.uniform(-1, 1)
            pw_baseline_init += np.random.uniform(-3, 3)
        
        self.phi_min = phi_min
        self.phi_max = phi_max
        
        self.raw_phi = nn.Parameter(torch.tensor(
            inverse_sigmoid_bounds(phi_init, phi_min, phi_max), device=device, dtype=torch.float32))
        self.raw_mu = nn.Parameter(torch.tensor(
            inverse_sigmoid_bounds(np.clip(mu_init, 2e-5, 4.9e-3), 1e-5, 5e-3), device=device, dtype=torch.float32))
        self.raw_alpha = nn.Parameter(torch.tensor(
            inverse_sigmoid_bounds(np.clip(alpha_init, 0.6, 9.9), 0.5, 10.0), device=device, dtype=torch.float32))
        self.raw_pw_baseline = nn.Parameter(torch.tensor(
            inverse_sigmoid_bounds(np.clip(pw_baseline_init, 10.1, 24.9), 10.0, 25.0), device=device, dtype=torch.float32))
        
        self.blend_sharpness = 10.0
    
    def get_params(self):
        return {
            'tau_rise': sigmoid_bounds(self.raw_tau_rise, 5.0, 100.0),
            'tau_fall': sigmoid_bounds(self.raw_tau_fall, 20.0, 200.0),
            'eta': sigmoid_bounds(self.raw_eta, 50.0, 400.0),
            'pw_min': sigmoid_bounds(self.raw_pw_min, 0.5, 8.0),
            'pw_0': sigmoid_bounds(self.raw_pw_0, 0.0, 5.0),
            'phi': sigmoid_bounds(self.raw_phi, self.phi_min, self.phi_max),
            'mu': sigmoid_bounds(self.raw_mu, 1e-5, 5e-3),
            'alpha': sigmoid_bounds(self.raw_alpha, 0.5, 10.0),
            'pw_baseline': sigmoid_bounds(self.raw_pw_baseline, 10.0, 25.0),
        }
    
    def get_params_numpy(self):
        return {k: v.detach().cpu().item() for k, v in self.get_params().items()}
    
    def forward(self, precip, t_days):
        params = self.get_params()
        
        # Layer 1: Hydrology
        tau_rise = params['tau_rise']
        tau_fall = params['tau_fall']
        eta = params['eta']
        pw_min = params['pw_min']
        pw_0 = params['pw_0']
        
        n = len(t_days)
        pw_list = []
        pw = pw_0
        
        for i in range(n):
            dt = torch.clamp(t_days[0], min=1.0) if i == 0 else t_days[i] - t_days[i-1]
            pw_target = eta * precip[i]
            blend = torch.sigmoid(self.blend_sharpness * (pw_target - pw))
            tau = blend * tau_rise + (1.0 - blend) * tau_fall
            decay = torch.exp(-dt / tau)
            pw = pw * decay + pw_target * (1.0 - decay)
            pw_list.append(pw)
        
        delta_pw = torch.stack(pw_list) + pw_min
        
        # Layer 2: Viscoplastic yield (site-specific stress)
        phi_rad = params['phi'] * (torch.pi / 180.0)
        mu = params['mu']
        alpha = params['alpha']
        pw_baseline = params['pw_baseline']
        
        sigma_total = torch.tensor(self.site.sigma_total, device=device, dtype=torch.float32)
        tau_stress = torch.tensor(self.site.tau, device=device, dtype=torch.float32)
        
        total_pw = delta_pw + pw_baseline
        sigma_eff = sigma_total - total_pw
        f = tau_stress - sigma_eff * torch.tan(phi_rad)
        gamma_dot = (mu / alpha) * torch.nn.functional.softplus(alpha * f)
        
        # Layer 3: Time integration
        du_dt = gamma_dot * self.site.H_shear
        dt_vec = t_days[1:] - t_days[:-1]
        avg_rate = 0.5 * (du_dt[1:] + du_dt[:-1])
        increments = avg_rate * dt_vec
        u = torch.cat([torch.zeros(1, device=device), torch.cumsum(increments, dim=0)])
        
        return delta_pw, u, gamma_dot, f

def train_site(data, site_constants, epochs=15000, lr=5e-3, seed=42):
    """Displacement-only calibration (no pw observations for these InSAR sites)."""
    set_seed(seed)
    
    model = SiteAdaptiveSimulator(site_constants, random_init=False).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=3000)
    
    train_indices = data['train_disp_indices']
    train_vals = data['train_u_obs']
    
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        
        delta_pw, u_pred, gamma_dot, f = model(data['precip'], data['t_days'])
        
        # Only displacement loss (no pore pressure data for InSAR sites)
        u_at_train = u_pred[train_indices]
        loss_u = torch.mean((u_at_train - train_vals) ** 2)
        
        # Yield regularization
        f_penalty = torch.nn.functional.relu(-f)
        loss_yield = 0.01 * torch.mean(f_penalty ** 2)
        
        loss = loss_u + loss_yield
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
    
    # Evaluate
    with torch.no_grad():
        delta_pw, u_pred, gamma_dot, f = model(data['precip'], data['t_days'])
    
    u_np = u_pred.cpu().numpy()
    pw_np = delta_pw.cpu().numpy()
    params = model.get_params_numpy()
    
    # Test RMSE
    u_at_test = u_np[data['test_disp_indices'].cpu().numpy()]
    test_rmse = np.sqrt(np.mean((u_at_test - data['test_u_obs'].cpu().numpy())**2))
    
    # Train RMSE
    u_at_train = u_np[data['train_disp_indices'].cpu().numpy()]
    train_rmse = np.sqrt(np.mean((u_at_train - data['train_u_obs'].cpu().numpy())**2))
    
    return {
        'params': params,
        'u_pred': u_np,
        'pw_pred': pw_np,
        'test_rmse': test_rmse,
        'train_rmse': train_rmse,
    }

def run_multi_site():
    print("=" * 70)
    print("MULTI-SITE VALIDATION")
    print("=" * 70)
    
    excel_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data_2_other_landslides.xlsx')
    
    # Load data
    print("\nLoading data...")
    bc_data = load_site_data('Sheet1', BOULDER_CREEK, excel_path, train_fraction=0.6)
    mc_data = load_site_data('mud creek', MUD_CREEK, excel_path, train_fraction=0.6)
    
    # Train Boulder Creek
    print(f"\nTraining Boulder Creek (θ={BOULDER_CREEK.theta_deg}°, H={BOULDER_CREEK.H}m)...")
    t0 = time.time()
    bc_result = train_site(bc_data, BOULDER_CREEK, epochs=15000)
    bc_time = time.time() - t0
    p = bc_result['params']
    print(f"  Done in {bc_time:.0f}s | Test RMSE: {bc_result['test_rmse']*1000:.1f} mm")
    print(f"  φ={p['phi']:.2f}° | μ={p['mu']:.2e} | α={p['alpha']:.2f}")
    
    # Train Mud Creek
    print(f"\nTraining Mud Creek (θ={MUD_CREEK.theta_deg}°, H={MUD_CREEK.H}m)...")
    t0 = time.time()
    mc_result = train_site(mc_data, MUD_CREEK, epochs=15000)
    mc_time = time.time() - t0
    p = mc_result['params']
    print(f"  Done in {mc_time:.0f}s | Test RMSE: {mc_result['test_rmse']*1000:.1f} mm")
    print(f"  φ={p['phi']:.2f}° | μ={p['mu']:.2e} | α={p['alpha']:.2f}")
    
    # ---- Li et al. (2023) Table 2 reference values ----
    li_params = {
        'Minor Creek': {'phi': 18.9, 'mu': 2.1e-8, 'alpha': 8.0},
        'Boulder Creek': {'phi': 26.1, 'mu': 2.1e-8, 'alpha': 0.15},
        'Mud Creek': {'phi': 48.5, 'mu': 2.1e-8, 'alpha': 0.70},
    }
    
    # ---- Summary table ----
    print(f"\n{'=' * 70}")
    print("PARAMETER COMPARISON: Ours vs Li et al. (2023)")
    print(f"{'=' * 70}")
    print(f"{'Site':20s} | {'φ (ours)':>10} | {'φ (Li)':>10} | {'α (ours)':>10} | {'α (Li)':>10}")
    print(f"{'-' * 70}")
    print(f"{'Boulder Creek':20s} | {bc_result['params']['phi']:>10.2f} | {li_params['Boulder Creek']['phi']:>10.1f} | "
          f"{bc_result['params']['alpha']:>10.2f} | {li_params['Boulder Creek']['alpha']:>10.2f}")
    print(f"{'Mud Creek':20s} | {mc_result['params']['phi']:>10.2f} | {li_params['Mud Creek']['phi']:>10.1f} | "
          f"{mc_result['params']['alpha']:>10.2f} | {li_params['Mud Creek']['alpha']:>10.2f}")
    
    # ---- Create figure ----
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # (a) Boulder Creek displacement fit
    ax = axes[0, 0]
    ax.plot(bc_data['t_days_np'], bc_result['u_pred'], '-', color='#2C3E50', lw=2,
            label=f"Simulator (RMSE={bc_result['test_rmse']*1000:.0f}mm)")
    ax.scatter(bc_data['t_disp_np'], bc_data['u_obs_np'], c='red', s=40, zorder=5,
              label='InSAR observations', edgecolors='black', linewidths=0.5)
    ax.axvline(bc_data['train_end_time'], color='gray', ls='--', lw=1.5)
    ax.set_ylabel('Displacement (m)')
    ax.set_title(f'(a) Boulder Creek (θ={BOULDER_CREEK.theta_deg}°, H={BOULDER_CREEK.H}m)',
                fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.text(bc_data['train_end_time']-30, ax.get_ylim()[1]*0.05, 'Train', 
            ha='right', fontsize=9, color='gray')
    ax.text(bc_data['train_end_time']+30, ax.get_ylim()[1]*0.05, 'Test', 
            ha='left', fontsize=9, color='gray')
    
    # (b) Mud Creek displacement fit
    ax = axes[0, 1]
    ax.plot(mc_data['t_days_np'], mc_result['u_pred'], '-', color='#2C3E50', lw=2,
            label=f"Simulator (RMSE={mc_result['test_rmse']*1000:.0f}mm)")
    ax.scatter(mc_data['t_disp_np'], mc_data['u_obs_np'], c='orange', s=40, zorder=5,
              label='InSAR observations', edgecolors='black', linewidths=0.5)
    ax.axvline(mc_data['train_end_time'], color='gray', ls='--', lw=1.5)
    ax.set_ylabel('Displacement (m)')
    ax.set_title(f'(b) Mud Creek (θ={MUD_CREEK.theta_deg}°, H={MUD_CREEK.H}m)',
                fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # (c) Parameter comparison across 3 sites
    ax = axes[1, 0]
    sites = ['Minor Creek', 'Boulder Creek', 'Mud Creek']
    our_phi = [17.2, bc_result['params']['phi'], mc_result['params']['phi']]
    li_phi = [18.9, 26.1, 48.5]
    
    x = np.arange(len(sites))
    width = 0.35
    bars1 = ax.bar(x - width/2, our_phi, width, label='Ours (auto-diff)', 
                   color='#2C3E50', edgecolor='black')
    bars2 = ax.bar(x + width/2, li_phi, width, label='Li et al. (trial-and-error)',
                   color='#E74C3C', edgecolor='black', alpha=0.7)
    ax.set_ylabel('Friction Angle φ (°)')
    ax.set_xticks(x)
    ax.set_xticklabels(sites, fontsize=9)
    ax.set_title('(c) Recovered Friction Angle Comparison', fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    
    # (d) Virtual piezometry: predicted pore pressures at uninstrumented sites
    ax = axes[1, 1]
    ax.plot(bc_data['t_days_np'], bc_result['pw_pred'], '-', color='#3498DB', lw=2,
            label='Boulder Creek (predicted)')
    ax.plot(mc_data['t_days_np'], mc_result['pw_pred'], '-', color='#E67E22', lw=2,
            label='Mud Creek (predicted)')
    ax.set_xlabel('Days')
    ax.set_ylabel('Pore Pressure Change (kPa)')
    ax.set_title('(d) Virtual Piezometry (no ground truth)', fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.text(0.5, 0.95, 'Pore pressures inferred from\ndisplacement data alone',
            transform=ax.transAxes, ha='center', va='top', fontsize=9,
            style='italic', color='gray')
    
    plt.tight_layout()
    plt.savefig('multi_site_results.png', dpi=300, bbox_inches='tight')
    print(f"\nFigure saved: multi_site_results.png")
    plt.close()

    # ---- Save structured data for hero plotting script ----
    DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '02_data')

    def _velocity(u, t):
        """Central-difference velocity (mm/day)."""
        v = np.zeros_like(u)
        dt = np.diff(t)
        v[1:-1] = (u[2:] - u[:-2]) / (t[2:] - t[:-2])
        v[0] = (u[1] - u[0]) / dt[0] if dt[0] > 0 else 0
        v[-1] = (u[-1] - u[-2]) / dt[-1] if dt[-1] > 0 else 0
        return v

    def _f_val(pw, params, site):
        """Yield function f = tau - sigma_n * tan(phi)."""
        sigma_n = site.gamma_sat * site.H * np.cos(np.radians(site.theta_deg))**2
        tau = sigma_n * np.tan(np.radians(site.theta_deg))
        phi_rad = np.radians(params['phi'])
        return tau - (sigma_n - pw) * np.tan(phi_rad)

    bc_p, mc_p = bc_result['params'], mc_result['params']
    bc_vel = _velocity(bc_result['u_pred'], bc_data['t_days_np'])
    mc_vel = _velocity(mc_result['u_pred'], mc_data['t_days_np'])
    bc_fval = _f_val(bc_result['pw_pred'], bc_p, BOULDER_CREEK)
    mc_fval = _f_val(mc_result['pw_pred'], mc_p, MUD_CREEK)

    npz_path = os.path.join(DATA_DIR, 'multisite.npz')
    np.savez(npz_path,
        # Boulder Creek
        bc_t=bc_data['t_days_np'].astype(np.float32),
        bc_precip=bc_data['precip_np'].astype(np.float32),
        bc_u_pred=bc_result['u_pred'].astype(np.float32),
        bc_pw_pred=bc_result['pw_pred'].astype(np.float32),
        bc_velocity=bc_vel.astype(np.float32),
        bc_f_val=bc_fval.astype(np.float32),
        bc_train_idx=bc_data['train_disp_indices'].cpu().numpy(),
        bc_test_idx=bc_data['test_disp_indices'].cpu().numpy(),
        bc_train_u=bc_data['train_u_obs'].cpu().numpy().astype(np.float32),
        bc_test_u=bc_data['test_u_obs'].cpu().numpy().astype(np.float32),
        bc_param_tau_rise=bc_p['tau_rise'], bc_param_tau_fall=bc_p['tau_fall'],
        bc_param_eta=bc_p['eta'], bc_param_pw_min=bc_p['pw_min'],
        bc_param_pw_0=bc_p['pw_0'], bc_param_phi=bc_p['phi'],
        bc_param_mu=bc_p['mu'], bc_param_alpha=bc_p['alpha'],
        bc_param_pw_baseline=bc_p['pw_baseline'],
        bc_train_rmse=bc_result['train_rmse'], bc_test_rmse=bc_result['test_rmse'],
        bc_sigma=BOULDER_CREEK.gamma_sat * BOULDER_CREEK.H * np.cos(np.radians(BOULDER_CREEK.theta_deg))**2,
        bc_tau=BOULDER_CREEK.gamma_sat * BOULDER_CREEK.H * np.sin(np.radians(BOULDER_CREEK.theta_deg)) * np.cos(np.radians(BOULDER_CREEK.theta_deg)),
        bc_theta=BOULDER_CREEK.theta_deg, bc_H=BOULDER_CREEK.H,
        # Mud Creek
        mc_t=mc_data['t_days_np'].astype(np.float32),
        mc_precip=mc_data['precip_np'].astype(np.float32),
        mc_u_pred=mc_result['u_pred'].astype(np.float32),
        mc_pw_pred=mc_result['pw_pred'].astype(np.float32),
        mc_velocity=mc_vel.astype(np.float32),
        mc_f_val=mc_fval.astype(np.float32),
        mc_train_idx=mc_data['train_disp_indices'].cpu().numpy(),
        mc_test_idx=mc_data['test_disp_indices'].cpu().numpy(),
        mc_train_u=mc_data['train_u_obs'].cpu().numpy().astype(np.float32),
        mc_test_u=mc_data['test_u_obs'].cpu().numpy().astype(np.float32),
        mc_param_tau_rise=mc_p['tau_rise'], mc_param_tau_fall=mc_p['tau_fall'],
        mc_param_eta=mc_p['eta'], mc_param_pw_min=mc_p['pw_min'],
        mc_param_pw_0=mc_p['pw_0'], mc_param_phi=mc_p['phi'],
        mc_param_mu=mc_p['mu'], mc_param_alpha=mc_p['alpha'],
        mc_param_pw_baseline=mc_p['pw_baseline'],
        mc_train_rmse=mc_result['train_rmse'], mc_test_rmse=mc_result['test_rmse'],
        mc_sigma=MUD_CREEK.gamma_sat * MUD_CREEK.H * np.cos(np.radians(MUD_CREEK.theta_deg))**2,
        mc_tau=MUD_CREEK.gamma_sat * MUD_CREEK.H * np.sin(np.radians(MUD_CREEK.theta_deg)) * np.cos(np.radians(MUD_CREEK.theta_deg)),
        mc_theta=MUD_CREEK.theta_deg, mc_H=MUD_CREEK.H,
        # Literature comparison
        li_phi_minor=li_params['Minor Creek']['phi'],
        li_phi_boulder=li_params['Boulder Creek']['phi'],
        li_phi_mud=li_params['Mud Creek']['phi'],
        our_phi_minor=17.2,
    )
    print(f"  Saved: {npz_path}")

    return bc_result, mc_result

if __name__ == '__main__':
    bc_result, mc_result = run_multi_site()
