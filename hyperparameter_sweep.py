"""HP sensitivity: sweep LR, T_0, pw_weight, and epoch count to check parameter stability."""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import json
import time
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
v5_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Version 5')
sys.path.insert(0, v5_dir)
os.chdir(v5_dir)

from final_correction_minor_creek import (
    DifferentiableGeomechanicsSimulator,
    load_minor_creek_data,
    set_seed,
    device
)

# --- SWEEP CONFIGURATIONS ---
CONFIGS = [
    # (name, lr, T_0, pw_weight, epochs)
    ("LR=1e-3",           1e-3, 2000, 1.0, 10000),
    ("LR=5e-3 (default)", 5e-3, 2000, 1.0, 10000),
    ("LR=1e-2",           1e-2, 2000, 1.0, 10000),
    ("T₀=1000",           5e-3, 1000, 1.0, 10000),
    ("T₀=4000",           5e-3, 4000, 1.0, 10000),
    ("No restart",        5e-3, None, 1.0, 10000),
    ("w_pw=0.5",          5e-3, 2000, 0.5, 10000),
    ("w_pw=2.0",          5e-3, 2000, 2.0, 10000),
    ("5k epochs",         5e-3, 2000, 1.0, 5000),
    ("20k epochs",        5e-3, 2000, 1.0, 20000),
]

# --- TRAIN SINGLE CONFIGURATION ---
def train_config(name, lr, T_0, pw_weight, epochs, data, seed=42):
    set_seed(seed)
    
    model = DifferentiableGeomechanicsSimulator(random_init=False).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    if T_0 is not None:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=T_0)
    else:
        scheduler = None
    
    train_disp_indices = data['train_disp_indices']
    train_disp_vals = data['train_u_obs']
    
    loss_history = []
    
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        
        delta_pw, u_pred, gamma_dot, f, sigma_eff = model(data['precip'], data['t_days'])
        
        # Displacement loss
        u_at_train = u_pred[train_disp_indices]
        loss_u = torch.mean((u_at_train - train_disp_vals) ** 2)
        
        # Pore pressure loss (weighted)
        pw_train = delta_pw[data['train_pw_indices']]
        pw_obs_train = data['delta_pw_obs'][data['train_pw_indices']]
        loss_pw = pw_weight * torch.mean(((pw_train - pw_obs_train) / 10.0) ** 2)
        
        # Yield regularization
        f_penalty = torch.nn.functional.relu(-f)
        loss_yield = 0.01 * torch.mean(f_penalty ** 2)
        
        loss = loss_pw + loss_u + loss_yield
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        
        if epoch % 500 == 0:
            loss_history.append((epoch, loss.item()))
    
    # Extract results
    with torch.no_grad():
        delta_pw, u_pred, gamma_dot, f, sigma_eff = model(data['precip'], data['t_days'])
    
    params = model.get_all_params_numpy()
    u_np = u_pred.cpu().numpy()
    
    # Test RMSE
    u_at_test = u_np[data['test_disp_indices'].cpu().numpy()]
    test_rmse = np.sqrt(np.mean((u_at_test - data['test_u_obs'].cpu().numpy())**2))
    
    # Train RMSE
    u_at_train_np = u_np[train_disp_indices.cpu().numpy()]
    train_rmse = np.sqrt(np.mean((u_at_train_np - train_disp_vals.cpu().numpy())**2))
    
    return {
        'name': name,
        'params': params,
        'test_rmse': test_rmse,
        'train_rmse': train_rmse,
        'loss_history': loss_history,
        'u_pred': u_np,
    }

# --- RUN FULL SWEEP ---
def run_sweep():
    print("=" * 80)
    print("HYPERPARAMETER SENSITIVITY ANALYSIS")
    print("=" * 80)
    
    # Load data once
    set_seed(42)
    data = load_minor_creek_data(train_fraction=0.33, verbose=True)
    
    results = []
    for i, (name, lr, T_0, pw_weight, epochs) in enumerate(CONFIGS):
        t0 = time.time()
        result = train_config(name, lr, T_0, pw_weight, epochs, data)
        dt = time.time() - t0
        
        p = result['params']
        print(f"  [{i+1:2d}/{len(CONFIGS)}] {name:20s} | "
              f"RMSE={result['test_rmse']*1000:6.1f}mm | "
              f"φ={p['phi']:5.2f}° | μ={p['mu']:.2e} | α={p['alpha']:.2f} | "
              f"{dt:.0f}s")
        results.append(result)
    
    # ---- Print summary table ----
    print(f"\n{'=' * 80}")
    print(f"{'Configuration':20s} | {'RMSE(mm)':>8} | {'φ(°)':>6} | {'μ':>10} | {'α':>5} | {'τ_w(d)':>7} | {'τ_d(d)':>7}")
    print(f"{'-'*80}")
    for r in results:
        p = r['params']
        print(f"{r['name']:20s} | {r['test_rmse']*1000:8.1f} | {p['phi']:6.2f} | "
              f"{p['mu']:.2e} | {p['alpha']:5.2f} | {p['tau_rise']:7.1f} | {p['tau_fall']:7.1f}")
    
    # ---- Compute summary statistics ----
    rmses = [r['test_rmse']*1000 for r in results]
    phis = [r['params']['phi'] for r in results]
    print(f"\nRMSE range: {min(rmses):.1f} – {max(rmses):.1f} mm  (spread: {max(rmses)-min(rmses):.1f} mm)")
    print(f"φ range:    {min(phis):.2f}° – {max(phis):.2f}°  (spread: {max(phis)-min(phis):.2f}°)")
    
    # ---- Create figure ----
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    # (a) Test RMSE by configuration
    ax = axes[0]
    names = [r['name'] for r in results]
    rmse_vals = [r['test_rmse']*1000 for r in results]
    colors = ['#2C3E50' if 'default' in n else '#3498DB' for n in names]
    bars = ax.barh(range(len(names)), rmse_vals, color=colors, edgecolor='black', alpha=0.8)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel('Test RMSE (mm)')
    ax.set_title('(a) Sensitivity of Test RMSE', fontweight='bold')
    ax.axvline(rmse_vals[1], color='red', ls='--', lw=1, alpha=0.5, label='Default')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='x')
    ax.invert_yaxis()
    
    # (b) Recovered φ by configuration
    ax = axes[1]
    phi_vals = [r['params']['phi'] for r in results]
    ax.barh(range(len(names)), phi_vals, color=colors, edgecolor='black', alpha=0.8)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel('Recovered φ (°)')
    ax.set_title('(b) Sensitivity of Friction Angle', fontweight='bold')
    ax.axvline(phi_vals[1], color='red', ls='--', lw=1, alpha=0.5, label='Default')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='x')
    ax.invert_yaxis()
    
    # (c) Convergence curves
    ax = axes[2]
    cmap = plt.cm.tab10
    for i, r in enumerate(results):
        epochs_arr = [h[0] for h in r['loss_history']]
        loss_arr = [h[1] for h in r['loss_history']]
        ax.semilogy(epochs_arr, loss_arr, '-', color=cmap(i % 10), lw=1.5,
                   alpha=0.7, label=r['name'])
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss (log scale)')
    ax.set_title('(c) Convergence Curves', fontweight='bold')
    ax.legend(fontsize=6, ncol=2, loc='upper right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('hyperparameter_sensitivity.png', dpi=300, bbox_inches='tight')
    print(f"\nFigure saved: hyperparameter_sensitivity.png")
    plt.close()

    # ---- Save JSON for Table 5 ----
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
    os.makedirs(data_dir, exist_ok=True)
    table5 = []
    for r in results:
        p = r['params']
        table5.append({
            'config': r['name'],
            'test_rmse_mm': round(r['test_rmse'] * 1000, 1),
            'train_rmse_mm': round(r['train_rmse'] * 1000, 1),
            'phi_deg': round(p['phi'], 2),
            'mu': float(f"{p['mu']:.2e}"),
            'alpha': round(p['alpha'], 2),
            'tau_rise_d': round(p['tau_rise'], 1),
            'tau_fall_d': round(p['tau_fall'], 1),
        })
    summary = {
        'table5_rows': table5,
        'rmse_range_mm': [round(min(rmses), 1), round(max(rmses), 1)],
        'rmse_spread_mm': round(max(rmses) - min(rmses), 1),
        'phi_range_deg': [round(min(phis), 2), round(max(phis), 2)],
        'phi_spread_deg': round(max(phis) - min(phis), 2),
    }
    json_path = os.path.join(data_dir, 'hp_sweep.json')
    with open(json_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Data saved: {json_path}")

    return results

if __name__ == '__main__':
    results = run_sweep()
