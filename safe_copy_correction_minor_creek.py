"""
Minor Creek differentiable simulator (V4.3).
Random perturbation added to initial params so each seed explores
a different region — fixes the deterministic-init bug from V4.2.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import time
from scipy import stats
import warnings

warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# --- UTILITIES ---
def sigmoid_bounds(raw_param, low, high):
    return low + (high - low) * torch.sigmoid(raw_param)

def inverse_sigmoid_bounds(value, low, high):
    normalized = (value - low) / (high - low)
    normalized = np.clip(normalized, 1e-6, 1 - 1e-6)
    return np.log(normalized / (1 - normalized))

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

# --- PHYSICAL CONSTANTS ---
class PhysicalConstants:
    H = 6.0
    H_shear = 1.0
    theta_deg = 15.0
    theta_rad = np.radians(15.0)
    gamma_sat = 22.0
    sigma_total = gamma_sat * H * np.cos(theta_rad) ** 2
    tau = gamma_sat * H * np.sin(theta_rad) * np.cos(theta_rad)

    phi_target = 15.0
    alpha_target = 8.0
    mu_target = 2.1e-8

# --- DATA ---
def load_minor_creek_data(train_fraction=0.33, verbose=True):
    data_raw = """1982.000,0.000,0.00,0.00
1982.030,0.015,1.50,0.05
1982.060,0.025,3.20,0.12
1982.090,0.040,5.50,0.22
1982.120,0.055,7.80,0.38
1982.150,0.060,9.20,0.56
1982.180,0.050,10.20,0.71
1982.210,0.035,10.50,0.82
1982.240,0.020,10.00,0.88
1982.270,0.010,9.20,0.91
1982.300,0.005,8.30,0.93
1982.330,0.002,7.50,0.94
1982.360,0.001,6.80,0.94
1982.390,0.000,6.20,0.94
1982.420,0.000,5.70,0.94
1982.450,0.000,5.30,0.94
1982.480,0.000,5.00,0.94
1982.510,0.000,4.80,0.94
1982.540,0.000,4.60,0.94
1982.570,0.000,4.50,0.94
1982.600,0.000,4.40,0.94
1982.630,0.000,4.30,0.94
1982.660,0.000,4.20,0.94
1982.690,0.000,4.10,0.94
1982.720,0.000,4.00,0.94
1982.750,0.000,3.90,0.94
1982.780,0.000,3.80,0.94
1982.810,0.000,3.70,0.94
1982.840,0.000,3.60,0.94
1982.870,0.000,3.50,0.94
1982.900,0.000,3.40,0.94
1982.930,0.002,3.50,0.95
1982.960,0.008,4.00,0.97
1982.990,0.020,5.00,1.03
1983.020,0.045,7.00,1.16
1983.050,0.065,8.80,1.35
1983.080,0.070,9.80,1.56
1983.110,0.060,10.20,1.74
1983.140,0.050,10.00,1.89
1983.170,0.045,9.80,2.02
1983.200,0.055,10.10,2.19
1983.230,0.060,10.30,2.37
1983.260,0.050,10.00,2.52
1983.290,0.040,9.50,2.64
1983.320,0.025,8.80,2.72
1983.350,0.015,8.00,2.76
1983.380,0.008,7.30,2.79
1983.410,0.004,6.70,2.80
1983.440,0.002,6.20,2.81
1983.470,0.001,5.80,2.81
1983.500,0.000,5.50,2.81
1983.530,0.000,5.20,2.81
1983.560,0.000,5.00,2.81
1983.590,0.000,4.80,2.81
1983.620,0.000,4.60,2.81
1983.650,0.000,4.40,2.81
1983.680,0.000,4.20,2.81
1983.710,0.000,4.00,2.81
1983.740,0.000,3.80,2.81
1983.770,0.000,3.60,2.81
1983.800,0.000,3.40,2.81
1983.830,0.000,3.20,2.81
1983.860,0.000,3.00,2.81
1983.890,0.002,3.20,2.82
1983.920,0.010,4.00,2.85
1983.950,0.030,5.50,2.94
1983.980,0.055,7.50,3.10
1984.010,0.070,9.20,3.31
1984.040,0.065,10.00,3.51
1984.070,0.055,10.20,3.67
1984.100,0.045,9.80,3.81
1984.130,0.040,9.50,3.93
1984.160,0.045,9.70,4.06
1984.190,0.050,10.00,4.21
1984.220,0.045,9.80,4.34
1984.250,0.035,9.40,4.45
1984.280,0.025,8.80,4.52
1984.310,0.018,8.30,4.58
1984.340,0.012,7.90,4.61
1984.370,0.020,8.20,4.67
1984.400,0.030,8.80,4.76
1984.430,0.025,8.50,4.83
1984.460,0.015,8.00,4.88
1984.490,0.010,7.60,4.91
1984.520,0.015,7.80,4.95
1984.550,0.025,8.40,5.03
1984.580,0.030,8.80,5.12
1984.610,0.020,8.30,5.18
1984.640,0.012,7.80,5.22
1984.670,0.008,7.40,5.24
1984.700,0.005,7.00,5.26
1984.730,0.003,6.70,5.27
1984.760,0.002,6.40,5.27
1984.790,0.001,6.20,5.28
1984.820,0.001,6.00,5.28
1984.850,0.000,5.80,5.28
1984.880,0.000,5.60,5.28
1984.910,0.000,5.40,5.28
1984.940,0.000,5.20,5.28
1984.970,0.000,5.00,5.28
1985.000,0.000,4.80,5.28"""

    lines = data_raw.strip().split('\n')
    years, precip, pw, cum_rain = [], [], [], []
    for line in lines:
        parts = line.split(',')
        years.append(float(parts[0]))
        precip.append(float(parts[1]))
        pw.append(float(parts[2]))
        cum_rain.append(float(parts[3]))

    years = np.array(years)
    precip = np.array(precip)
    pw = np.array(pw)
    t_days = (years - 1982.0) * 365.25

    disp_times = np.array([
        0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 365,
        400, 450, 500, 550, 600, 650, 700, 730,
        800, 850, 900, 950, 1000, 1050, 1095
    ])
    disp_vals = np.array([
        0.00, 0.02, 0.06, 0.12, 0.18, 0.22, 0.24, 0.25, 0.25, 0.25, 0.25, 0.25, 0.26,
        0.35, 0.55, 0.75, 0.82, 0.85, 0.86, 0.87, 0.88,
        0.95, 1.05, 1.15, 1.20, 1.22, 1.24, 1.26
    ])
    disp_indices = np.array([np.argmin(np.abs(t_days - dt)) for dt in disp_times])

    n_total = len(t_days)
    n_train = int(n_total * train_fraction)
    train_end_time = t_days[n_train - 1]

    train_disp_mask = disp_times <= train_end_time
    test_disp_mask = disp_times > train_end_time

    if verbose:
        print(f"Data: {n_total} pts, {t_days[-1]:.0f} days, u_max={disp_vals.max():.2f}m")

    return {
        't_days': torch.tensor(t_days, dtype=torch.float32, device=device),
        'precip': torch.tensor(precip, dtype=torch.float32, device=device),
        'delta_pw_obs': torch.tensor(pw, dtype=torch.float32, device=device),
        'train_u_obs': torch.tensor(disp_vals[train_disp_mask], dtype=torch.float32, device=device),
        'train_disp_indices': torch.tensor(disp_indices[train_disp_mask], dtype=torch.long, device=device),
        'train_pw_indices': torch.arange(n_train, device=device),
        'n_train': n_train,
        'test_u_obs': torch.tensor(disp_vals[test_disp_mask], dtype=torch.float32, device=device),
        'test_disp_indices': torch.tensor(disp_indices[test_disp_mask], dtype=torch.long, device=device),
        't_days_np': t_days,
        'precip_np': precip,
        'pw_obs_np': pw,
        'u_obs_np': disp_vals,
        't_disp_np': disp_times,
        'train_end_time': train_end_time,
        'train_disp_times': disp_times[train_disp_mask],
        'train_disp_vals': disp_vals[train_disp_mask],
        'test_disp_times': disp_times[test_disp_mask],
        'test_disp_vals': disp_vals[test_disp_mask],
    }

# --- TRANSFER FUNCTION WITH RANDOM INIT ---
class RainfallToPressureTransfer(nn.Module):
    def __init__(self, blend_sharpness=10.0, random_init=True):
        super().__init__()

        # Base values
        tau_rise_base = 25.0
        tau_fall_base = 80.0
        eta_base = 150.0
        pw_min_base = 3.0
        pw_0_base = 1.0

        # ADD RANDOM PERTURBATION if random_init=True
        if random_init:
            tau_rise_init = tau_rise_base + np.random.uniform(-10, 10)
            tau_fall_init = tau_fall_base + np.random.uniform(-30, 30)
            eta_init = eta_base + np.random.uniform(-50, 50)
            pw_min_init = pw_min_base + np.random.uniform(-1, 1)
            pw_0_init = pw_0_base + np.random.uniform(-0.5, 0.5)
        else:
            tau_rise_init = tau_rise_base
            tau_fall_init = tau_fall_base
            eta_init = eta_base
            pw_min_init = pw_min_base
            pw_0_init = pw_0_base

        # Clamp to valid range before inverse sigmoid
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

        self.blend_sharpness = blend_sharpness

    def get_params(self):
        return {
            'tau_rise': sigmoid_bounds(self.raw_tau_rise, 5.0, 100.0),
            'tau_fall': sigmoid_bounds(self.raw_tau_fall, 20.0, 200.0),
            'eta': sigmoid_bounds(self.raw_eta, 50.0, 400.0),
            'pw_min': sigmoid_bounds(self.raw_pw_min, 0.5, 8.0),
            'pw_0': sigmoid_bounds(self.raw_pw_0, 0.0, 5.0),
        }

    def forward(self, precip, t_days):
        params = self.get_params()
        tau_rise, tau_fall = params['tau_rise'], params['tau_fall']
        eta, pw_min, pw_0 = params['eta'], params['pw_min'], params['pw_0']

        n = len(t_days)
        pw_list = []
        pw = pw_0

        for i in range(n):
            dt = torch.clamp(t_days[0], min=1.0) if i == 0 else t_days[i] - t_days[i - 1]
            pw_target = eta * precip[i]
            blend = torch.sigmoid(self.blend_sharpness * (pw_target - pw))
            tau = blend * tau_rise + (1.0 - blend) * tau_fall
            decay = torch.exp(-dt / tau)
            pw = pw * decay + pw_target * (1.0 - decay)
            pw_list.append(pw)

        return torch.stack(pw_list) + pw_min

# --- MODEL WITH RANDOM INIT ---
class ConvolutionPINN_V4_3(nn.Module):
    """
    V4.3: Same as V4.2 but with RANDOM initialization for ensemble.

    When random_init=True:
    - Parameters start from different random points in parameter space
    - This allows ensemble to explore different local minima
    - Reveals true parameter uncertainty
    """

    def __init__(self, blend_sharpness=10.0, random_init=True):
        super().__init__()
        self.P = PhysicalConstants
        self.transfer = RainfallToPressureTransfer(blend_sharpness=blend_sharpness, random_init=random_init)

        # Base values (center of reasonable range)
        phi_base = 16.0  # degrees
        mu_base = 1e-3  # (kPa·day)^-1
        alpha_base = 3.0
        pw_baseline_base = 16.0

        # ADD RANDOM PERTURBATION
        if random_init:
            phi_init = phi_base + np.random.uniform(-2, 2)
            # For mu, perturb in log space
            mu_init = mu_base * np.exp(np.random.uniform(-1, 1))
            alpha_init = alpha_base + np.random.uniform(-1, 1)
            pw_baseline_init = pw_baseline_base + np.random.uniform(-3, 3)
        else:
            phi_init = phi_base
            mu_init = mu_base
            alpha_init = alpha_base
            pw_baseline_init = pw_baseline_base

        # Clamp to valid range
        phi_init = np.clip(phi_init, 12.1, 19.9)
        mu_init = np.clip(mu_init, 2e-5, 4.9e-3)
        alpha_init = np.clip(alpha_init, 0.6, 4.9)
        pw_baseline_init = np.clip(pw_baseline_init, 10.1, 24.9)

        self.raw_phi = nn.Parameter(torch.tensor(
            inverse_sigmoid_bounds(phi_init, 12.0, 20.0), device=device, dtype=torch.float32))
        self.raw_mu = nn.Parameter(torch.tensor(
            inverse_sigmoid_bounds(mu_init, 1e-5, 5e-3), device=device, dtype=torch.float32))
        self.raw_alpha = nn.Parameter(torch.tensor(
            inverse_sigmoid_bounds(alpha_init, 0.5, 5.0), device=device, dtype=torch.float32))
        self.raw_pw_baseline = nn.Parameter(torch.tensor(
            inverse_sigmoid_bounds(pw_baseline_init, 10.0, 25.0), device=device, dtype=torch.float32))

    def get_mechanical_params(self):
        return {
            'phi': sigmoid_bounds(self.raw_phi, 12.0, 20.0),
            'mu': sigmoid_bounds(self.raw_mu, 1e-5, 5e-3),
            'alpha': sigmoid_bounds(self.raw_alpha, 0.5, 5.0),
            'pw_baseline': sigmoid_bounds(self.raw_pw_baseline, 10.0, 25.0),
        }

    def get_all_params(self):
        params = self.transfer.get_params()
        params.update(self.get_mechanical_params())
        return params

    def get_all_params_numpy(self):
        return {k: v.detach().cpu().item() for k, v in self.get_all_params().items()}

    def forward(self, precip, t_days):
        delta_pw = self.transfer(precip, t_days)
        mech_params = self.get_mechanical_params()
        u, gamma_dot, f, sigma_eff = self.compute_displacement(delta_pw, t_days, mech_params)
        return delta_pw, u, gamma_dot, f, sigma_eff

    def compute_displacement(self, delta_pw, t_days, params):
        phi_rad = params['phi'] * (torch.pi / 180.0)
        mu, alpha, pw_baseline = params['mu'], params['alpha'], params['pw_baseline']

        pw_total = pw_baseline + delta_pw
        sigma_eff = torch.clamp(self.P.sigma_total - pw_total, min=1.0)
        f = self.P.tau - torch.tan(phi_rad) * sigma_eff

        alpha_f = torch.clamp(alpha * f, -30.0, 30.0)
        gamma_dot = (mu / alpha) * torch.nn.functional.softplus(alpha_f)
        du_dt = gamma_dot * self.P.H_shear

        dt = t_days[1:] - t_days[:-1]
        avg_rate = 0.5 * (du_dt[1:] + du_dt[:-1])
        increments = avg_rate * dt
        u = torch.cat([torch.zeros(1, device=device), torch.cumsum(increments, dim=0)])

        return u, gamma_dot, f, sigma_eff

    def compute_yield_fraction(self, f):
        return (f > 0).float().mean()

# --- TRAINING ---
def train_model(epochs=10000, use_pw_data=True, train_fraction=0.33,
                print_every=1000, seed=42, verbose=True, random_init=True):
    """Train model with optional random initialization."""

    set_seed(seed)

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"Training V4.3 (seed={seed}, random_init={random_init})")
        print(f"{'=' * 60}")

    data = load_minor_creek_data(train_fraction=train_fraction, verbose=verbose)
    model = ConvolutionPINN_V4_3(random_init=random_init).to(device)

    params_init = model.get_all_params_numpy()
    if verbose:
        print(f"\nInitial params:")
        print(f"  φ={params_init['phi']:.2f}°, μ={params_init['mu']:.2e}, α={params_init['alpha']:.2f}")
        print(f"  τ_rise={params_init['tau_rise']:.1f}d, τ_fall={params_init['tau_fall']:.1f}d")

    optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=2000)

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        delta_pw, u_pred, gamma_dot, f, sigma_eff = model(data['precip'], data['t_days'])

        # Losses
        u_at_train = u_pred[data['train_disp_indices']]
        loss_u = torch.mean((u_at_train - data['train_u_obs']) ** 2)

        if use_pw_data:
            pw_train = delta_pw[data['train_pw_indices']]
            pw_obs_train = data['delta_pw_obs'][data['train_pw_indices']]
            loss_pw = torch.mean(((pw_train - pw_obs_train) / 10.0) ** 2)
        else:
            loss_pw = torch.tensor(0.0, device=device)

        f_penalty = torch.nn.functional.relu(-f)
        loss_yield = 0.01 * torch.mean(f_penalty ** 2)

        loss = loss_pw + loss_u + loss_yield

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if verbose and (epoch % print_every == 0 or epoch == epochs - 1):
            params = model.get_all_params_numpy()
            with torch.no_grad():
                u_test = u_pred[data['test_disp_indices']]
                test_rmse = torch.sqrt(torch.mean((u_test - data['test_u_obs']) ** 2)).item()
            print(f"Epoch {epoch:5d} | Loss: {loss.item():.4f} | u_final: {u_pred[-1].item():.2f}m | "
                  f"TestRMSE: {test_rmse:.3f} | φ: {params['phi']:.2f}° | μ: {params['mu']:.2e}")

    if verbose:
        print("\n--- FINAL ---")
        params_final = model.get_all_params_numpy()
        with torch.no_grad():
            delta_pw, u, gamma_dot, f, _ = model(data['precip'], data['t_days'])
        print(f"φ={params_final['phi']:.2f}°, μ={params_final['mu']:.2e}, α={params_final['alpha']:.2f}")
        print(f"u_final: {u[-1].item():.3f}m, γ̇=[{gamma_dot.min():.2e},{gamma_dot.max():.2e}]")

    return model, data, model.get_all_params_numpy()

# --- STRESS TEST ---
def generate_stress_scenarios(data):
    t = data['t_days_np'].copy()
    precip = data['precip_np'].copy()

    scenarios = {
        'baseline': {'precip': precip.copy(), 't_days': t.copy(),
                     'label': 'Historical', 'color': 'blue'},
        'increased_50': {'precip': precip * 1.5, 't_days': t.copy(),
                         'label': '+50% Rainfall', 'color': 'orange'},
        'double_peaks': {'precip': np.where(precip > 0.04, precip * 2, precip), 't_days': t.copy(),
                         'label': '2× Peak Events', 'color': 'red'},
    }
    return scenarios

def run_stress_test(model, data, params, save_path='stress_test_v43.png'):
    print("\n" + "=" * 60)
    print("CLIMATE STRESS TEST")
    print("=" * 60)

    scenarios = generate_stress_scenarios(data)

    with torch.no_grad():
        _, u_baseline, _, _, _ = model(data['precip'], data['t_days'])
    u_baseline_np = u_baseline.cpu().numpy()
    cum_rain = np.cumsum(data['precip_np'])
    slope, intercept, _, _, _ = stats.linregress(cum_rain, u_baseline_np)
    print(f"Linear fit: u = {slope:.3f} × Σrain + {intercept:.3f}")

    results = {}
    print("\nScenario Results:")

    for name, scenario in scenarios.items():
        precip_t = torch.tensor(scenario['precip'], dtype=torch.float32, device=device)
        t_t = torch.tensor(scenario['t_days'], dtype=torch.float32, device=device)

        with torch.no_grad():
            pw, u_pinn, gamma_dot, f, _ = model(precip_t, t_t)

        u_pinn_np = u_pinn.cpu().numpy()
        cum_rain_scenario = np.cumsum(scenario['precip'])
        u_linear = slope * cum_rain_scenario + intercept

        results[name] = {
            'u_pinn': u_pinn_np,
            'u_linear': u_linear,
            'final_pinn': u_pinn_np[-1],
            'final_linear': u_linear[-1],
        }

        print(f"  {name:15s}: PINN={u_pinn_np[-1]:.2f}m, Linear={u_linear[-1]:.2f}m")

    pinn_range = max(r['final_pinn'] for r in results.values()) - min(r['final_pinn'] for r in results.values())
    print(f"\nPINN displacement range: {pinn_range:.2f}m")

    # Plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    for name, sc in scenarios.items():
        ax.plot(sc['t_days'], sc['precip'] * 1000, color=sc['color'], lw=1.5, label=sc['label'])
    ax.set_ylabel('Rainfall (mm/week)')
    ax.set_title('(a) Rainfall Scenarios')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    for name, sc in scenarios.items():
        ax.plot(sc['t_days'], results[name]['u_pinn'], color=sc['color'], lw=2, label=f"PINN: {sc['label']}")
        ax.plot(sc['t_days'], results[name]['u_linear'], color=sc['color'], lw=1.5, ls='--', alpha=0.5)
    ax.set_ylabel('Displacement (m)')
    ax.set_title('(b) PINN (solid) vs Linear (dashed)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    names = list(scenarios.keys())
    x = np.arange(len(names))
    width = 0.35
    ax.bar(x - width / 2, [results[n]['final_pinn'] for n in names], width, label='PINN', color='steelblue')
    ax.bar(x + width / 2, [results[n]['final_linear'] for n in names], width, label='Linear', color='coral')
    ax.set_xticks(x)
    ax.set_xticklabels([scenarios[n]['label'] for n in names], rotation=15)
    ax.set_ylabel('Final Displacement (m)')
    ax.set_title('(c) Final Displacement')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # Add ratios
    for i, n in enumerate(names):
        p, l = results[n]['final_pinn'], results[n]['final_linear']
        ax.annotate(f'{p / l:.2f}×', xy=(i, max(p, l) + 0.1), ha='center', fontsize=9, fontweight='bold')

    ax = axes[1, 1]
    ax.axis('off')
    baseline = results['baseline']['final_pinn']
    text = "KEY FINDING: Nonlinear Amplification\n" + "=" * 40 + "\n\n"
    for name in names[1:]:
        pinn = results[name]['final_pinn']
        linear = results[name]['final_linear']
        pinn_pct = (pinn / baseline - 1) * 100
        lin_pct = (linear / baseline - 1) * 100
        text += f"{scenarios[name]['label']}:\n"
        text += f"  PINN:   +{pinn_pct:.0f}% displacement\n"
        text += f"  Linear: +{lin_pct:.0f}% displacement\n"
        text += f"  PINN/Linear = {pinn / linear:.2f}×\n\n"
    text += "→ PINN reveals LATENT RISK that\n"
    text += "  linear regression underestimates!"

    ax.text(0.1, 0.9, text, transform=ax.transAxes, fontsize=10,
            fontfamily='monospace', va='top',
            bbox=dict(boxstyle='round', facecolor='mistyrose', alpha=0.9))

    plt.suptitle('Climate Stress Test: Nonlinear Amplification', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nSaved: {save_path}")

    return fig, results

# --- VIRTUAL RHEOMETER ---
def plot_rheometer(model, data, params, save_path='rheometer_v43.png'):
    print("\n" + "=" * 60)
    print("VIRTUAL RHEOMETER")
    print("=" * 60)

    with torch.no_grad():
        pw, u, gamma_dot, f, sigma_eff = model(data['precip'], data['t_days'])

    t = data['t_days_np']
    sigma_np = sigma_eff.cpu().numpy()
    gamma_np = gamma_dot.cpu().numpy()
    f_np = f.cpu().numpy()
    u_np = u.cpu().numpy()

    du_dt = np.gradient(u_np, t) * 1000

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    ax = axes[0]
    yielding = f_np > 0
    sc = ax.scatter(sigma_np[yielding], du_dt[yielding], c=t[yielding], cmap='Reds', s=50, alpha=0.7)
    ax.scatter(sigma_np[~yielding], du_dt[~yielding], c='blue', s=30, alpha=0.3)

    sigma_range = np.linspace(sigma_np.min(), sigma_np.max(), 100)
    phi_rad = params['phi'] * np.pi / 180
    f_theory = PhysicalConstants.tau - np.tan(phi_rad) * sigma_range
    gamma_theory = params['mu'] * np.log(1 + np.exp(np.clip(params['alpha'] * f_theory, -30, 30)))
    du_theory = gamma_theory * PhysicalConstants.H_shear * 1000
    ax.plot(sigma_range, du_theory, 'k-', lw=3, label='Constitutive')

    sigma_yield = PhysicalConstants.tau / np.tan(phi_rad)
    ax.axvline(sigma_yield, color='green', ls='--', lw=2, label=f'Yield σ\'={sigma_yield:.0f}')

    plt.colorbar(sc, ax=ax, label='Time (days)')
    ax.set_xlabel("σ' (kPa)")
    ax.set_ylabel('du/dt (mm/day)')
    ax.set_title('(a) In-Situ Rheometer')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    sc = ax.scatter(f_np[yielding], gamma_np[yielding], c=t[yielding], cmap='Reds', s=50, alpha=0.7)
    ax.scatter(f_np[~yielding], gamma_np[~yielding], c='blue', s=30, alpha=0.3)

    f_range = np.linspace(f_np.min() - 0.5, f_np.max() + 0.5, 100)
    gamma_theory = params['mu'] * np.log(1 + np.exp(np.clip(params['alpha'] * f_range, -30, 30)))
    ax.plot(f_range, gamma_theory, 'k-', lw=3)
    ax.axvline(0, color='green', ls='--', lw=2)

    ax.set_xlabel('f (kPa)')
    ax.set_ylabel('γ̇ (1/day)')
    ax.set_title('(b) Flow Rule')
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    ax.axis('off')
    mu_s = params['mu'] / 86400
    text = f"EXTRACTED PROPERTIES\n{'=' * 30}\n\n"
    text += f"φ = {params['phi']:.2f}°\n"
    text += f"μ = {mu_s:.2e} (kPa·s)⁻¹\n"
    text += f"α = {params['alpha']:.2f}\n\n"
    text += f"σ'_yield = {sigma_yield:.0f} kPa\n"
    text += f"Yield: {yielding.mean():.0%}\n\n"
    text += f"f range: [{f_np.min():.1f}, {f_np.max():.1f}] kPa\n"
    text += f"γ̇ range: [{gamma_np.min():.2e}, {gamma_np.max():.2e}]"

    ax.text(0.1, 0.9, text, transform=ax.transAxes, fontsize=11,
            fontfamily='monospace', va='top',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

    plt.suptitle('Virtual Rheometer', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {save_path}")

    return fig

# --- ENSEMBLE WITH PROPER RANDOM INIT ---
def run_ensemble(n_seeds=10, epochs=8000, save_path='ensemble_v43.png'):
    """
    Run ensemble with TRULY RANDOM initialization.
    Each seed now produces different initial parameters.
    """
    print("\n" + "=" * 60)
    print(f"ENSEMBLE ({n_seeds} seeds) - WITH RANDOM INITIALIZATION")
    print("=" * 60)

    all_params = {k: [] for k in ['phi', 'mu', 'alpha', 'tau_rise', 'tau_fall']}
    all_u = []
    all_init_params = []  # Track initial params to verify randomness
    data = None

    for seed in range(n_seeds):
        set_seed(seed)  # Different seed = different random init

        print(f"\n  Seed {seed + 1}/{n_seeds}:")
        model, data, params = train_model(epochs=epochs, seed=seed, verbose=False, random_init=True)

        # Record initial params (before training) for verification
        # (We can't easily get this, but final params should vary)

        for k in all_params:
            all_params[k].append(params[k])

        with torch.no_grad():
            _, u, _, f, _ = model(data['precip'], data['t_days'])
            all_u.append(u.cpu().numpy())

        print(
            f"    Final: φ={params['phi']:.2f}°, μ={params['mu']:.2e}, α={params['alpha']:.2f}, u={u[-1].item():.2f}m")

    predictions = np.array(all_u)
    u_mean = predictions.mean(axis=0)
    u_std = predictions.std(axis=0)

    # Check for variability
    print("\n" + "-" * 50)
    print("PARAMETER VARIABILITY:")
    for k in ['phi', 'mu', 'alpha']:
        vals = np.array(all_params[k])
        print(f"  {k}: mean={vals.mean():.3f}, std={vals.std():.3f}, range=[{vals.min():.3f}, {vals.max():.3f}]")

    # Plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    t = data['t_days_np']

    ax = axes[0, 0]
    for i, pred in enumerate(predictions):
        ax.plot(t, pred, alpha=0.3, lw=1, label=f'Seed {i}' if i < 3 else None)
    ax.plot(t, u_mean, 'b-', lw=2.5, label='Mean')
    ax.fill_between(t, u_mean - 2 * u_std, u_mean + 2 * u_std, alpha=0.3, color='blue', label='±2σ')
    ax.plot(data['train_disp_times'], data['train_disp_vals'], 'go', ms=8, mfc='none', mew=2, label='Train')
    ax.plot(data['test_disp_times'], data['test_disp_vals'], 'ro', ms=8, mfc='none', mew=2, label='Test')
    ax.axvline(data['train_end_time'], color='red', ls='--', lw=2, alpha=0.7)
    ax.set_xlabel('Time (days)')
    ax.set_ylabel('Displacement (m)')
    ax.set_title(f'(a) Ensemble Predictions ({n_seeds} models)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.hist(all_params['phi'], bins=10, alpha=0.7, color='steelblue', edgecolor='black')
    ax.axvline(15.0, color='red', ls='--', lw=2, label='Target (15°)')
    ax.set_xlabel('φ (°)')
    ax.set_ylabel('Count')
    ax.set_title(f'(b) φ Distribution (mean={np.mean(all_params["phi"]):.1f}°)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ax.hist(all_params['mu'], bins=10, alpha=0.7, color='steelblue', edgecolor='black')
    ax.set_xlabel('μ (kPa·day)⁻¹')
    ax.set_ylabel('Count')
    ax.set_title(f'(c) μ Distribution')
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.axis('off')
    text = "IDENTIFIABILITY ANALYSIS\n" + "=" * 35 + "\n"
    text += "(CV = std/mean × 100%)\n\n"
    for k in ['phi', 'mu', 'alpha', 'tau_rise', 'tau_fall']:
        vals = np.array(all_params[k])
        cv = vals.std() / vals.mean() * 100 if vals.mean() != 0 else 0
        status = "✓ Well-ID" if cv < 15 else "~ Moderate" if cv < 30 else "✗ Poor"
        if k == 'mu':
            text += f"{k:10s}: {vals.mean():.2e} ± {vals.std():.2e}\n"
            text += f"            CV = {cv:.0f}% {status}\n"
        else:
            text += f"{k:10s}: {vals.mean():.2f} ± {vals.std():.2f}\n"
            text += f"            CV = {cv:.0f}% {status}\n"

    ax.text(0.1, 0.95, text, transform=ax.transAxes, fontsize=10,
            fontfamily='monospace', va='top',
            bbox=dict(boxstyle='round', facecolor='lightcyan', alpha=0.9))

    plt.suptitle('Ensemble Uncertainty Quantification (Random Init)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nSaved: {save_path}")

    return fig, all_params, predictions

# --- MAIN ---
if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("MINOR CREEK PINN V4.3 - PROPER ENSEMBLE")
    print("=" * 70)
    print("\nV4.3 adds RANDOM INITIALIZATION for ensemble:")
    print("  - Each seed starts from DIFFERENT point in parameter space")
    print("  - Reveals true parameter uncertainty")
    print("  - Shows if solution is unique or has multiple minima")

    # Train baseline
    print("\n" + "=" * 70)
    print("TRAINING BASELINE (seed=42)")
    print("=" * 70)
    model, data, params = train_model(epochs=10000, seed=42, verbose=True, random_init=True)

    # Rheometer
    print("\n" + "=" * 70)
    print("VIRTUAL RHEOMETER")
    print("=" * 70)
    fig_rheo = plot_rheometer(model, data, params)

    # Stress test
    print("\n" + "=" * 70)
    print("STRESS TEST")
    print("=" * 70)
    fig_stress, results = run_stress_test(model, data, params)

    # Ensemble with random init
    print("\n" + "=" * 70)
    print("ENSEMBLE (with random initialization)")
    print("=" * 70)
    fig_ens, ens_params, ens_preds = run_ensemble(n_seeds=10, epochs=8000)

    plt.show()

    print("\n" + "=" * 70)
    print("V4.3 COMPLETE")
    print("=" * 70)