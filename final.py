"""
weighted_burn2_mission_optimiser_strict.py

Strict weighted Burn-2 and mission trajectory optimiser for the Earth-Moon PCR3BP project.

Run:
    python weighted_burn2_mission_optimiser_strict.py

This version:
1. Searches multiple candidate Burn-2 points for each initial velocity.
2. Rejects weak fly-by-like cases using stricter lunar-capture conditions.
3. Plots/exports only the true mission path: pre-burn segment truncated at Burn 2,
   followed by the post-burn lunar orbit.
4. Uses larger default scan settings and optional multiprocessing for M4 Pro.
"""

import os
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.integrate import solve_ivp
from scipy.spatial import cKDTree


# ============================================================
# 1. Physical constants
# ============================================================

MU = 0.01215

EARTH_MOON_DISTANCE_KM = 384400.0
MOON_RADIUS_KM = 1737.4
EARTH_RADIUS_KM = 6371.0

LUNAR_PERIOD_DAYS = 27.321661
SECONDS_PER_DAY = 86400.0

VELOCITY_UNIT_KM_S = (
    2.0 * np.pi * EARTH_MOON_DISTANCE_KM
    / (LUNAR_PERIOD_DAYS * SECONDS_PER_DAY)
)

G0 = 9.80665


# ============================================================
# 2. Larger defaults for M4 Pro
# ============================================================

X0_DEFAULT = -MU + 0.10
Y0_DEFAULT = 0.0
SPACECRAFT_MASS_DEFAULT = 1000.0

R_TARGET_DEFAULT = 0.08

# Candidate Burn-2 search region around the Moon.
CANDIDATE_R_MIN_DEFAULT = 0.045
CANDIDATE_R_MAX_DEFAULT = 0.18
MAX_BURN_CANDIDATES_DEFAULT = 24

ISP_DEFAULT = 320.0

T_END_DEFAULT = 35.0
N_PRE_POINTS_DEFAULT = 2600

POST_BURN_TIME_DEFAULT = 8.0
N_POST_POINTS_DEFAULT = 1800

R_EARTH_CRASH_DEFAULT = EARTH_RADIUS_KM / EARTH_MOON_DISTANCE_KM
R_MOON_CRASH_DEFAULT = MOON_RADIUS_KM / EARTH_MOON_DISTANCE_KM
R_ESCAPE_DEFAULT = 4.5

MAX_POST_BURN_MOON_DISTANCE_DEFAULT = 0.28
MIN_REVOLUTIONS_AROUND_MOON_DEFAULT = 2.5

# Strict orbit-quality filter.
# Q = |mean_r_moon - R_target| + (max_r_moon - min_r_moon)
MAX_ORBIT_QUALITY_DEFAULT = 0.12
MAX_RADIAL_VARIATION_DEFAULT = 0.16

K_NEIGHBOURS_DEFAULT = 49

# Wider scan range and larger grids.
VX_MIN_DEFAULT = 2.2
VX_MAX_DEFAULT = 7.8
VY_MIN_DEFAULT = -2.6
VY_MAX_DEFAULT = 3.6

N_VX_COARSE_DEFAULT = 45
N_VY_COARSE_DEFAULT = 45

N_VX_FINE_DEFAULT = 65
N_VY_FINE_DEFAULT = 65

FINE_HALF_WIDTH_VX_DEFAULT = 0.55
FINE_HALF_WIDTH_VY_DEFAULT = 0.55

N_WORKERS_DEFAULT = max(1, min(8, (os.cpu_count() or 8) - 2))
DPI = 220

# Monte Carlo perturbation validation defaults.
RUN_MONTE_CARLO_DEFAULT = "yes"
MC_TRIALS_DEFAULT = 100
MC_SIGMAS_DEFAULT = [0.001, 0.003, 0.005, 0.01, 0.02]
MC_RANDOM_SEED_DEFAULT = 42


# ============================================================
# 3. Helper functions
# ============================================================

def ask_float(prompt, default):
    text = input(f"{prompt} [default = {default}]: ").strip()
    return float(default) if text == "" else float(text)


def ask_int(prompt, default):
    text = input(f"{prompt} [default = {default}]: ").strip()
    return int(default) if text == "" else int(text)


def ask_yes_no(prompt, default="yes"):
    """Ask a yes/no question. Pressing Enter uses the default."""
    text = input(f"{prompt} ['yes', 'no'] [default = {default}]: ").strip().lower()
    if text == "":
        text = str(default).strip().lower()
    return text in ["yes", "y", "true", "1"]


def parse_sigma_list(text, default_values):
    """Convert comma-separated sigma values into a list of floats."""
    if text.strip() == "":
        return list(default_values)
    return [float(x.strip()) for x in text.split(",") if x.strip() != ""]


def normalise_user_weights(raw_weights):
    total = sum(max(0.0, float(v)) for v in raw_weights.values())
    if total <= 0:
        n = len(raw_weights)
        return {k: 1.0 / n for k in raw_weights}
    return {k: max(0.0, float(v)) / total for k, v in raw_weights.items()}


def minmax_normalise_array(values):
    arr = np.asarray(values, dtype=float)
    out = np.full_like(arr, np.nan, dtype=float)
    valid = np.isfinite(arr)
    if np.sum(valid) == 0:
        return out
    vmin = np.min(arr[valid])
    vmax = np.max(arr[valid])
    if np.isclose(vmin, vmax):
        out[valid] = 0.0
    else:
        out[valid] = (arr[valid] - vmin) / (vmax - vmin)
    return out


def minmax_normalise_series(series):
    return pd.Series(minmax_normalise_array(series.to_numpy(dtype=float)), index=series.index)


# ============================================================
# 4. PCR3BP equations
# ============================================================

def cr3bp_equations(t, state, mu=MU):
    x, y, vx, vy = state

    r1 = np.sqrt((x + mu) ** 2 + y ** 2)
    r2 = np.sqrt((x - 1.0 + mu) ** 2 + y ** 2)

    r1 = max(r1, 1e-12)
    r2 = max(r2, 1e-12)

    ax = (
        2.0 * vy
        + x
        - (1.0 - mu) * (x + mu) / r1**3
        - mu * (x - 1.0 + mu) / r2**3
    )

    ay = (
        -2.0 * vx
        + y
        - (1.0 - mu) * y / r1**3
        - mu * y / r2**3
    )

    return [vx, vy, ax, ay]


# ============================================================
# 5. Distance helpers
# ============================================================

def compute_distances_from_arrays(x, y):
    x_earth = -MU
    x_moon = 1.0 - MU
    r_earth = np.sqrt((x - x_earth) ** 2 + y**2)
    r_moon = np.sqrt((x - x_moon) ** 2 + y**2)
    r_origin = np.sqrt(x**2 + y**2)
    return r_earth, r_moon, r_origin


def compute_distances_df(df):
    return compute_distances_from_arrays(df["x"].to_numpy(), df["y"].to_numpy())


# ============================================================
# 6. Pre-burn integration
# ============================================================

def integrate_pre_burn_trajectory(
    x0,
    y0,
    vx0,
    vy0,
    spacecraft_mass,
    t_end,
    n_pre_points,
    R_earth_crash,
    R_moon_crash,
    R_escape,
):
    """
    Integrate the full pre-burn trajectory.
    It only stops on crash or escape, not at first target-shell entry.
    """

    state0 = [x0, y0, vx0, vy0]

    def event_crash_earth(t, state):
        x, y, vx, vy = state
        r_earth = np.sqrt((x + MU) ** 2 + y**2)
        return r_earth - R_earth_crash

    event_crash_earth.terminal = True
    event_crash_earth.direction = -1

    def event_crash_moon(t, state):
        x, y, vx, vy = state
        r_moon = np.sqrt((x - 1.0 + MU) ** 2 + y**2)
        return r_moon - R_moon_crash

    event_crash_moon.terminal = True
    event_crash_moon.direction = -1

    def event_escape(t, state):
        x, y, vx, vy = state
        r_origin = np.sqrt(x**2 + y**2)
        return R_escape - r_origin

    event_escape.terminal = True
    event_escape.direction = -1

    t_eval = np.linspace(0.0, t_end, n_pre_points)

    try:
        sol = solve_ivp(
            fun=lambda t, y: cr3bp_equations(t, y, MU),
            t_span=(0.0, t_end),
            y0=state0,
            t_eval=t_eval,
            events=[event_crash_earth, event_crash_moon, event_escape],
            rtol=1e-8,
            atol=1e-8,
            max_step=0.05,
        )
    except Exception:
        return None, "integration_failed"

    if not sol.success:
        return None, "integration_failed"

    if len(sol.t_events[0]) > 0:
        stop_reason = "crash_earth"
    elif len(sol.t_events[1]) > 0:
        stop_reason = "crash_moon"
    elif len(sol.t_events[2]) > 0:
        stop_reason = "escape"
    else:
        stop_reason = "reached_t_end"

    x, y, vx, vy = sol.y
    df = pd.DataFrame({
        "t": sol.t,
        "x": x,
        "y": y,
        "vx": vx,
        "vy": vy,
        "spacecraft_mass_kg": spacecraft_mass,
    })

    return df, stop_reason


# ============================================================
# 7. Burn-2 target velocity
# ============================================================

def compute_burn2_target_velocity_rotating(x, y, vx_arrival, vy_arrival):
    x_moon = 1.0 - MU
    rx = x - x_moon
    ry = y
    r = np.sqrt(rx**2 + ry**2)

    if r <= 1e-12:
        return None

    v_circ = np.sqrt(MU / r)
    rhat_x = rx / r
    rhat_y = ry / r

    t1_x = -rhat_y
    t1_y = rhat_x
    t2_x = rhat_y
    t2_y = -rhat_x

    vrel1_x = v_circ * t1_x
    vrel1_y = v_circ * t1_y
    vrel2_x = v_circ * t2_x
    vrel2_y = v_circ * t2_y

    # Rotating-frame correction: v_rot = v_rel + (ry, -rx)
    vrot1_x = vrel1_x + ry
    vrot1_y = vrel1_y - rx
    vrot2_x = vrel2_x + ry
    vrot2_y = vrel2_y - rx

    dv1 = np.sqrt((vrot1_x - vx_arrival) ** 2 + (vrot1_y - vy_arrival) ** 2)
    dv2 = np.sqrt((vrot2_x - vx_arrival) ** 2 + (vrot2_y - vy_arrival) ** 2)

    if dv1 <= dv2:
        return {
            "direction": "prograde",
            "vx_target": float(vrot1_x),
            "vy_target": float(vrot1_y),
            "delta_v2": float(dv1),
            "v_circ_local": float(v_circ),
            "r_moon": float(r),
        }

    return {
        "direction": "retrograde",
        "vx_target": float(vrot2_x),
        "vy_target": float(vrot2_y),
        "delta_v2": float(dv2),
        "v_circ_local": float(v_circ),
        "r_moon": float(r),
    }


# ============================================================
# 8. Post-burn integration and strict capture validation
# ============================================================

def integrate_post_burn(burn_state, spacecraft_mass, post_burn_time, n_post_points):
    t_eval = np.linspace(0.0, post_burn_time, n_post_points)

    try:
        sol = solve_ivp(
            fun=lambda t, y: cr3bp_equations(t, y, MU),
            t_span=(0.0, post_burn_time),
            y0=burn_state,
            t_eval=t_eval,
            rtol=1e-8,
            atol=1e-8,
            max_step=0.03,
        )
    except Exception:
        return None

    if not sol.success:
        return None

    x, y, vx, vy = sol.y
    return pd.DataFrame({
        "t_post": sol.t,
        "x": x,
        "y": y,
        "vx": vx,
        "vy": vy,
        "spacecraft_mass_kg": spacecraft_mass,
    })


def validate_post_burn_capture(
    post_df,
    R_target,
    R_earth_crash,
    R_moon_crash,
    R_escape,
    max_post_burn_moon_distance,
    min_revolutions,
    max_orbit_quality,
    max_radial_variation,
):
    """
    Strict validation. This prevents weak fly-by-like trajectories from being accepted.
    """

    if post_df is None or len(post_df) < 10:
        return {"captured": False, "reason": "post_integration_failed"}

    x = post_df["x"].to_numpy()
    y = post_df["y"].to_numpy()
    r_earth, r_moon, r_origin = compute_distances_from_arrays(x, y)

    r_min = float(np.min(r_moon))
    r_max = float(np.max(r_moon))
    r_mean = float(np.mean(r_moon))
    radial_variation = r_max - r_min
    mean_radius_error = abs(r_mean - R_target)
    orbit_quality = mean_radius_error + radial_variation

    diagnostic = {
        "post_min_r_moon": r_min,
        "post_max_r_moon": r_max,
        "post_mean_r_moon": r_mean,
        "radial_variation": radial_variation,
        "orbit_quality": orbit_quality,
    }

    if np.any(r_earth < R_earth_crash):
        return {"captured": False, "reason": "post_burn_crash_earth", **diagnostic}

    if np.any(r_moon < R_moon_crash):
        return {"captured": False, "reason": "post_burn_crash_moon", **diagnostic}

    if np.any(r_origin > R_escape):
        return {"captured": False, "reason": "post_burn_escape", **diagnostic}

    if r_max > max_post_burn_moon_distance:
        return {"captured": False, "reason": "post_burn_not_bound_to_moon_region", **diagnostic}

    x_moon = 1.0 - MU
    angle = np.unwrap(np.arctan2(y, x - x_moon))
    revolutions = float(abs(angle[-1] - angle[0]) / (2.0 * np.pi))
    diagnostic["post_revolutions"] = revolutions

    if revolutions < min_revolutions:
        return {"captured": False, "reason": "not_enough_revolutions", **diagnostic}

    if radial_variation > max_radial_variation:
        return {"captured": False, "reason": "radial_variation_too_large", **diagnostic}

    if orbit_quality > max_orbit_quality:
        return {"captured": False, "reason": "orbit_quality_too_poor", **diagnostic}

    return {"captured": True, "reason": "valid_lunar_capture", **diagnostic}


# ============================================================
# 9. Fuel and candidate scoring
# ============================================================

def rocket_equation(delta_v_total_normalized, spacecraft_mass, Isp):
    delta_v_km_s = delta_v_total_normalized * VELOCITY_UNIT_KM_S
    delta_v_m_s = delta_v_km_s * 1000.0
    mass_ratio_final_to_initial = np.exp(-delta_v_m_s / (Isp * G0))
    fuel_fraction = 1.0 - mass_ratio_final_to_initial
    fuel_mass = spacecraft_mass * fuel_fraction
    final_mass = spacecraft_mass - fuel_mass

    return {
        "delta_v_total_km_s": float(delta_v_km_s),
        "delta_v_total_m_s": float(delta_v_m_s),
        "fuel_fraction": float(fuel_fraction),
        "fuel_mass_kg": float(fuel_mass),
        "final_mass_kg": float(final_mass),
        "mass_ratio_final_to_initial": float(mass_ratio_final_to_initial),
    }


def choose_candidate_indices(pre_df, r_min, r_max, max_candidates):
    x = pre_df["x"].to_numpy()
    y = pre_df["y"].to_numpy()
    _, r_moon, _ = compute_distances_from_arrays(x, y)
    candidate_indices = np.where((r_moon >= r_min) & (r_moon <= r_max))[0]

    if len(candidate_indices) == 0:
        return []

    if len(candidate_indices) <= max_candidates:
        return candidate_indices.tolist()

    selected_positions = np.linspace(0, len(candidate_indices) - 1, max_candidates)
    selected_positions = np.round(selected_positions).astype(int)
    return candidate_indices[selected_positions].tolist()


def evaluate_burn_candidate(
    pre_df,
    candidate_index,
    vx0,
    vy0,
    spacecraft_mass,
    post_burn_time,
    n_post_points,
    R_target,
    Isp,
    R_earth_crash,
    R_moon_crash,
    R_escape,
    max_post_burn_moon_distance,
    min_revolutions,
    max_orbit_quality,
    max_radial_variation,
):
    row = pre_df.iloc[candidate_index]

    t_burn = float(row["t"])
    x_burn = float(row["x"])
    y_burn = float(row["y"])
    vx_arrival = float(row["vx"])
    vy_arrival = float(row["vy"])

    target = compute_burn2_target_velocity_rotating(
        x=x_burn,
        y=y_burn,
        vx_arrival=vx_arrival,
        vy_arrival=vy_arrival,
    )

    if target is None:
        return None, None

    burn_state = [x_burn, y_burn, target["vx_target"], target["vy_target"]]

    post_df = integrate_post_burn(
        burn_state=burn_state,
        spacecraft_mass=spacecraft_mass,
        post_burn_time=post_burn_time,
        n_post_points=n_post_points,
    )

    capture_check = validate_post_burn_capture(
        post_df=post_df,
        R_target=R_target,
        R_earth_crash=R_earth_crash,
        R_moon_crash=R_moon_crash,
        R_escape=R_escape,
        max_post_burn_moon_distance=max_post_burn_moon_distance,
        min_revolutions=min_revolutions,
        max_orbit_quality=max_orbit_quality,
        max_radial_variation=max_radial_variation,
    )

    candidate = {
        "candidate_index": candidate_index,
        "candidate_success": bool(capture_check["captured"]),
        "post_capture_reason": capture_check["reason"],
        "t_burn2": t_burn,
        "x_burn2": x_burn,
        "y_burn2": y_burn,
        "vx_arrival_burn2": vx_arrival,
        "vy_arrival_burn2": vy_arrival,
        "r_moon_burn2": target["r_moon"],
        "burn2_direction": target["direction"],
        "delta_v2_normalized": target["delta_v2"],
    }

    for key in [
        "post_min_r_moon",
        "post_max_r_moon",
        "post_mean_r_moon",
        "radial_variation",
        "orbit_quality",
        "post_revolutions",
    ]:
        if key in capture_check:
            candidate[key] = capture_check[key]

    if not capture_check["captured"]:
        return candidate, post_df

    delta_v1 = np.sqrt(vx0**2 + vy0**2)
    delta_v2 = target["delta_v2"]
    delta_v_total = delta_v1 + delta_v2

    rocket = rocket_equation(
        delta_v_total_normalized=delta_v_total,
        spacecraft_mass=spacecraft_mass,
        Isp=Isp,
    )

    candidate.update({
        "vx_target_burn2": target["vx_target"],
        "vy_target_burn2": target["vy_target"],
        "v_circ_local": target["v_circ_local"],
        "delta_v1_normalized": float(delta_v1),
        "delta_v2_normalized": float(delta_v2),
        "delta_v_total_normalized": float(delta_v_total),
        "delta_v_total_km_s": rocket["delta_v_total_km_s"],
        "delta_v_total_m_s": rocket["delta_v_total_m_s"],
        "fuel_fraction": rocket["fuel_fraction"],
        "fuel_mass_kg": rocket["fuel_mass_kg"],
        "final_mass_kg": rocket["final_mass_kg"],
        "mass_ratio_final_to_initial": rocket["mass_ratio_final_to_initial"],
    })

    return candidate, post_df


def select_best_burn_candidate(successful_candidates, weights):
    if len(successful_candidates) == 0:
        return None

    df = pd.DataFrame(successful_candidates).copy()

    df["fuel_norm_burn"] = minmax_normalise_array(df["fuel_fraction"].to_numpy())
    df["time_norm_burn"] = minmax_normalise_array(df["t_burn2"].to_numpy())
    df["quality_norm_burn"] = minmax_normalise_array(df["orbit_quality"].to_numpy())

    burn_weights = normalise_user_weights({
        "fuel": weights["fuel"],
        "time": weights["time"],
        "quality": weights["quality"],
    })

    df["burn_score"] = (
        burn_weights["fuel"] * df["fuel_norm_burn"]
        + burn_weights["time"] * df["time_norm_burn"]
        + burn_weights["quality"] * df["quality_norm_burn"]
    )

    return df.sort_values("burn_score", ascending=True).iloc[0].to_dict()


# ============================================================
# 10. Evaluate one initial velocity
# ============================================================

def evaluate_initial_velocity(
    trajectory_id,
    x0,
    y0,
    vx0,
    vy0,
    spacecraft_mass,
    t_end,
    n_pre_points,
    post_burn_time,
    n_post_points,
    R_target,
    candidate_r_min,
    candidate_r_max,
    max_burn_candidates,
    Isp,
    R_earth_crash,
    R_moon_crash,
    R_escape,
    max_post_burn_moon_distance,
    min_revolutions,
    max_orbit_quality,
    max_radial_variation,
    weights,
    return_trajectories=False,
):
    pre_df, stop_reason = integrate_pre_burn_trajectory(
        x0=x0,
        y0=y0,
        vx0=vx0,
        vy0=vy0,
        spacecraft_mass=spacecraft_mass,
        t_end=t_end,
        n_pre_points=n_pre_points,
        R_earth_crash=R_earth_crash,
        R_moon_crash=R_moon_crash,
        R_escape=R_escape,
    )

    base_row = {
        "trajectory_id": trajectory_id,
        "x0": x0,
        "y0": y0,
        "vx0": vx0,
        "vy0": vy0,
        "v0": float(np.sqrt(vx0**2 + vy0**2)),
        "spacecraft_mass_kg": spacecraft_mass,
        "pre_stop_reason": stop_reason,
        "capture_success": False,
        "candidate_count": 0,
        "successful_candidate_count": 0,
        "fuel_fraction": np.nan,
        "transfer_time": np.nan,
        "orbit_quality": np.nan,
        "mission_score": np.nan,
    }

    if pre_df is None:
        base_row["outcome"] = "integration_failed"
        return base_row, [], None, None

    r_earth, r_moon, r_origin = compute_distances_df(pre_df)

    base_row["pre_min_distance_earth"] = float(np.min(r_earth))
    base_row["pre_min_distance_moon"] = float(np.min(r_moon))
    base_row["pre_max_distance_origin"] = float(np.max(r_origin))
    base_row["time_pre_final"] = float(pre_df["t"].iloc[-1])

    if stop_reason in ["crash_earth", "crash_moon"]:
        base_row["outcome"] = "crash"
        return base_row, [], pre_df if return_trajectories else None, None

    if stop_reason == "escape":
        base_row["outcome"] = "escape"
        return base_row, [], pre_df if return_trajectories else None, None

    candidate_indices = choose_candidate_indices(
        pre_df=pre_df,
        r_min=candidate_r_min,
        r_max=candidate_r_max,
        max_candidates=max_burn_candidates,
    )

    base_row["candidate_count"] = len(candidate_indices)

    if len(candidate_indices) == 0:
        base_row["outcome"] = "other"
        return base_row, [], pre_df if return_trajectories else None, None

    all_candidate_rows = []
    successful_candidates = []
    post_df_by_candidate = {}

    for idx in candidate_indices:
        candidate, post_df = evaluate_burn_candidate(
            pre_df=pre_df,
            candidate_index=idx,
            vx0=vx0,
            vy0=vy0,
            spacecraft_mass=spacecraft_mass,
            post_burn_time=post_burn_time,
            n_post_points=n_post_points,
            R_target=R_target,
            Isp=Isp,
            R_earth_crash=R_earth_crash,
            R_moon_crash=R_moon_crash,
            R_escape=R_escape,
            max_post_burn_moon_distance=max_post_burn_moon_distance,
            min_revolutions=min_revolutions,
            max_orbit_quality=max_orbit_quality,
            max_radial_variation=max_radial_variation,
        )

        if candidate is None:
            continue

        candidate["trajectory_id"] = trajectory_id
        candidate["vx0"] = vx0
        candidate["vy0"] = vy0

        all_candidate_rows.append(candidate)

        if candidate["candidate_success"]:
            successful_candidates.append(candidate)
            if return_trajectories:
                post_df_by_candidate[int(candidate["candidate_index"])] = post_df

    base_row["successful_candidate_count"] = len(successful_candidates)

    if len(successful_candidates) == 0:
        base_row["outcome"] = "near_moon_no_capture"
        return base_row, all_candidate_rows, pre_df if return_trajectories else None, None

    best_candidate = select_best_burn_candidate(successful_candidates, weights=weights)
    best_candidate_index = int(best_candidate["candidate_index"])
    best_post_df = post_df_by_candidate.get(best_candidate_index, None) if return_trajectories else None

    base_row.update(best_candidate)
    base_row["capture_success"] = True
    base_row["outcome"] = "true_capture"
    base_row["transfer_time"] = best_candidate["t_burn2"]

    return base_row, all_candidate_rows, pre_df if return_trajectories else None, best_post_df


def _worker_evaluate(payload):
    return evaluate_initial_velocity(**payload)


# ============================================================
# 11. Robustness, entropy, and global mission score
# ============================================================

def outcome_to_code(outcome):
    mapping = {
        "other": 0,
        "integration_failed": 0,
        "near_moon_no_capture": 1,
        "crash": 2,
        "escape": 3,
        "true_capture": 4,
        "worker_failed": 0,
    }
    return mapping.get(str(outcome), 0)


def shannon_entropy_from_codes(codes):
    codes = np.asarray(codes, dtype=int)
    possible_codes = [0, 1, 2, 3, 4]
    counts = np.array([np.sum(codes == c) for c in possible_codes], dtype=float)
    total = counts.sum()
    if total <= 0:
        return np.nan
    p = counts / total
    p = p[p > 0]
    H = -np.sum(p * np.log(p))
    H_max = np.log(len(possible_codes))
    return float(H / H_max)


def compute_local_robustness_and_entropy(df, k_neighbours):
    """
    Compute local robustness and outcome entropy in vx-vy space.

    Robust version:
    - cKDTree cannot accept NaN or inf coordinates.
    - Failed worker rows or corrupted rows are kept in the CSV, but are excluded
      from the neighbour search if vx0/vy0 are not finite.
    - Non-finite rows receive robustness = 0 and entropy = NaN.
    """

    df = df.copy()
    n = len(df)

    if n == 0:
        return df

    points_all = df[["vx0", "vy0"]].to_numpy(dtype=float)
    finite_mask = np.isfinite(points_all).all(axis=1)

    df["robustness"] = 0.0
    df["outcome_entropy"] = np.nan
    df["local_capture_count"] = 0
    df["local_total_count"] = 0
    df["k_neighbours"] = 0

    if np.sum(finite_mask) == 0:
        print("Warning: no finite vx0/vy0 points available for robustness/entropy.")
        return df

    valid_indices = np.where(finite_mask)[0]
    points = points_all[finite_mask]

    k = min(k_neighbours, len(points))
    tree = cKDTree(points)
    distances, indices = tree.query(points, k=k)

    if k == 1:
        indices = indices.reshape(-1, 1)

    capture_array = df.loc[finite_mask, "capture_success"].to_numpy(dtype=bool)
    outcome_codes = df.loc[finite_mask, "outcome_code"].to_numpy(dtype=int)

    robustness = np.zeros(len(points))
    entropy = np.zeros(len(points))
    local_capture_count = np.zeros(len(points), dtype=int)
    local_total_count = np.zeros(len(points), dtype=int)

    for i in range(len(points)):
        neigh = indices[i]
        local_capture = capture_array[neigh]
        local_codes = outcome_codes[neigh]

        local_capture_count[i] = int(np.sum(local_capture))
        local_total_count[i] = len(neigh)
        robustness[i] = local_capture_count[i] / local_total_count[i]
        entropy[i] = shannon_entropy_from_codes(local_codes)

    df.loc[valid_indices, "robustness"] = robustness
    df.loc[valid_indices, "outcome_entropy"] = entropy
    df.loc[valid_indices, "local_capture_count"] = local_capture_count
    df.loc[valid_indices, "local_total_count"] = local_total_count
    df.loc[valid_indices, "k_neighbours"] = k

    return df


def compute_global_mission_score(df, weights, k_neighbours):
    df = df.copy()
    df["outcome_code"] = df["outcome"].apply(outcome_to_code)
    df = compute_local_robustness_and_entropy(df, k_neighbours=k_neighbours)

    capture = df["capture_success"] == True

    df["fuel_norm"] = np.nan
    df["time_norm"] = np.nan
    df["quality_norm"] = np.nan
    df["entropy_norm"] = np.nan
    df["mission_score"] = np.nan

    df.loc[capture, "fuel_norm"] = minmax_normalise_series(df.loc[capture, "fuel_fraction"])
    df.loc[capture, "time_norm"] = minmax_normalise_series(df.loc[capture, "transfer_time"])
    df.loc[capture, "quality_norm"] = minmax_normalise_series(df.loc[capture, "orbit_quality"])
    df.loc[capture, "entropy_norm"] = minmax_normalise_series(df.loc[capture, "outcome_entropy"])

    df.loc[capture, "mission_score"] = (
        weights["fuel"] * df.loc[capture, "fuel_norm"]
        + weights["time"] * df.loc[capture, "time_norm"]
        + weights["quality"] * df.loc[capture, "quality_norm"]
        + weights["robustness"] * (1.0 - df.loc[capture, "robustness"])
        + weights["entropy"] * df.loc[capture, "entropy_norm"]
    )

    return df


def select_best_global_trajectory(df):
    valid = df[(df["capture_success"] == True) & (df["mission_score"].notna())].copy()
    if len(valid) == 0:
        return None
    return valid.sort_values("mission_score", ascending=True).iloc[0].to_dict()


# ============================================================
# 12. Grid scan
# ============================================================

def make_payloads_for_grid(x0, y0, spacecraft_mass, vx_values, vy_values, settings, weights, start_id):
    payloads = []
    trajectory_id = start_id

    for vx0 in vx_values:
        for vy0 in vy_values:
            payloads.append({
                "trajectory_id": trajectory_id,
                "x0": x0,
                "y0": y0,
                "vx0": float(vx0),
                "vy0": float(vy0),
                "spacecraft_mass": spacecraft_mass,
                "t_end": settings["t_end"],
                "n_pre_points": settings["n_pre_points"],
                "post_burn_time": settings["post_burn_time"],
                "n_post_points": settings["n_post_points"],
                "R_target": settings["R_target"],
                "candidate_r_min": settings["candidate_r_min"],
                "candidate_r_max": settings["candidate_r_max"],
                "max_burn_candidates": settings["max_burn_candidates"],
                "Isp": settings["Isp"],
                "R_earth_crash": settings["R_earth_crash"],
                "R_moon_crash": settings["R_moon_crash"],
                "R_escape": settings["R_escape"],
                "max_post_burn_moon_distance": settings["max_post_burn_moon_distance"],
                "min_revolutions": settings["min_revolutions"],
                "max_orbit_quality": settings["max_orbit_quality"],
                "max_radial_variation": settings["max_radial_variation"],
                "weights": weights,
                "return_trajectories": False,
            })
            trajectory_id += 1

    return payloads, trajectory_id


def scan_velocity_grid(
    x0,
    y0,
    spacecraft_mass,
    vx_values,
    vy_values,
    settings,
    weights,
    start_id=0,
    n_workers=1,
):
    payloads, next_id = make_payloads_for_grid(
        x0=x0,
        y0=y0,
        spacecraft_mass=spacecraft_mass,
        vx_values=vx_values,
        vy_values=vy_values,
        settings=settings,
        weights=weights,
        start_id=start_id,
    )

    total = len(payloads)
    rows = []
    candidate_rows = []

    print(f"Total cases in this scan: {total}")
    print(f"Using workers: {n_workers}")

    if n_workers <= 1:
        for i, payload in enumerate(payloads, start=1):
            row, cand, _pre, _post = _worker_evaluate(payload)
            rows.append(row)
            candidate_rows.extend(cand)
            if i % max(1, len(vy_values)) == 0 or i == total:
                print(f"Finished {i}/{total} cases")
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            future_to_id = {
                executor.submit(_worker_evaluate, payload): payload["trajectory_id"]
                for payload in payloads
            }
            done_count = 0
            for future in as_completed(future_to_id):
                try:
                    row, cand, _pre, _post = future.result()
                    rows.append(row)
                    candidate_rows.extend(cand)
                except Exception as exc:
                    trajectory_id = future_to_id[future]
                    # Keep the original vx0/vy0 even if a worker fails.
                    # cKDTree later needs finite coordinates in the vx-vy plane.
                    # Using NaN here would crash the robustness/entropy calculation.
                    rows.append({
                        "trajectory_id": trajectory_id,
                        "x0": x0,
                        "y0": y0,
                        "vx0": payload.get("vx0", np.nan),
                        "vy0": payload.get("vy0", np.nan),
                        "v0": float(np.sqrt(payload.get("vx0", np.nan)**2 + payload.get("vy0", np.nan)**2))
                              if np.isfinite(payload.get("vx0", np.nan)) and np.isfinite(payload.get("vy0", np.nan)) else np.nan,
                        "outcome": "worker_failed",
                        "capture_success": False,
                        "candidate_count": 0,
                        "successful_candidate_count": 0,
                        "fuel_fraction": np.nan,
                        "transfer_time": np.nan,
                        "orbit_quality": np.nan,
                        "error": str(exc),
                    })
                done_count += 1
                if done_count % max(1, len(vy_values)) == 0 or done_count == total:
                    print(f"Finished {done_count}/{total} cases")

    scan_df = pd.DataFrame(rows)
    candidate_df = pd.DataFrame(candidate_rows)
    return scan_df, candidate_df, next_id


# ============================================================
# 13. Rerun best trajectory for full time series
# ============================================================

def rerun_best_trajectory(best_row, settings, weights):
    row, candidate_rows, pre_df, post_df = evaluate_initial_velocity(
        trajectory_id=int(best_row["trajectory_id"]),
        x0=float(best_row["x0"]),
        y0=float(best_row["y0"]),
        vx0=float(best_row["vx0"]),
        vy0=float(best_row["vy0"]),
        spacecraft_mass=float(best_row["spacecraft_mass_kg"]),
        t_end=settings["t_end"],
        n_pre_points=settings["n_pre_points"],
        post_burn_time=settings["post_burn_time"],
        n_post_points=settings["n_post_points"],
        R_target=settings["R_target"],
        candidate_r_min=settings["candidate_r_min"],
        candidate_r_max=settings["candidate_r_max"],
        max_burn_candidates=settings["max_burn_candidates"],
        Isp=settings["Isp"],
        R_earth_crash=settings["R_earth_crash"],
        R_moon_crash=settings["R_moon_crash"],
        R_escape=settings["R_escape"],
        max_post_burn_moon_distance=settings["max_post_burn_moon_distance"],
        min_revolutions=settings["min_revolutions"],
        max_orbit_quality=settings["max_orbit_quality"],
        max_radial_variation=settings["max_radial_variation"],
        weights=weights,
        return_trajectories=True,
    )
    return row, pre_df, post_df, pd.DataFrame(candidate_rows)


# ============================================================
# 14. Plotting and export
# ============================================================

def plot_outcome_map(df, best_row=None, filename="weighted_outcome_map.png"):
    plt.figure(figsize=(10, 7))
    sc = plt.scatter(
        df["vx0"], df["vy0"], c=df["outcome_code"],
        s=28, cmap="viridis", vmin=0, vmax=4, alpha=0.9,
    )
    cbar = plt.colorbar(sc, ticks=[0, 1, 2, 3, 4])
    cbar.ax.set_yticklabels(["Other", "Near Moon no capture", "Crash", "Escape", "True capture"])

    if best_row is not None:
        plt.scatter([best_row["vx0"]], [best_row["vy0"]], marker="*", s=240, edgecolors="black", label="Selected best")
        plt.legend()

    plt.xlabel("Initial vx0")
    plt.ylabel("Initial vy0")
    plt.title("Outcome map with strict weighted Burn-2 optimisation")
    plt.grid(True, alpha=0.35)
    plt.savefig(filename, dpi=DPI, bbox_inches="tight")
    print(f"Saved: {filename}")
    plt.show()


def plot_metric_map(df, value_col, title, label, filename, best_row=None, only_capture=False, cmap="viridis"):
    plot_df = df.copy()
    if only_capture:
        plot_df = plot_df[plot_df["capture_success"] == True].copy()
    plot_df = plot_df.dropna(subset=[value_col])

    if len(plot_df) == 0:
        print(f"No data to plot: {filename}")
        return

    plt.figure(figsize=(10, 7))
    sc = plt.scatter(plot_df["vx0"], plot_df["vy0"], c=plot_df[value_col], s=30, cmap=cmap, alpha=0.9)
    plt.colorbar(sc, label=label)

    if best_row is not None:
        plt.scatter([best_row["vx0"]], [best_row["vy0"]], marker="*", s=240, edgecolors="black", label="Selected best")
        plt.legend()

    plt.xlabel("Initial vx0")
    plt.ylabel("Initial vy0")
    plt.title(title)
    plt.grid(True, alpha=0.35)
    plt.savefig(filename, dpi=DPI, bbox_inches="tight")
    print(f"Saved: {filename}")
    plt.show()


def plot_tradeoff(df, x_col, y_col, xlabel, ylabel, title, filename, best_row=None):
    capture = df[df["capture_success"] == True].dropna(subset=[x_col, y_col]).copy()
    if len(capture) == 0:
        print(f"No capture data for: {filename}")
        return

    plt.figure(figsize=(8, 6))
    plt.scatter(capture[x_col], capture[y_col], s=24, alpha=0.65, label="True capture cases")

    if best_row is not None and x_col in best_row and y_col in best_row:
        plt.scatter([best_row[x_col]], [best_row[y_col]], marker="*", s=240, edgecolors="black", label="Selected best")

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.35)
    plt.legend()
    plt.savefig(filename, dpi=DPI, bbox_inches="tight")
    print(f"Saved: {filename}")
    plt.show()


def plot_best_trajectory(pre_df, post_df, best_row, R_target, filename="weighted_best_trajectory.png"):
    """
    Plot the actual mission trajectory:
    blue = pre-burn segment only up to Burn 2;
    orange = post-burn lunar orbit.
    """

    if pre_df is None or post_df is None or best_row is None:
        print("No best trajectory to plot.")
        return

    x_earth = -MU
    x_moon = 1.0 - MU
    t_burn2 = float(best_row["t_burn2"])

    pre_plot = pre_df[pre_df["t"] <= t_burn2].copy()
    burn2_point = pd.DataFrame([{
        "t": t_burn2,
        "x": best_row["x_burn2"],
        "y": best_row["y_burn2"],
        "vx": best_row["vx_arrival_burn2"],
        "vy": best_row["vy_arrival_burn2"],
        "spacecraft_mass_kg": best_row["spacecraft_mass_kg"],
    }])
    pre_plot = pd.concat([pre_plot, burn2_point], ignore_index=True)
    pre_plot = pre_plot.sort_values("t").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.plot(pre_plot["x"], pre_plot["y"], label="Pre-burn transfer", linewidth=1.7)
    ax.plot(post_df["x"], post_df["y"], label="Post-burn lunar orbit", linewidth=2.0)

    ax.scatter([x_earth], [0], s=45, label="Earth", zorder=5)
    ax.scatter([x_moon], [0], s=45, label="Moon", zorder=5)
    ax.scatter([pre_plot["x"].iloc[0]], [pre_plot["y"].iloc[0]], s=80, marker="o", label="Start", zorder=6)
    ax.scatter([best_row["x_burn2"]], [best_row["y_burn2"]], s=240, marker="*", label="Weighted Burn 2", zorder=7)

    theta = np.linspace(0.0, 2.0 * np.pi, 500)
    ax.plot(x_moon + R_target * np.cos(theta), R_target * np.sin(theta), linestyle="--", label=f"Nominal target orbit R={R_target}")

    ax.text(x_earth, -0.055, "Earth", ha="center")
    ax.text(x_moon, -0.055, "Moon", ha="center")
    ax.text(best_row["x_burn2"], best_row["y_burn2"] + 0.035, "Burn 2", ha="center")

    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(-0.65, 0.65)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x / Earth-Moon distance")
    ax.set_ylabel("y / Earth-Moon distance")
    ax.set_title("Selected strict weighted trajectory")
    ax.grid(True, alpha=0.5)
    ax.legend()
    plt.savefig(filename, dpi=DPI, bbox_inches="tight")
    print(f"Saved: {filename}")
    plt.show()


def plot_near_moon(post_df, best_row, R_target, filename="weighted_near_moon_orbit.png"):
    if post_df is None or best_row is None:
        return

    x_moon = 1.0 - MU
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(post_df["x"], post_df["y"], linewidth=2.0, label="Post-burn lunar orbit")
    ax.scatter([x_moon], [0], s=55, label="Moon", zorder=5)

    theta = np.linspace(0.0, 2.0 * np.pi, 500)
    ax.plot(x_moon + R_target * np.cos(theta), R_target * np.sin(theta), linestyle="--", linewidth=1.4, label=f"Nominal target orbit R={R_target}")
    ax.scatter([best_row["x_burn2"]], [best_row["y_burn2"]], marker="*", s=230, label="Burn 2", zorder=6)

    ax.text(x_moon, -0.035, "Moon", ha="center")
    ax.text(best_row["x_burn2"], best_row["y_burn2"] + 0.025, "Burn 2", ha="center")

    ax.set_xlim(x_moon - 0.30, x_moon + 0.30)
    ax.set_ylim(-0.30, 0.30)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x / Earth-Moon distance")
    ax.set_ylabel("y / Earth-Moon distance")
    ax.set_title("Near-Moon view of strict captured orbit")
    ax.grid(True, alpha=0.5)
    ax.legend()
    plt.savefig(filename, dpi=DPI, bbox_inches="tight")
    print(f"Saved: {filename}")
    plt.show()


def export_visualisation_csv(pre_df, post_df, best_row, R_target, filename="weighted_visualisation_best_trajectory.csv"):
    """
    Export clean CSV for visualisation.
    Pre-burn segment is truncated at Burn 2.
    """

    if pre_df is None or post_df is None or best_row is None:
        print("No visualisation CSV exported.")
        return

    x_earth = -MU
    y_earth = 0.0
    x_moon = 1.0 - MU
    y_moon = 0.0
    t_burn2 = float(best_row["t_burn2"])

    pre = pre_df[pre_df["t"] <= t_burn2].copy()
    pre["segment"] = "pre_burn_transfer"
    pre["is_burn2_point"] = False
    pre["t_global"] = pre["t"]

    if "t_post" not in pre.columns:
        pre["t_post"] = np.nan

    burn2 = pd.DataFrame([{
        "t": best_row["t_burn2"],
        "t_post": 0.0,
        "t_global": best_row["t_burn2"],
        "x": best_row["x_burn2"],
        "y": best_row["y_burn2"],
        "vx": best_row["vx_arrival_burn2"],
        "vy": best_row["vy_arrival_burn2"],
        "spacecraft_mass_kg": best_row["spacecraft_mass_kg"],
        "segment": "burn2",
        "is_burn2_point": True,
    }])

    post = post_df.copy()
    post["segment"] = "post_burn_lunar_orbit"
    post["is_burn2_point"] = False
    post["t_global"] = best_row["t_burn2"] + post["t_post"]

    if "t" not in post.columns:
        post["t"] = np.nan

    full = pd.concat([pre, burn2, post], ignore_index=True, sort=False)

    full["earth_x"] = x_earth
    full["earth_y"] = y_earth
    full["moon_x"] = x_moon
    full["moon_y"] = y_moon

    full["best_vx0"] = best_row["vx0"]
    full["best_vy0"] = best_row["vy0"]
    full["best_v0"] = best_row["v0"]
    full["fuel_fraction"] = best_row["fuel_fraction"]
    full["delta_v_total_km_s"] = best_row["delta_v_total_km_s"]
    full["mission_score"] = best_row["mission_score"]
    full["robustness"] = best_row["robustness"]
    full["outcome_entropy"] = best_row["outcome_entropy"]
    full["orbit_quality"] = best_row["orbit_quality"]
    full["post_revolutions"] = best_row["post_revolutions"]
    full["R_target"] = R_target

    full["x_relative_to_moon"] = full["x"] - x_moon
    full["y_relative_to_moon"] = full["y"] - y_moon
    full["r_moon"] = np.sqrt(full["x_relative_to_moon"] ** 2 + full["y_relative_to_moon"] ** 2)

    full["x_relative_to_earth"] = full["x"] - x_earth
    full["y_relative_to_earth"] = full["y"] - y_earth
    full["r_earth"] = np.sqrt(full["x_relative_to_earth"] ** 2 + full["y_relative_to_earth"] ** 2)

    full = full.sort_values("t_global").reset_index(drop=True)

    preferred_columns = [
        "t_global", "t", "t_post", "segment", "is_burn2_point",
        "x", "y", "vx", "vy",
        "earth_x", "earth_y", "moon_x", "moon_y",
        "x_relative_to_moon", "y_relative_to_moon", "r_moon",
        "x_relative_to_earth", "y_relative_to_earth", "r_earth",
        "spacecraft_mass_kg",
        "best_vx0", "best_vy0", "best_v0",
        "fuel_fraction", "delta_v_total_km_s", "mission_score",
        "robustness", "outcome_entropy", "orbit_quality", "post_revolutions", "R_target",
    ]

    existing = [c for c in preferred_columns if c in full.columns]
    others = [c for c in full.columns if c not in existing]
    full = full[existing + others]
    full.to_csv(filename, index=False)
    print(f"Saved: {filename}")


# ============================================================
# 15. Reporting
# ============================================================

def print_outcome_summary(df):
    print()
    print("=" * 80)
    print("Outcome statistics")
    print("=" * 80)

    total = len(df)
    counts = df["outcome"].value_counts()

    for outcome, count in counts.items():
        print(f"{outcome:22s}: {count:6d}  ({count / total:.3%})")

    n_capture = int(df["capture_success"].sum())
    print()
    print(f"Total cases: {total}")
    print(f"True capture cases: {n_capture} ({n_capture / total:.3%})")

    if n_capture > 0:
        capture = df[df["capture_success"] == True]
        print()
        print("True-capture metric ranges:")
        for col in [
            "fuel_fraction", "transfer_time", "orbit_quality", "robustness",
            "outcome_entropy", "mission_score", "post_revolutions", "radial_variation",
        ]:
            if col in capture.columns:
                valid = capture[col].dropna()
                if len(valid) > 0:
                    print(f"{col:22s}: min={valid.min():.6f}, median={valid.median():.6f}, max={valid.max():.6f}")


# ============================================================
# 16. Monte Carlo perturbation validation
# ============================================================

def run_monte_carlo_perturbation_validation(
    best_row,
    settings,
    weights,
    x0,
    y0,
    spacecraft_mass,
    sigmas,
    n_trials,
    random_seed=42,
):
    """
    Add small random perturbations to the selected initial velocity and
    re-run the same strict Burn-2 optimisation.

    For each sigma:
        vx0' = vx0 + Normal(0, sigma)
        vy0' = vy0 + Normal(0, sigma)

    The perturbed trajectory is allowed to re-select Burn 2 using the same
    weights, which tests whether nearby initial conditions still lead to
    strict lunar capture under the same decision rule.
    """

    if best_row is None:
        print("Monte Carlo skipped: no selected best trajectory.")
        return pd.DataFrame()

    rng = np.random.default_rng(int(random_seed))
    vx_base = float(best_row["vx0"])
    vy_base = float(best_row["vy0"])

    rows = []

    print()
    print("=" * 90)
    print("Monte Carlo perturbation validation")
    print("=" * 90)
    print("Perturbing the selected initial velocity and re-running strict capture validation.")
    print(f"Base vx0 = {vx_base:.8f}")
    print(f"Base vy0 = {vy_base:.8f}")

    trial_id = 0

    for sigma in sigmas:
        sigma = float(sigma)
        success_count = 0

        for j in range(int(n_trials)):
            dvx = rng.normal(0.0, sigma)
            dvy = rng.normal(0.0, sigma)
            vx_trial = vx_base + dvx
            vy_trial = vy_base + dvy

            row, candidate_rows, _pre_df, _post_df = evaluate_initial_velocity(
                trajectory_id=-1000000 - trial_id,
                x0=x0,
                y0=y0,
                vx0=vx_trial,
                vy0=vy_trial,
                spacecraft_mass=spacecraft_mass,
                t_end=settings["t_end"],
                n_pre_points=settings["n_pre_points"],
                post_burn_time=settings["post_burn_time"],
                n_post_points=settings["n_post_points"],
                R_target=settings["R_target"],
                candidate_r_min=settings["candidate_r_min"],
                candidate_r_max=settings["candidate_r_max"],
                max_burn_candidates=settings["max_burn_candidates"],
                Isp=settings["Isp"],
                R_earth_crash=settings["R_earth_crash"],
                R_moon_crash=settings["R_moon_crash"],
                R_escape=settings["R_escape"],
                max_post_burn_moon_distance=settings["max_post_burn_moon_distance"],
                min_revolutions=settings["min_revolutions"],
                max_orbit_quality=settings["max_orbit_quality"],
                max_radial_variation=settings["max_radial_variation"],
                weights=weights,
                return_trajectories=False,
            )

            success = bool(row.get("capture_success", False))
            outcome = "true_capture" if success else str(row.get("outcome", "unknown"))
            if success:
                success_count += 1

            rows.append({
                "sigma": sigma,
                "trial_index": j,
                "vx_base": vx_base,
                "vy_base": vy_base,
                "dvx": dvx,
                "dvy": dvy,
                "vx_trial": vx_trial,
                "vy_trial": vy_trial,
                "capture_success": success,
                "outcome": outcome,
                "fuel_fraction": row.get("fuel_fraction", np.nan),
                "transfer_time": row.get("transfer_time", np.nan),
                "orbit_quality": row.get("orbit_quality", np.nan),
                "candidate_count": row.get("candidate_count", np.nan),
                "successful_candidate_count": row.get("successful_candidate_count", np.nan),
            })

            trial_id += 1

        success_rate = success_count / int(n_trials) if int(n_trials) > 0 else np.nan
        print(f"sigma = {sigma:.5f} | success_rate = {success_rate:.3f} ({success_count}/{int(n_trials)})")

    mc_df = pd.DataFrame(rows)
    mc_df.to_csv("weighted_monte_carlo_perturbation_results.csv", index=False)
    print("Saved: weighted_monte_carlo_perturbation_results.csv")
    return mc_df


def summarise_monte_carlo_results(mc_df):
    """Summarise Monte Carlo trials by perturbation strength."""

    if mc_df is None or len(mc_df) == 0:
        return pd.DataFrame()

    summary_rows = []
    for sigma, group in mc_df.groupby("sigma"):
        n_trials = len(group)
        success_count = int(group["capture_success"].sum())
        successes = group[group["capture_success"] == True]
        row = {
            "sigma": sigma,
            "n_trials": n_trials,
            "success_count": success_count,
            "success_rate": success_count / n_trials if n_trials > 0 else np.nan,
            "mean_fuel_successes": successes["fuel_fraction"].mean() if len(successes) > 0 else np.nan,
            "std_fuel_successes": successes["fuel_fraction"].std() if len(successes) > 1 else np.nan,
            "mean_time_successes": successes["transfer_time"].mean() if len(successes) > 0 else np.nan,
            "mean_quality_successes": successes["orbit_quality"].mean() if len(successes) > 0 else np.nan,
        }
        outcome_counts = group["outcome"].value_counts()
        for outcome, count in outcome_counts.items():
            row[f"count_{outcome}"] = int(count)
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows).sort_values("sigma").reset_index(drop=True)
    summary_df.to_csv("weighted_monte_carlo_summary.csv", index=False)
    print("Saved: weighted_monte_carlo_summary.csv")
    return summary_df


def plot_monte_carlo_success_rate(summary_df, filename="weighted_monte_carlo_success_rate.png"):
    """Plot strict capture success rate against perturbation sigma."""

    if summary_df is None or len(summary_df) == 0:
        return

    plt.figure(figsize=(8, 6))
    plt.plot(summary_df["sigma"], summary_df["success_rate"], marker="o", linewidth=1.8)
    plt.xlabel("Initial velocity perturbation sigma")
    plt.ylabel("Strict capture success rate")
    plt.title("Monte Carlo perturbation validation")
    plt.grid(True, alpha=0.4)
    plt.ylim(-0.05, 1.05)
    plt.savefig(filename, dpi=DPI, bbox_inches="tight")
    print(f"Saved: {filename}")
    plt.show()


# ============================================================
# 17. Main
# ============================================================

def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    print("=" * 90)
    print("Strict weighted Burn-2 and mission trajectory optimiser")
    print("=" * 90)
    print()
    print("This version supports larger scans and optional multiprocessing for M4 Pro.")
    print("The plotted/exported pre-burn trajectory is truncated at Burn 2.")
    print("Weak fly-by-like cases are rejected by strict post-burn capture conditions.")
    print()
    print(f"Velocity unit ≈ {VELOCITY_UNIT_KM_S:.4f} km/s")
    print()

    print("Enter importance values from 0 to 10. They are normalised automatically.")
    print()

    raw_weights = {
        "fuel": ask_float("Importance of saving fuel", 6.0),
        "time": ask_float("Importance of short transfer time", 3.0),
        "quality": ask_float("Importance of post-burn orbit quality", 7.0),
        "robustness": ask_float("Importance of robustness to initial errors", 6.0),
        "entropy": ask_float("Importance of avoiding chaotic boundaries", 5.0),
    }

    weights = normalise_user_weights(raw_weights)

    print()
    print("Normalised weights:")
    for key, value in weights.items():
        print(f"{key:12s}: {value:.4f}")

    print()
    x0 = ask_float("Fixed initial x0", X0_DEFAULT)
    y0 = ask_float("Fixed initial y0", Y0_DEFAULT)
    spacecraft_mass = ask_float("Fixed spacecraft mass / kg", SPACECRAFT_MASS_DEFAULT)

    print()
    R_target = ask_float("Target lunar orbit radius R_target", R_TARGET_DEFAULT)
    candidate_r_min = ask_float("Candidate Burn-2 minimum Moon distance", CANDIDATE_R_MIN_DEFAULT)
    candidate_r_max = ask_float("Candidate Burn-2 maximum Moon distance", CANDIDATE_R_MAX_DEFAULT)
    max_burn_candidates = ask_int("Maximum Burn-2 candidates per trajectory", MAX_BURN_CANDIDATES_DEFAULT)

    print()
    Isp = ask_float("Specific impulse Isp / s", ISP_DEFAULT)

    print()
    t_end = ask_float("Maximum pre-burn integration time", T_END_DEFAULT)
    n_pre_points = ask_int("Number of pre-burn output points", N_PRE_POINTS_DEFAULT)
    post_burn_time = ask_float("Post-burn integration time", POST_BURN_TIME_DEFAULT)
    n_post_points = ask_int("Number of post-burn output points", N_POST_POINTS_DEFAULT)

    print()
    R_earth_crash = ask_float("Earth crash radius", R_EARTH_CRASH_DEFAULT)
    R_moon_crash = ask_float("Moon crash radius", R_MOON_CRASH_DEFAULT)
    R_escape = ask_float("Escape radius", R_ESCAPE_DEFAULT)

    print()
    max_post_burn_moon_distance = ask_float("Maximum allowed post-burn Moon distance", MAX_POST_BURN_MOON_DISTANCE_DEFAULT)
    min_revolutions = ask_float("Minimum post-burn revolutions around Moon", MIN_REVOLUTIONS_AROUND_MOON_DEFAULT)
    max_orbit_quality = ask_float("Maximum allowed orbit quality penalty", MAX_ORBIT_QUALITY_DEFAULT)
    max_radial_variation = ask_float("Maximum allowed radial variation", MAX_RADIAL_VARIATION_DEFAULT)
    k_neighbours = ask_int("k-nearest neighbours for robustness/entropy", K_NEIGHBOURS_DEFAULT)

    print()
    print("Wide coarse scan range:")
    vx_min = ask_float("vx_min", VX_MIN_DEFAULT)
    vx_max = ask_float("vx_max", VX_MAX_DEFAULT)
    vy_min = ask_float("vy_min", VY_MIN_DEFAULT)
    vy_max = ask_float("vy_max", VY_MAX_DEFAULT)
    n_vx_coarse = ask_int("Number of coarse vx samples", N_VX_COARSE_DEFAULT)
    n_vy_coarse = ask_int("Number of coarse vy samples", N_VY_COARSE_DEFAULT)

    print()
    print("Fine scan settings:")
    n_vx_fine = ask_int("Number of fine vx samples", N_VX_FINE_DEFAULT)
    n_vy_fine = ask_int("Number of fine vy samples", N_VY_FINE_DEFAULT)
    fine_half_width_vx = ask_float("Fine scan half-width in vx", FINE_HALF_WIDTH_VX_DEFAULT)
    fine_half_width_vy = ask_float("Fine scan half-width in vy", FINE_HALF_WIDTH_VY_DEFAULT)

    print()
    n_workers = ask_int("Number of parallel workers", N_WORKERS_DEFAULT)

    print()
    run_monte_carlo = ask_yes_no("Run Monte Carlo perturbation validation after optimisation?", RUN_MONTE_CARLO_DEFAULT)
    mc_trials = MC_TRIALS_DEFAULT
    mc_sigmas = list(MC_SIGMAS_DEFAULT)
    mc_seed = MC_RANDOM_SEED_DEFAULT
    if run_monte_carlo:
        mc_trials = ask_int("Monte Carlo trials per sigma", MC_TRIALS_DEFAULT)
        sigma_text = input(
            "Monte Carlo sigma values, comma-separated "
            f"[default = {','.join(str(x) for x in MC_SIGMAS_DEFAULT)}]: "
        )
        mc_sigmas = parse_sigma_list(sigma_text, MC_SIGMAS_DEFAULT)
        mc_seed = ask_int("Monte Carlo random seed", MC_RANDOM_SEED_DEFAULT)

    settings = {
        "R_target": R_target,
        "candidate_r_min": candidate_r_min,
        "candidate_r_max": candidate_r_max,
        "max_burn_candidates": max_burn_candidates,
        "Isp": Isp,
        "t_end": t_end,
        "n_pre_points": n_pre_points,
        "post_burn_time": post_burn_time,
        "n_post_points": n_post_points,
        "R_earth_crash": R_earth_crash,
        "R_moon_crash": R_moon_crash,
        "R_escape": R_escape,
        "max_post_burn_moon_distance": max_post_burn_moon_distance,
        "min_revolutions": min_revolutions,
        "max_orbit_quality": max_orbit_quality,
        "max_radial_variation": max_radial_variation,
    }

    pd.DataFrame([{
        **{f"weight_{k}": v for k, v in weights.items()},
        **settings,
        "x0": x0,
        "y0": y0,
        "spacecraft_mass": spacecraft_mass,
        "vx_min": vx_min,
        "vx_max": vx_max,
        "vy_min": vy_min,
        "vy_max": vy_max,
        "n_vx_coarse": n_vx_coarse,
        "n_vy_coarse": n_vy_coarse,
        "n_vx_fine": n_vx_fine,
        "n_vy_fine": n_vy_fine,
        "n_workers": n_workers,
        "run_monte_carlo": run_monte_carlo,
        "mc_trials_per_sigma": mc_trials,
        "mc_sigmas": ",".join(str(x) for x in mc_sigmas),
        "mc_random_seed": mc_seed,
    }]).to_csv("weighted_run_settings.csv", index=False)

    print()
    print("=" * 90)
    print("Starting coarse scan...")
    print("=" * 90)

    vx_values_coarse = np.linspace(vx_min, vx_max, n_vx_coarse)
    vy_values_coarse = np.linspace(vy_min, vy_max, n_vy_coarse)

    coarse_df, coarse_candidates_df, next_id = scan_velocity_grid(
        x0=x0,
        y0=y0,
        spacecraft_mass=spacecraft_mass,
        vx_values=vx_values_coarse,
        vy_values=vy_values_coarse,
        settings=settings,
        weights=weights,
        start_id=0,
        n_workers=n_workers,
    )

    coarse_df = compute_global_mission_score(coarse_df, weights=weights, k_neighbours=k_neighbours)
    coarse_df.to_csv("weighted_coarse_scan_results.csv", index=False)
    coarse_candidates_df.to_csv("weighted_coarse_burn_candidates.csv", index=False)

    print_outcome_summary(coarse_df)
    coarse_best = select_best_global_trajectory(coarse_df)

    if coarse_best is None:
        print()
        print("No successful capture cases found in coarse scan.")
        print("Suggestions:")
        print("1. Increase candidate_r_max, e.g. 0.22")
        print("2. Increase max_burn_candidates, e.g. 32")
        print("3. Reduce min_revolutions to 2.0")
        print("4. Increase max_orbit_quality to 0.16")
        plot_outcome_map(coarse_df, filename="weighted_coarse_outcome_map.png")
        return

    print()
    print("Best coarse trajectory:")
    print(f"vx0 = {coarse_best['vx0']:.8f}")
    print(f"vy0 = {coarse_best['vy0']:.8f}")
    print(f"mission_score = {coarse_best['mission_score']:.8f}")
    print(f"fuel_fraction = {coarse_best['fuel_fraction']:.8f}")
    print(f"orbit_quality = {coarse_best['orbit_quality']:.8f}")
    print(f"post_revolutions = {coarse_best['post_revolutions']:.8f}")

    print()
    print("=" * 90)
    print("Starting fine scan around the best coarse point...")
    print("=" * 90)

    fine_vx_min = max(vx_min, coarse_best["vx0"] - fine_half_width_vx)
    fine_vx_max = min(vx_max, coarse_best["vx0"] + fine_half_width_vx)
    fine_vy_min = max(vy_min, coarse_best["vy0"] - fine_half_width_vy)
    fine_vy_max = min(vy_max, coarse_best["vy0"] + fine_half_width_vy)

    vx_values_fine = np.linspace(fine_vx_min, fine_vx_max, n_vx_fine)
    vy_values_fine = np.linspace(fine_vy_min, fine_vy_max, n_vy_fine)

    fine_df, fine_candidates_df, _next = scan_velocity_grid(
        x0=x0,
        y0=y0,
        spacecraft_mass=spacecraft_mass,
        vx_values=vx_values_fine,
        vy_values=vy_values_fine,
        settings=settings,
        weights=weights,
        start_id=next_id,
        n_workers=n_workers,
    )

    analysis_cols = [
        "outcome_code", "robustness", "outcome_entropy", "local_capture_count",
        "local_total_count", "k_neighbours", "fuel_norm", "time_norm",
        "quality_norm", "entropy_norm", "mission_score",
    ]

    coarse_raw = coarse_df.drop(columns=[c for c in analysis_cols if c in coarse_df.columns], errors="ignore")
    all_df = pd.concat([coarse_raw, fine_df], ignore_index=True)
    all_df = compute_global_mission_score(all_df, weights=weights, k_neighbours=k_neighbours)

    all_candidates_df = pd.concat([coarse_candidates_df, fine_candidates_df], ignore_index=True)

    all_df.to_csv("weighted_combined_scan_results.csv", index=False)
    all_candidates_df.to_csv("weighted_all_burn_candidates.csv", index=False)
    fine_df.to_csv("weighted_fine_scan_results.csv", index=False)
    fine_candidates_df.to_csv("weighted_fine_burn_candidates.csv", index=False)

    print_outcome_summary(all_df)

    best = select_best_global_trajectory(all_df)
    if best is None:
        print("No final successful capture cases found.")
        return

    best_rerun_row, best_pre_df, best_post_df, best_candidate_df = rerun_best_trajectory(
        best_row=best,
        settings=settings,
        weights=weights,
    )

    for key in [
        "mission_score", "robustness", "outcome_entropy", "fuel_norm", "time_norm",
        "quality_norm", "entropy_norm", "local_capture_count", "local_total_count",
    ]:
        if key in best:
            best_rerun_row[key] = best[key]

    pd.DataFrame([best_rerun_row]).to_csv("weighted_best_trajectory_summary.csv", index=False)
    best_candidate_df.to_csv("weighted_best_trajectory_burn_candidates.csv", index=False)

    if best_pre_df is not None:
        best_pre_df.to_csv("weighted_best_pre_burn_trajectory_full_unburned.csv", index=False)

    if best_post_df is not None:
        best_post_df.to_csv("weighted_best_post_burn_trajectory.csv", index=False)

    print()
    print("=" * 90)
    print("Final strict weighted optimisation result")
    print("=" * 90)
    print()
    print(f"Best vx0 = {best['vx0']:.8f}")
    print(f"Best vy0 = {best['vy0']:.8f}")
    print(f"Mission score = {best['mission_score']:.8f}")
    print()
    print(f"Fuel fraction = {best['fuel_fraction']:.8f}")
    print(f"Transfer time = {best['transfer_time']:.8f}")
    print(f"Orbit quality = {best['orbit_quality']:.8f}")
    print(f"Radial variation = {best['radial_variation']:.8f}")
    print(f"Robustness = {best['robustness']:.8f}")
    print(f"Outcome entropy = {best['outcome_entropy']:.8f}")
    print()
    print("Selected Burn 2:")
    print(f"t_burn2 = {best['t_burn2']:.8f}")
    print(f"x_burn2 = {best['x_burn2']:.8f}")
    print(f"y_burn2 = {best['y_burn2']:.8f}")
    print(f"r_moon_burn2 = {best['r_moon_burn2']:.8f}")
    print(f"burn2_direction = {best['burn2_direction']}")
    print()
    print(f"delta_v_total = {best['delta_v_total_km_s']:.8f} km/s")
    print(f"post_revolutions = {best['post_revolutions']:.8f}")
    print(f"post_min_r_moon = {best['post_min_r_moon']:.8f}")
    print(f"post_max_r_moon = {best['post_max_r_moon']:.8f}")
    print(f"post_mean_r_moon = {best['post_mean_r_moon']:.8f}")

    plot_outcome_map(all_df, best_row=best, filename="weighted_outcome_map.png")

    plot_metric_map(
        all_df, "fuel_fraction", "Fuel fraction for strict true-capture cases", "Fuel fraction",
        "weighted_fuel_map.png", best_row=best, only_capture=True, cmap="viridis",
    )

    plot_metric_map(
        all_df, "robustness", "Local robustness map", "Robustness",
        "weighted_robustness_map.png", best_row=best, only_capture=False, cmap="viridis",
    )

    plot_metric_map(
        all_df, "outcome_entropy", "Local outcome entropy map", "Outcome entropy",
        "weighted_entropy_map.png", best_row=best, only_capture=False, cmap="magma",
    )

    plot_metric_map(
        all_df, "mission_score", "Weighted mission score map, lower is better", "Mission score",
        "weighted_mission_score_map.png", best_row=best, only_capture=True, cmap="viridis_r",
    )

    plot_tradeoff(
        all_df, "fuel_fraction", "robustness", "Fuel fraction", "Robustness",
        "Fuel-robustness trade-off", "weighted_fuel_vs_robustness.png", best_row=best,
    )

    plot_tradeoff(
        all_df, "fuel_fraction", "transfer_time", "Fuel fraction", "Transfer time",
        "Fuel-time trade-off", "weighted_fuel_vs_time.png", best_row=best,
    )

    plot_tradeoff(
        all_df, "fuel_fraction", "orbit_quality", "Fuel fraction", "Orbit quality penalty",
        "Fuel-orbit-quality trade-off", "weighted_fuel_vs_orbit_quality.png", best_row=best,
    )

    plot_best_trajectory(
        pre_df=best_pre_df,
        post_df=best_post_df,
        best_row=best_rerun_row,
        R_target=R_target,
        filename="weighted_best_trajectory.png",
    )

    plot_near_moon(
        post_df=best_post_df,
        best_row=best_rerun_row,
        R_target=R_target,
        filename="weighted_near_moon_orbit.png",
    )

    export_visualisation_csv(
        pre_df=best_pre_df,
        post_df=best_post_df,
        best_row=best_rerun_row,
        R_target=R_target,
        filename="weighted_visualisation_best_trajectory.csv",
    )

    if run_monte_carlo:
        mc_df = run_monte_carlo_perturbation_validation(
            best_row=best,
            settings=settings,
            weights=weights,
            x0=x0,
            y0=y0,
            spacecraft_mass=spacecraft_mass,
            sigmas=mc_sigmas,
            n_trials=mc_trials,
            random_seed=mc_seed,
        )
        mc_summary_df = summarise_monte_carlo_results(mc_df)
        plot_monte_carlo_success_rate(mc_summary_df)

    print()
    print("Saved main output files:")
    print("1. weighted_run_settings.csv")
    print("2. weighted_combined_scan_results.csv")
    print("3. weighted_all_burn_candidates.csv")
    print("4. weighted_best_trajectory_summary.csv")
    print("5. weighted_best_trajectory_burn_candidates.csv")
    print("6. weighted_best_pre_burn_trajectory_full_unburned.csv")
    print("7. weighted_best_post_burn_trajectory.csv")
    print("8. weighted_visualisation_best_trajectory.csv")
    print("9. weighted_best_trajectory.png")
    print("10. weighted_near_moon_orbit.png")
    print("11. weighted_outcome_map.png")
    print("12. weighted_fuel_map.png")
    print("13. weighted_robustness_map.png")
    print("14. weighted_entropy_map.png")
    print("15. weighted_mission_score_map.png")
    if run_monte_carlo:
        print("16. weighted_monte_carlo_perturbation_results.csv")
        print("17. weighted_monte_carlo_summary.csv")
        print("18. weighted_monte_carlo_success_rate.png")
    print()
    print("Important interpretation:")
    print("The plotted/exported mission trajectory is truncated at Burn 2.")
    print("The full unburned pre-burn trajectory is saved only for diagnostics.")
    print("A trajectory is accepted only if the post-burn segment genuinely revolves around the Moon.")


if __name__ == "__main__":
    main()
