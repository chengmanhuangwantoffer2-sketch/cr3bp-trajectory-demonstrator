"""
Offline CSV generator for the Earth-Moon CR3BP weighted Burn-2 optimiser.

Purpose
-------
Run the heavy Theory Team optimiser locally, save all important CSV outputs,
and let the Streamlit website only read/display those CSV files.

Place this file in the same folder as final.py, then run for example:

    python run_full_theory_to_csv_interactive.py --profile full --workers 4 --output-dir sample_outputs/full_theory --zip

To choose weights interactively before running:

    python run_full_theory_to_csv_interactive.py --profile full --workers 4 --interactive-weights --zip

Or set weights directly from the command line:

    python run_full_theory_to_csv_interactive.py --profile full --weight-fuel 10 --weight-time 2 --weight-quality 5 --weight-robustness 5 --weight-entropy 4 --zip

For a quick test:

    python run_full_theory_to_csv_interactive.py --profile fast --workers 1 --output-dir sample_outputs/full_theory --zip

Outputs
-------
The script writes CSVs such as:
    weighted_run_settings.csv
    weighted_combined_scan_results.csv
    weighted_all_burn_candidates.csv
    weighted_best_trajectory_summary.csv
    weighted_best_trajectory_burn_candidates.csv
    weighted_best_pre_burn_trajectory_full_unburned.csv
    weighted_best_post_burn_trajectory.csv
    weighted_visualisation_best_trajectory.csv

If --zip is passed, it also creates full_theory_results.zip in the output folder.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

try:
    import final as theory
except Exception as exc:  # pragma: no cover
    raise SystemExit(
        "Cannot import final.py. Put run_full_theory_to_csv.py in the same folder as final.py.\n"
        f"Original error: {exc}"
    )


ANALYSIS_COLS = [
    "outcome_code",
    "robustness",
    "outcome_entropy",
    "local_capture_count",
    "local_total_count",
    "k_neighbours",
    "fuel_norm",
    "time_norm",
    "quality_norm",
    "entropy_norm",
    "mission_score",
]


WEIGHT_PRESETS = {
    "balanced": {"fuel": 6.0, "time": 3.0, "quality": 7.0, "robustness": 6.0, "entropy": 5.0},
    "fuel_saving": {"fuel": 10.0, "time": 2.0, "quality": 5.0, "robustness": 5.0, "entropy": 4.0},
    "fast_transfer": {"fuel": 3.0, "time": 10.0, "quality": 5.0, "robustness": 3.0, "entropy": 3.0},
    "robust_capture": {"fuel": 4.0, "time": 2.0, "quality": 8.0, "robustness": 10.0, "entropy": 8.0},
    "orbit_quality": {"fuel": 3.0, "time": 2.0, "quality": 10.0, "robustness": 6.0, "entropy": 5.0},
}


def ask_float(label: str, current: float) -> float:
    """Ask for a float in terminal. Press Enter to keep current value."""
    text = input(f"{label} [current = {current}]: ").strip()
    if text == "":
        return float(current)
    return float(text)


def apply_weight_preset_and_optional_prompt(args: argparse.Namespace) -> argparse.Namespace:
    """Apply weight preset, command-line overrides, then optional terminal editing."""
    preset_values = WEIGHT_PRESETS[args.weight_preset].copy()

    # Command-line values override the selected preset only when explicitly provided.
    explicit = {
        "fuel": args.weight_fuel,
        "time": args.weight_time,
        "quality": args.weight_quality,
        "robustness": args.weight_robustness,
        "entropy": args.weight_entropy,
    }
    for key, value in explicit.items():
        if value is not None:
            preset_values[key] = float(value)

    if args.interactive_weights:
        print("\nInteractive weight setup")
        print("Press Enter to keep the current value. Use values from 0 to 10; they will be normalised automatically.\n")
        preset_values["fuel"] = ask_float("Importance of saving fuel", preset_values["fuel"])
        preset_values["time"] = ask_float("Importance of short transfer time", preset_values["time"])
        preset_values["quality"] = ask_float("Importance of post-burn orbit quality", preset_values["quality"])
        preset_values["robustness"] = ask_float("Importance of robustness", preset_values["robustness"])
        preset_values["entropy"] = ask_float("Importance of avoiding chaotic boundaries", preset_values["entropy"])

    args.weight_fuel = float(preset_values["fuel"])
    args.weight_time = float(preset_values["time"])
    args.weight_quality = float(preset_values["quality"])
    args.weight_robustness = float(preset_values["robustness"])
    args.weight_entropy = float(preset_values["entropy"])
    return args


def profile_defaults(profile: str) -> Dict[str, Any]:
    """Return scan sizes for fast testing, balanced runs, or full theory settings."""
    if profile == "fast":
        return dict(
            n_vx_coarse=11,
            n_vy_coarse=11,
            n_vx_fine=15,
            n_vy_fine=15,
            n_pre_points=900,
            n_post_points=700,
            max_burn_candidates=10,
            k_neighbours=15,
        )
    if profile == "balanced":
        return dict(
            n_vx_coarse=21,
            n_vy_coarse=21,
            n_vx_fine=31,
            n_vy_fine=31,
            n_pre_points=1600,
            n_post_points=1100,
            max_burn_candidates=16,
            k_neighbours=25,
        )
    if profile == "full":
        return dict(
            n_vx_coarse=theory.N_VX_COARSE_DEFAULT,
            n_vy_coarse=theory.N_VY_COARSE_DEFAULT,
            n_vx_fine=theory.N_VX_FINE_DEFAULT,
            n_vy_fine=theory.N_VY_FINE_DEFAULT,
            n_pre_points=theory.N_PRE_POINTS_DEFAULT,
            n_post_points=theory.N_POST_POINTS_DEFAULT,
            max_burn_candidates=theory.MAX_BURN_CANDIDATES_DEFAULT,
            k_neighbours=theory.K_NEIGHBOURS_DEFAULT,
        )
    raise ValueError(f"Unknown profile: {profile}")


def build_settings(args: argparse.Namespace, defaults: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "R_target": args.R_target,
        "candidate_r_min": args.candidate_r_min,
        "candidate_r_max": args.candidate_r_max,
        "max_burn_candidates": int(args.max_burn_candidates or defaults["max_burn_candidates"]),
        "Isp": args.Isp,
        "t_end": args.t_end,
        "n_pre_points": int(args.n_pre_points or defaults["n_pre_points"]),
        "post_burn_time": args.post_burn_time,
        "n_post_points": int(args.n_post_points or defaults["n_post_points"]),
        "R_earth_crash": args.R_earth_crash,
        "R_moon_crash": args.R_moon_crash,
        "R_escape": args.R_escape,
        "max_post_burn_moon_distance": args.max_post_burn_moon_distance,
        "min_revolutions": args.min_revolutions,
        "max_orbit_quality": args.max_orbit_quality,
        "max_radial_variation": args.max_radial_variation,
    }


def safe_row(row: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in row.items():
        if isinstance(value, np.integer):
            out[key] = int(value)
        elif isinstance(value, np.floating):
            out[key] = float(value)
        elif isinstance(value, np.bool_):
            out[key] = bool(value)
        else:
            out[key] = value
    return out


def write_csv(df: pd.DataFrame | None, path: Path) -> None:
    if df is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved: {path}")


def create_results_zip(output_dir: Path, zip_name: str = "full_theory_results.zip") -> Path:
    csv_files = sorted(output_dir.glob("weighted_*.csv"))
    if not csv_files:
        raise RuntimeError(f"No weighted_*.csv files found in {output_dir}")
    zip_path = output_dir / zip_name
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file in csv_files:
            zf.write(file, arcname=file.name)
    print(f"Saved ZIP: {zip_path}")
    return zip_path


def run_optimisation(args: argparse.Namespace) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    defaults = profile_defaults(args.profile)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_weights = {
        "fuel": args.weight_fuel,
        "time": args.weight_time,
        "quality": args.weight_quality,
        "robustness": args.weight_robustness,
        "entropy": args.weight_entropy,
    }
    weights = theory.normalise_user_weights(raw_weights)
    settings = build_settings(args, defaults)

    n_vx_coarse = int(args.n_vx_coarse or defaults["n_vx_coarse"])
    n_vy_coarse = int(args.n_vy_coarse or defaults["n_vy_coarse"])
    n_vx_fine = int(args.n_vx_fine or defaults["n_vx_fine"])
    n_vy_fine = int(args.n_vy_fine or defaults["n_vy_fine"])
    k_neighbours = int(args.k_neighbours or defaults["k_neighbours"])

    n_cases = n_vx_coarse * n_vy_coarse + n_vx_fine * n_vy_fine
    print("=" * 90)
    print("Offline weighted CR3BP optimiser run")
    print("=" * 90)
    print(f"Profile: {args.profile}")
    print(f"Weight preset: {args.weight_preset}")
    print(f"Output folder: {output_dir}")
    print(f"Grid cases: coarse {n_vx_coarse} x {n_vy_coarse}, fine {n_vx_fine} x {n_vy_fine}, total approx {n_cases}")
    print(f"Workers: {args.workers}")
    print("Normalised weights:")
    for key, value in weights.items():
        print(f"  {key:12s}: {value:.6f}")

    run_settings = {
        "profile": args.profile,
        "weight_preset": args.weight_preset,
        "created_unix_time": time.time(),
        "raw_weight_fuel": args.weight_fuel,
        "raw_weight_time": args.weight_time,
        "raw_weight_quality": args.weight_quality,
        "raw_weight_robustness": args.weight_robustness,
        "raw_weight_entropy": args.weight_entropy,
        "x0": args.x0,
        "y0": args.y0,
        "spacecraft_mass": args.spacecraft_mass,
        "vx_min": args.vx_min,
        "vx_max": args.vx_max,
        "vy_min": args.vy_min,
        "vy_max": args.vy_max,
        "n_vx_coarse": n_vx_coarse,
        "n_vy_coarse": n_vy_coarse,
        "n_vx_fine": n_vx_fine,
        "n_vy_fine": n_vy_fine,
        "fine_half_width_vx": args.fine_half_width_vx,
        "fine_half_width_vy": args.fine_half_width_vy,
        "k_neighbours": k_neighbours,
        "workers": args.workers,
        **{f"weight_{k}": v for k, v in weights.items()},
        **settings,
    }
    write_csv(pd.DataFrame([run_settings]), output_dir / "weighted_run_settings.csv")
    (output_dir / "weighted_run_settings.json").write_text(json.dumps(run_settings, indent=2), encoding="utf-8")

    print("\nStarting coarse scan...")
    vx_values_coarse = np.linspace(args.vx_min, args.vx_max, n_vx_coarse)
    vy_values_coarse = np.linspace(args.vy_min, args.vy_max, n_vy_coarse)
    coarse_df, coarse_candidates_df, next_id = theory.scan_velocity_grid(
        x0=args.x0,
        y0=args.y0,
        spacecraft_mass=args.spacecraft_mass,
        vx_values=vx_values_coarse,
        vy_values=vy_values_coarse,
        settings=settings,
        weights=weights,
        start_id=0,
        n_workers=args.workers,
    )
    coarse_df = theory.compute_global_mission_score(coarse_df, weights=weights, k_neighbours=k_neighbours)
    write_csv(coarse_df, output_dir / "weighted_coarse_scan_results.csv")
    write_csv(coarse_candidates_df, output_dir / "weighted_coarse_burn_candidates.csv")

    coarse_best = theory.select_best_global_trajectory(coarse_df)
    if coarse_best is None:
        raise RuntimeError(
            "No successful strict lunar-capture case found in the coarse scan. "
            "Try --profile balanced/full, larger --candidate-r-max, lower --min-revolutions, or larger scan ranges."
        )

    print("\nBest coarse trajectory:")
    print(f"  vx0 = {coarse_best['vx0']:.8f}")
    print(f"  vy0 = {coarse_best['vy0']:.8f}")
    print(f"  mission_score = {coarse_best['mission_score']:.8f}")

    print("\nStarting fine scan around the best coarse point...")
    fine_vx_min = max(args.vx_min, float(coarse_best["vx0"]) - args.fine_half_width_vx)
    fine_vx_max = min(args.vx_max, float(coarse_best["vx0"]) + args.fine_half_width_vx)
    fine_vy_min = max(args.vy_min, float(coarse_best["vy0"]) - args.fine_half_width_vy)
    fine_vy_max = min(args.vy_max, float(coarse_best["vy0"]) + args.fine_half_width_vy)
    vx_values_fine = np.linspace(fine_vx_min, fine_vx_max, n_vx_fine)
    vy_values_fine = np.linspace(fine_vy_min, fine_vy_max, n_vy_fine)

    fine_df, fine_candidates_df, _ = theory.scan_velocity_grid(
        x0=args.x0,
        y0=args.y0,
        spacecraft_mass=args.spacecraft_mass,
        vx_values=vx_values_fine,
        vy_values=vy_values_fine,
        settings=settings,
        weights=weights,
        start_id=next_id,
        n_workers=args.workers,
    )

    coarse_raw = coarse_df.drop(columns=[c for c in ANALYSIS_COLS if c in coarse_df.columns], errors="ignore")
    all_df = pd.concat([coarse_raw, fine_df], ignore_index=True)
    all_df = theory.compute_global_mission_score(all_df, weights=weights, k_neighbours=k_neighbours)
    all_candidates_df = pd.concat([coarse_candidates_df, fine_candidates_df], ignore_index=True)

    write_csv(fine_df, output_dir / "weighted_fine_scan_results.csv")
    write_csv(fine_candidates_df, output_dir / "weighted_fine_burn_candidates.csv")
    write_csv(all_df, output_dir / "weighted_combined_scan_results.csv")
    write_csv(all_candidates_df, output_dir / "weighted_all_burn_candidates.csv")

    best = theory.select_best_global_trajectory(all_df)
    if best is None:
        raise RuntimeError("No final successful capture case found after combined scoring.")

    print("\nRerunning selected best trajectory to export full time series...")
    best_rerun_row, best_pre_df, best_post_df, best_candidate_df = theory.rerun_best_trajectory(
        best_row=best,
        settings=settings,
        weights=weights,
    )
    for key in [
        "mission_score",
        "robustness",
        "outcome_entropy",
        "fuel_norm",
        "time_norm",
        "quality_norm",
        "entropy_norm",
        "local_capture_count",
        "local_total_count",
    ]:
        if key in best:
            best_rerun_row[key] = best[key]
    best_rerun_row = safe_row(best_rerun_row)

    write_csv(pd.DataFrame([best_rerun_row]), output_dir / "weighted_best_trajectory_summary.csv")
    write_csv(best_candidate_df, output_dir / "weighted_best_trajectory_burn_candidates.csv")
    write_csv(best_pre_df, output_dir / "weighted_best_pre_burn_trajectory_full_unburned.csv")
    write_csv(best_post_df, output_dir / "weighted_best_post_burn_trajectory.csv")

    # Use Theory Team's export function so the CSV columns remain consistent with final.py.
    theory.export_visualisation_csv(
        pre_df=best_pre_df,
        post_df=best_post_df,
        best_row=best_rerun_row,
        R_target=settings["R_target"],
        filename=str(output_dir / "weighted_visualisation_best_trajectory.csv"),
    )

    if args.run_monte_carlo:
        print("\nRunning Monte Carlo perturbation validation...")
        old_cwd = Path.cwd()
        try:
            os.chdir(output_dir)
            sigmas = [float(x.strip()) for x in args.mc_sigmas.split(",") if x.strip()]
            mc_df = theory.run_monte_carlo_perturbation_validation(
                best_row=best,
                settings=settings,
                weights=weights,
                x0=args.x0,
                y0=args.y0,
                spacecraft_mass=args.spacecraft_mass,
                sigmas=sigmas,
                n_trials=args.mc_trials,
                random_seed=args.mc_seed,
            )
            theory.summarise_monte_carlo_results(mc_df)
        finally:
            os.chdir(old_cwd)

    print("\n" + "=" * 90)
    print("Final selected mission")
    print("=" * 90)
    for key in [
        "vx0",
        "vy0",
        "mission_score",
        "fuel_fraction",
        "transfer_time",
        "orbit_quality",
        "robustness",
        "outcome_entropy",
        "t_burn2",
        "r_moon_burn2",
        "delta_v_total_km_s",
        "post_revolutions",
    ]:
        print(f"{key:24s}: {best_rerun_row.get(key)}")

    return best_rerun_row, all_df, all_candidates_df, best_candidate_df


def parse_args() -> argparse.Namespace:
    defaults = profile_defaults("full")
    parser = argparse.ArgumentParser(description="Run weighted CR3BP optimiser offline and export CSVs for display-only website.")
    parser.add_argument("--profile", choices=["fast", "balanced", "full"], default="full", help="Scan-size preset. Use fast first to test.")
    parser.add_argument("--output-dir", default="sample_outputs/full_theory", help="Folder where CSV outputs will be saved.")
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 2)), help="Parallel workers. Use 1 if multiprocessing causes issues.")
    parser.add_argument("--zip", action="store_true", help="Create full_theory_results.zip after CSV export.")
    parser.add_argument(
        "--weight-preset",
        choices=list(WEIGHT_PRESETS.keys()),
        default="balanced",
        help="Starting weight preset. Individual --weight-* values override this preset.",
    )
    parser.add_argument(
        "--interactive-weights",
        action="store_true",
        help="Ask for fuel/time/quality/robustness/entropy weights in the terminal before running.",
    )

    parser.add_argument("--x0", type=float, default=theory.X0_DEFAULT)
    parser.add_argument("--y0", type=float, default=theory.Y0_DEFAULT)
    parser.add_argument("--spacecraft-mass", type=float, default=theory.SPACECRAFT_MASS_DEFAULT)

    parser.add_argument("--weight-fuel", type=float, default=None, help="Fuel importance from 0 to 10. Overrides --weight-preset.")
    parser.add_argument("--weight-time", type=float, default=None, help="Transfer-time importance from 0 to 10. Overrides --weight-preset.")
    parser.add_argument("--weight-quality", type=float, default=None, help="Orbit-quality importance from 0 to 10. Overrides --weight-preset.")
    parser.add_argument("--weight-robustness", type=float, default=None, help="Robustness importance from 0 to 10. Overrides --weight-preset.")
    parser.add_argument("--weight-entropy", type=float, default=None, help="Outcome-entropy/chaotic-boundary importance from 0 to 10. Overrides --weight-preset.")

    parser.add_argument("--R-target", dest="R_target", type=float, default=theory.R_TARGET_DEFAULT)
    parser.add_argument("--candidate-r-min", type=float, default=theory.CANDIDATE_R_MIN_DEFAULT)
    parser.add_argument("--candidate-r-max", type=float, default=theory.CANDIDATE_R_MAX_DEFAULT)
    parser.add_argument("--max-burn-candidates", type=int, default=None)
    parser.add_argument("--Isp", type=float, default=theory.ISP_DEFAULT)

    parser.add_argument("--t-end", type=float, default=theory.T_END_DEFAULT)
    parser.add_argument("--n-pre-points", type=int, default=None)
    parser.add_argument("--post-burn-time", type=float, default=theory.POST_BURN_TIME_DEFAULT)
    parser.add_argument("--n-post-points", type=int, default=None)

    parser.add_argument("--R-earth-crash", dest="R_earth_crash", type=float, default=theory.R_EARTH_CRASH_DEFAULT)
    parser.add_argument("--R-moon-crash", dest="R_moon_crash", type=float, default=theory.R_MOON_CRASH_DEFAULT)
    parser.add_argument("--R-escape", dest="R_escape", type=float, default=theory.R_ESCAPE_DEFAULT)
    parser.add_argument("--max-post-burn-moon-distance", type=float, default=theory.MAX_POST_BURN_MOON_DISTANCE_DEFAULT)
    parser.add_argument("--min-revolutions", type=float, default=theory.MIN_REVOLUTIONS_AROUND_MOON_DEFAULT)
    parser.add_argument("--max-orbit-quality", type=float, default=theory.MAX_ORBIT_QUALITY_DEFAULT)
    parser.add_argument("--max-radial-variation", type=float, default=theory.MAX_RADIAL_VARIATION_DEFAULT)

    parser.add_argument("--vx-min", type=float, default=theory.VX_MIN_DEFAULT)
    parser.add_argument("--vx-max", type=float, default=theory.VX_MAX_DEFAULT)
    parser.add_argument("--vy-min", type=float, default=theory.VY_MIN_DEFAULT)
    parser.add_argument("--vy-max", type=float, default=theory.VY_MAX_DEFAULT)
    parser.add_argument("--n-vx-coarse", type=int, default=None)
    parser.add_argument("--n-vy-coarse", type=int, default=None)
    parser.add_argument("--n-vx-fine", type=int, default=None)
    parser.add_argument("--n-vy-fine", type=int, default=None)
    parser.add_argument("--fine-half-width-vx", type=float, default=theory.FINE_HALF_WIDTH_VX_DEFAULT)
    parser.add_argument("--fine-half-width-vy", type=float, default=theory.FINE_HALF_WIDTH_VY_DEFAULT)
    parser.add_argument("--k-neighbours", type=int, default=None)

    parser.add_argument("--run-monte-carlo", action="store_true")
    parser.add_argument("--mc-trials", type=int, default=theory.MC_TRIALS_DEFAULT)
    parser.add_argument("--mc-sigmas", default=",".join(str(x) for x in theory.MC_SIGMAS_DEFAULT))
    parser.add_argument("--mc-seed", type=int, default=theory.MC_RANDOM_SEED_DEFAULT)
    args = parser.parse_args()
    return apply_weight_preset_and_optional_prompt(args)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    run_optimisation(args)
    if args.zip:
        create_results_zip(output_dir)
    print("\nDone. Open the display website and select this folder or upload the ZIP.")


if __name__ == "__main__":
    main()
