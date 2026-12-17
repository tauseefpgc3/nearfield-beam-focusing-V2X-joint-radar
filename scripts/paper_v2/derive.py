"""Phase 5: derived quantities and design constants for main_rev.tex.

    python scripts/paper_v2/derive.py     # writes results/paper_v2/derived.json

derived:  computed here from banked JSONs only (formula stated next to each block); no new experiment.
design:   constants of the frozen design that no result file stores. Each carries the exact snippet of
          docs/decisions.md that fixes it; the script stops if a snippet is not found in the log.
"""
import json, os
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
L = lambda p: json.load(open(os.path.join(ROOT, p)))
LOG = open(os.path.join(ROOT, "docs", "decisions.md"), encoding="utf8").read()
flat = " ".join(LOG.split())

S = L("results/phase3c/setup_params.json"); E = L("results/phase2/feasibility/e23_sweep.json"); A4 = L("results/verify4/a4.json")["e2_euclidean"]
B6 = L("results/phase3d/b6_diagnostic.json"); T4 = L("results/phase3d/b4_timing.json"); B = L("results/phase3b/results_b.json"); M3 = L("results/phase3e/motion_v2.json")
D = {}
for f in ("60", "140"):
    q = S["frequencies"][f]; lam = q["wavelength_mm"] / 1e3; ap = q["aperture_m"]
    D[f"spacing_mm_{f}"] = q["wavelength_mm"] / 2                     # half wavelength
    D[f"reactive_m_{f}"] = 0.62 * np.sqrt(ap ** 3 / lam)              # 0.62 sqrt(D^3 / lambda)
# position error at which the local sweep reaches a 1 dB mean loss (log-linear interpolation, as fig_required_accuracy)
sig = ["sigma0.02", "sigma0.05", "sigma0.1", "sigma0.2", "sigma0.5", "sigma1"]
for nm, x in (("euclid", [A4[s]["euclid_median_m"] for s in sig]), ("sigma", [A4[s]["sigma_per_axis_m"] for s in sig])):
    for f in ("60", "140"):
        for M in ("8", "16", "32", "64"):
            y = [E["freqs"][f][s][M]["test_mean"] for s in sig]; k = next(i for i, v in enumerate(y) if v >= 1.0)
            D[f"req_{nm}_m_{f}_{M}"] = float(10 ** np.interp(1.0, [y[k - 1], y[k]], np.log10([x[k - 1], x[k]])))
for M in (8, 16, 32, 64): D[f"sweep_ratio_{M}"] = S["codebook"]["sweep_reference_beams"] / M
D["codeword_unseen_test_share"] = 1 - B6["test"]["share_codeword_seen_in_train"]
D["ensemble_processing_ratio"] = T4["processing_ms"]["radar_ensemble3"] / T4["processing_ms"]["radar_net"]
# geometry of the lowest LiDAR beam (25 deg below horizontal, sensor at 2 m): first distance at which a height is lit
el = np.deg2rad(-S["lidar"]["elevation_min_deg"]); hs = S["lidar"]["sensor_height_m"]
for nm, h in (("ground", 0.0), ("body_top", 1.0), ("roof", 1.5)): D[f"lidar_first_visible_{nm}_m"] = (hs - h) / np.tan(el)
D["net_minus_sweep_varied_140_64"] = {v: M3["tables"][f"varied|lidar_net|comp|140|64|{v}|all"]["mean"] - M3["sweep263_ci"][f"140|{v}|all"]["mean"] for v in ("0", "10", "20")}
D["fused_minus_lidar_60_8"] = B["tables"]["fused_net|60|8|all"]["mean"] - B["tables"]["lidar_net|60|8|all"]["mean"]
D["displacement_at_20mps_meandelay_m"] = 20 * M3["tau_ms"]["lidar_net"]["mean"] / 1e3
D["channel_oversampling"] = S["codebook"]["angles"] / S["array"]["elements"]

C2 = L("results/phase3c/c2.json")
for k in C2: D[f"learned_{k}"] = int(sum(bool(x["learned"]) for x in C2[k]["learning_check"])); D[f"runs_{k}"] = len(C2[k]["learning_check"])
D["params_m_lidar_net"] = L("results/phase3b/cost.json")["lidar_net"]["parameters"] / 1e6

C = {}
def c(name, value, snippet):
    if " ".join(snippet.split()) not in flat: raise SystemExit(f"snippet for {name} not in docs/decisions.md: {snippet}")
    C[name] = dict(value=value, source="docs/decisions.md", snippet=snippet)
c("split_sectors", 15, "15 azimuth sectors of 8°"); c("sector_deg", 8, "15 azimuth sectors of 8°"); c("split_bands", 4, "× 4 distance bands")
c("split_blocks", 60, "= 60 contiguous blocks"); c("guard_m", 0.5, "users within 0.5 m (horizontal) of any test user are dropped")
c("refl_range_max_m", 25, "horizontal range U[1, 25] m"); c("refl_height_min_m", 0.5, "height U[0.5, 3.0] m"); c("refl_height_max_m", 3.0, "height U[0.5, 3.0] m")
c("refl_att_min_db", 10, "10^(−U[10,20]/20)"); c("refl_att_max_db", 20, "10^(−U[10,20]/20)"); c("ring_beta", 1.2, "β_Δ = 1.2")
c("radar_bw_ghz", 1.5, "bandwidth 1.5 GHz"); c("radar_rmax_m", 25.6, "0–25.6 m"); c("radar_height_m", 1.2, "(0, **+0.50 m**, **1.20 m**)")
c("radar_lateral_m", 0.5, "(0, **+0.50 m**, **1.20 m**)"); c("radar_angle_max_deg", 75, "−75° … +75°"); c("radar_angle_step_deg", 1.5, "step 1.5°")
c("clutter_static", 6, "6 of the 12 clutter reflectors are static"); c("clutter_amp", 0.25, "amplitude 0.25·U[0.3, 1.0]")
c("radar_tx", 3, "3TX×4RX"); c("radar_rx", 4, "3TX×4RX")
c("lidar_hz", 10, "1800 azimuths per revolution, 10 Hz"); c("lidar_bg", 600, "600 clutter points uniform"); c("cabin_len_m", 2.4, "cabin 2.4 m × 1.6 m")
c("cabin_w_m", 1.6, "cabin 2.4 m × 1.6 m"); c("body_top_m", 1.0, "z 0 – 1.0 m"); c("roof_m", 1.5, "z 1.0 – 1.5 m"); c("cabin_rear_m", 0.4, "centred 0.4 m behind the body centre")
c("var_len_min", 3.8, "length L ~ U(3.8, 5.0) m"); c("var_len_max", 5.0, "length L ~ U(3.8, 5.0) m"); c("var_w_min", 1.65, "width W ~ U(1.65, 1.95) m")
c("var_w_max", 1.95, "width W ~ U(1.65, 1.95) m"); c("var_h_min", 1.35, "roof height H ~ U(1.35, 1.50) m"); c("var_h_max", 1.50, "roof height H ~ U(1.35, 1.50) m")
c("var_ant_min", 0.20, "ξ_a ~ U(−0.34 L, −0.20 L)"); c("var_ant_max", 0.34, "ξ_a ~ U(−0.34 L, −0.20 L)")
c("target_sigma_m", 0.2, "Gaussian target (sigma = 0.2 m)"); c("decode_cells", 5, "5 × 5 cells around the arg-max"); c("unet_levels", 4, "4 levels, widths 32/64/128/256")
c("unet_w", [32, 64, 128, 256], "4 levels, widths 32/64/128/256"); c("geo_cell_m", 0.2, "0.2 m occupancy grid"); c("geo_zmin", 0.15, "z ∈ [0.15, 1.7] m"); c("geo_zmax", 1.7, "z ∈ [0.15, 1.7] m")
c("geo_diag_m", 6, "diagonal ≤ 6 m"); c("geo_minpts", 20, "≥ 20 points"); c("bootstrap_n", 10000, "10,000 resamples"); c("scs_khz", 120, "120 kHz SCS = 8.92 µs")
c("frame_gap_s", 0.1, "An earlier frame at t0 − 0.1 s"); c("lanes", 4, "4 lanes, 2 per direction"); c("ko_max", 5, "Loss by number of other vehicles (0–5)")
c("link_m", 0.8, "at 0.8 m linking distance"); c("clu_minpts", 10, "at least 10 points"); c("gate_add_m", 0.5, "within 3σ + 0.5 m"); c("park_p", 0.15, "parked with probability 0.15")
c("dv_mps", 3, "v + U[−3, 3]"); c("sc_visible_pts", 3, "3 non-ground points within 2 m"); c("visible_radius_m", 2, "3 non-ground points within 2 m"); c("ens_members", 3, "Six disjoint triples of radar seeds")
c("ens_count", 6, "Six disjoint triples of radar seeds"); c("a3_lag", 1, "best lag within ±1"); c("a3_sd", 10, "circular SD < 10°"); c("learn_frac", 0.95, "< 0.95 × prior"); c("ds_beams", 64, "64-beam codebook")
c("mix_van", 20, "car 70%, van / SUV 20%, truck / bus 10%"); c("mix_truck", 10, "car 70%, van / SUV 20%, truck / bus 10%"); c("lane_m", 3.5, "| Lane width | 3.5 m |"); c("cls_seeds", 5, "Then seeds 11–55 (5 seeds)"); c("mix_car", 70, "car 70%, van / SUV 20%, truck / bus 10%"); c("s36_pairs", 256, "over 256 pairs")
os.makedirs(os.path.join(ROOT, "results", "paper_v2"), exist_ok=True)
json.dump(dict(derived=D, design=C), open(os.path.join(ROOT, "results", "paper_v2", "derived.json"), "w", encoding="utf8"), indent=1, ensure_ascii=False)
print(json.dumps(D, indent=0)[:2600]); print(len(C), "design constants")
