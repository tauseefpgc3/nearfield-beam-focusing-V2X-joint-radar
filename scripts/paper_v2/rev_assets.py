"""Phase 5: macros and page-sized tables for main_rev.tex. Called by build_assets.main(); every number goes
through the same registry (R), so trace_check.py re-derives it from the banked JSONs.

Macro groups: design and setup constants, static results, motion, traffic, real data.
Tables (prefix tabr_): requirement, subsets, motion, multicar, realcmp, cost.
"""
FR, MS = (60, 140), (8, 16, 32, 64)
W = {8: "Eight", 16: "Sixteen", 32: "ThirtyTwo", 64: "SixtyFour", 60: "Sixty", 140: "OneForty", 0: "Zero", 5: "Five", 10: "Ten", 20: "Twenty"}
T = "canonical_macros_v2.tex"


def macro_list(R):
    """-> list of (name, text)."""
    L = []
    def v(name, k, path, fmt="{:.2f}", scale=1.0): L.append((name, R.v(T, k, path, fmt, scale=scale)))
    def key(name, k, path, text): L.append((name, R.key(T, k, path, text)))
    def ci(name, k, path, fmt="{:.2f}", scale=1.0, lo="lo", hi="hi", sign=False):
        """Name -> 'mean', NameCI -> '[lo, hi]'."""
        m = R.v(T, k, path + ["mean"], fmt, scale=scale); a = R.v(T, k, path + [lo], fmt, scale=scale); b = R.v(T, k, path + [hi], fmt, scale=scale)
        g = lambda s: "$" + ("+" if sign and not s.startswith("-") and float(s) != 0 else "") + s + "$"
        L.append((name, g(m) if sign or m.startswith("-") else m)); L.append((name + "CI", "[" + g(a) + ", " + g(b) + "]" if sign or a.startswith("-") else "[" + a + ", " + b + "]"))
    des = lambda name, c, fmt="{:g}": v(name, "der", ["design", c, "value"], fmt)
    der = lambda name, c, fmt="{:.2f}", scale=1.0: v(name, "der", ["derived", c], fmt, scale)

    # ---- setup
    S = "setup"
    for nm, p, f in (("NElem", ["array", "elements"], "{:.0f}"), ("NAng", ["codebook", "angles"], "{:.0f}"), ("NRing", ["codebook", "rings"], "{:.0f}"),
                     ("NCode", ["codebook", "size"], "{:.0f}"), ("NSweep", ["codebook", "sweep_reference_beams"], "{:.0f}"), ("HArr", ["array", "height_m"], "{:g}"),
                     ("HAnt", ["users", "antenna_height_m"], "{:g}"), ("DMin", ["users", "distance_min_m"], "{:g}"), ("DMax", ["users", "distance_max_m"], "{:g}"),
                     ("AngMax", ["users", "angle_max_deg"], "{:g}"), ("NUsers", ["users", "total"], "{:.0f}"), ("ReflMin", ["users", "reflections_min"], "{:.0f}"),
                     ("ReflMax", ["users", "reflections_max"], "{:.0f}"), ("NTrain", ["users", "split", "train"], "{:.0f}"), ("NVal", ["users", "split", "val"], "{:.0f}"),
                     ("NTest", ["users", "split", "test"], "{:.0f}"), ("NGuard", ["users", "guard_dropped"], "{:.0f}"),
                     ("LidCh", ["lidar", "channels"], "{:.0f}"), ("LidElMin", ["lidar", "elevation_min_deg"], "{:g}"), ("LidElMax", ["lidar", "elevation_max_deg"], "{:g}"),
                     ("LidAz", ["lidar", "azimuth_step_deg"], "{:g}"), ("BevCell", ["lidar", "bev_cell_m"], "{:g}"), ("BevNx", ["lidar", "bev_cells_x"], "{:.0f}"),
                     ("BevNy", ["lidar", "bev_cells_y"], "{:.0f}"), ("CarL", ["lidar", "body_length_m"], "{:g}"), ("CarW", ["lidar", "body_width_m"], "{:g}"),
                     ("AntOff", ["lidar", "antenna_offset_m"], "{:g}"), ("RadGHz", ["radar", "carrier_ghz"], "{:g}"), ("RadVirt", ["radar", "virtual_elements"], "{:.0f}"),
                     ("RadChirps", ["radar", "chirps"], "{:.0f}"), ("RadSamp", ["radar", "samples"], "{:.0f}"), ("RadBins", ["radar", "angle_bins"], "{:.0f}"),
                     ("RadScat", ["radar", "vehicle_scatterers"], "{:.0f}"), ("RadClut", ["radar", "clutter"], "{:.0f}"), ("RadSNR", ["radar", "snr_db", 0], "{:g}"),
                     ("RadSNRMid", ["radar", "snr_db", 1], "{:g}"), ("RadSNRLow", ["radar", "snr_db", 2], "{:g}"), ("TrLR", ["training", "lr"], "{:g}"), ("TrWD", ["training", "weight_decay"], "{:g}"),
                     ("TrEp", ["training", "epochs"], "{:.0f}"), ("TrBatch", ["training", "batch"], "{:.0f}"), ("NSeeds", ["training", "seeds"], "{:.0f}")): v(nm, S, p, f)
    v("LidNoiseCm", S, ["lidar", "range_noise_m"], "{:.0f}", 100); v("LidDropPct", S, ["lidar", "dropout"], "{:.0f}", 100); v("RadRangeBin", S, ["radar", "range_bin_m"], "{:.1f}")
    for f in FR:
        v(f"ApertureCm{W[f]}", S, ["frequencies", str(f), "aperture_m"], "{:.1f}", 100)
        L.append((f"Rings{W[f]}", ", ".join(R.v(T, S, ["frequencies", str(f), "ring_radii_m", j], "{:.2f}") for j in range(7))))
        der(f"SpacingMm{W[f]}", f"spacing_mm_{f}"); der(f"ReactiveM{W[f]}", f"reactive_m_{f}", "{:.1f}")
        v(f"GapMean{W[f]}", "gap", [str(f), "gap_mean"]); v(f"ShareAdvAllPct{W[f]}", "gap", [str(f), "frac_adv_ge3"], "{:.1f}", 100); v(f"FFLossAll{W[f]}", "gap", [str(f), "genie_dft_mean"])
        v(f"NAdv{W[f]}", "d", ["subset_sizes", "test", str(f), "adv_ge3"], "{:.0f}"); v(f"NInsideFr{W[f]}", "b", ["subset_sizes", str(f), "near_field"], "{:.0f}")
    der("Oversamp", "channel_oversampling", "{:.0f}"); v("NFar", "d", ["subset_sizes", "test", "60", "d_ge_2m"], "{:.0f}")
    for nm, j in (("ShareAdvBinOne", 0), ("ShareAdvBinThree", 2), ("ShareAdvBinFive", 4)): v(nm, "nf", ["60", "share_adv_ge3", j], "{:.0f}", 100)
    for nm, j in (("ShareAdvOneFortyBinOne", 0), ("ShareAdvOneFortyBinTwo", 1)): v(nm, "nf", ["140", "share_adv_ge3", j], "{:.0f}", 100)
    v("NCharUsers", "nf", ["users"], "{:.0f}")
    v("FocusDepthMin", "map", ["depth_3db_min_m"], "{:.1f}"); v("FocusDepthMax", "map", ["depth_3db_max_m"], "{:.1f}"); v("FocusR", "map", ["focus_range_m"], "{:g}"); v("FocusAng", "map", ["focus_angle_deg"], "{:g}")
    for nm, c in (("SplitSectors", "split_sectors"), ("SplitBands", "split_bands"), ("SplitBlocks", "split_blocks"), ("SectorDeg", "sector_deg"), ("GuardM", "guard_m"), ("ReflRmax", "refl_range_max_m"),
                  ("ReflHmin", "refl_height_min_m"), ("ReflHmax", "refl_height_max_m"), ("ReflAttMin", "refl_att_min_db"), ("ReflAttMax", "refl_att_max_db"), ("RingBeta", "ring_beta"),
                  ("RadBW", "radar_bw_ghz"), ("RadRmax", "radar_rmax_m"), ("RadH", "radar_height_m"), ("RadLat", "radar_lateral_m"), ("RadAngMax", "radar_angle_max_deg"), ("RadAngStep", "radar_angle_step_deg"),
                  ("ClutStatic", "clutter_static"), ("ClutAmp", "clutter_amp"), ("RadTx", "radar_tx"), ("RadRx", "radar_rx"), ("LidHz", "lidar_hz"), ("LidBg", "lidar_bg"), ("CabL", "cabin_len_m"), ("CabW", "cabin_w_m"),
                  ("BodyTop", "body_top_m"), ("RoofH", "roof_m"), ("CabRear", "cabin_rear_m"), ("VarLmin", "var_len_min"), ("VarLmax", "var_len_max"), ("VarWmin", "var_w_min"), ("VarWmax", "var_w_max"),
                  ("VarHmin", "var_h_min"), ("VarHmax", "var_h_max"), ("VarAmin", "var_ant_min"), ("VarAmax", "var_ant_max"), ("TgtSigma", "target_sigma_m"), ("DecCells", "decode_cells"), ("ULevels", "unet_levels"),
                  ("GeoZmin", "geo_zmin"), ("GeoZmax", "geo_zmax"), ("GeoCell", "geo_cell_m"), ("GeoDiag", "geo_diag_m"), ("GeoMinPts", "geo_minpts"), ("BootN", "bootstrap_n"), ("SCS", "scs_khz"), ("FrameGap", "frame_gap_s"),
                  ("NLanes", "lanes"), ("LaneW", "lane_m"), ("KoMax", "ko_max"), ("LinkM", "link_m"), ("CluMin", "clu_minpts"), ("GateAdd", "gate_add_m"), ("DvMps", "dv_mps"), ("MixCar", "mix_car"), ("MixVan", "mix_van"), ("MixTruck", "mix_truck"),
                  ("VisPts", "sc_visible_pts"), ("VisRad", "visible_radius_m"), ("EnsMembers", "ens_members"), ("EnsCount", "ens_count"), ("LearnFrac", "learn_frac"), ("DSBeams", "ds_beams"), ("DSPairs", "s36_pairs"), ("ClsSeeds", "cls_seeds")): des(nm, c)
    v("ParkPct", "der", ["design", "park_p", "value"], "{:.0f}", 100); v("AThreeSD", "der", ["design", "a3_sd", "value"], "{:g}")
    L.append(("UWidths", "/".join(R.v(T, "der", ["design", "unet_w", "value", j], "{:.0f}") for j in range(4))))
    # ---- front matter (rounded forms of the same banked values)
    v("FmPosKnownCm", "cdf", ["standard", "lidar_net", 50], "{:.0f}", 100); v("FmPosVariedM", "cdf", ["varied", "single_vehicle_net", 50], "{:.1f}"); v("FmRadarM", "cdf", ["standard", "radar_picker", 50], "{:.1f}")
    v("RadarNetMedM", "cdf", ["standard", "radar_net", 50], "{:.1f}"); v("FmBeatKnown", "b", ["primary", "cells", "60|8", "bootstrap", "mean"], "{:.1f}", -1)
    v("FmBeatVarHi", "c1", ["headline", "cells", "60|8", "bootstrap", "mean"], "{:.1f}", -1); v("FmBeatVarLo", "c1", ["headline", "cells", "60|16", "bootstrap", "mean"], "{:.1f}", -1)
    v("FmNFThirtyTwo", "d", ["tables", "varied|lidar_net|60|32|adv_ge3", "mean"], "{:.1f}"); v("FmNFSixtyFour", "d", ["tables", "varied|lidar_net|60|64|adv_ge3", "mean"]); v("FmNFSweep", "m3e2", ["sweep263_ci", "60|0|adv_ge3", "mean"], "{:.1f}")
    v("FmTraffic", "p4b", ["traffic_effect_Ko_ge1_minus_Ko0", "multicar_net", "mean"], "{:.1f}"); der("FmRatioLo", "sweep_ratio_64", "{:.0f}"); der("FmRatioHi", "sweep_ratio_16", "{:.0f}"); der("RatioThirtyTwo", "sweep_ratio_32", "{:.0f}")
    der("FmEns", "ensemble_processing_ratio", "{:.0f}")
    for nm, txt, src, lo, hi in (("FmReqEight", "0.1", "req_euclid_m_60_8", 0.05, 0.15), ("FmReqSixteen", "0.2", "req_euclid_m_60_16", 0.15, 0.25), ("FmReqThirtyTwoLo", "0.35", "req_euclid_m_60_32", 0.35, 0.5),
                                 ("FmReqThirtyTwoHi", "0.5", "req_euclid_m_60_32", 0.35, 0.5), ("FmReqSixtyFourLo", "0.5", "req_euclid_m_60_64", 0.5, 1.0), ("FmReqSixtyFourHi", "1", "req_euclid_m_60_64", 0.5, 1.0)):
        L.append((nm, R.claim(T, "der", ["derived", src], txt, lo, hi)))
    for M in MS: key(f"M{W[M]}", "setup", ["codebook", "size"], str(M)); der(f"ReqCm{W[M]}", f"req_euclid_m_60_{M}", "{:.0f}", 100); der(f"ReqSigCm{W[M]}", f"req_sigma_m_60_{M}", "{:.0f}", 100)
    key("OffLo", "b", ["antenna_offset_error", "+0.1"], "0.1"); key("OffHi", "b", ["antenna_offset_error", "+0.2"], "0.2"); key("OffMax", "b", ["antenna_offset_error", "+0.5"], "0.5")
    # ---- static results
    for nm, f, M, c in (("RadarNetVsPicker", 60, 8, "radar_net_vs_radar_picker"),): ci(nm, "b", ["bootstrap", f"{f}|{M}|all", c])
    ci("EnsVsNet", "d", ["comparisons", "test|60|8|radar_ensemble3_vs_radar_net"], sign=True); ci("ClsVsNet", "d", ["comparisons", "test|60|8|codeword_classifier_vs_lidar_net"], "{:.1f}")
    der("FusedMinusLidar", "fused_minus_lidar_60_8"); der("ClsUnseenPct", "codeword_unseen_test_share", "{:.0f}", 100); v("ClsTrainLoss", "b6", ["train", "net_top8_loss_db"], "{:.1f}"); der("ParamsM", "params_m_lidar_net", "{:.2f}")
    v("ClsLoss", "d", ["tables", "test|codeword_classifier|60|8|all", "mean"], "{:.1f}"); v("OneNNLoss", "d", ["tables", "test|one_nn_lidar|60|8|all", "mean"], "{:.1f}"); v("OneNNRadar", "d", ["tables", "test|one_nn_radar|60|8|all", "mean"], "{:.1f}")
    v("FreshLidar", "d", ["tables", "fresh|lidar_net|60|8|all", "mean"]); v("NFresh", "d", ["subset_sizes", "fresh", "60", "all"], "{:.0f}")
    ci("SweepCISixty", "m3e2", ["sweep263_ci", "60|0|all"]); ci("SweepCIOneForty", "m3e2", ["sweep263_ci", "140|0|all"])
    v("FarLidarEight", "b", ["tables", "lidar_net|60|8|all|d_ge_2m", "mean"]); v("FarSweep", "b", ["tables", "sweep263|60|all|d_ge_2m"])
    for M in (32, 64): v(f"NFStd{W[M]}", "d", ["tables", f"test|lidar_net|60|{M}|adv_ge3", "mean"]); v(f"NFStdOneForty{W[M]}", "d", ["tables", f"test|lidar_net|140|{M}|adv_ge3", "mean"])
    v("NFSweepOneForty", "d", ["tables", "test|sweep263|140|263|all".replace("all", "adv_ge3"), "mean"])
    v("GeoPNinetyVaried", "c1", ["position_error", "varied|lidar_geometric", "all", "euclid", "p90"], "{:.1f}"); v("SinglePNinetyVariedCm", "c1", ["position_error", "varied|single_vehicle_net", "all", "euclid", "p90"], "{:.0f}", 100)
    for d, dn in (("-0.1", "MinusOne"), ("-0.2", "MinusTwo"), ("-0.5", "MinusFive")): v(f"Off{dn}", "b", ["antenna_offset_error", d, "lidar_net", "60|8", "mean"])
    der("SeeGround", "lidar_first_visible_ground_m", "{:.1f}"); der("SeeBody", "lidar_first_visible_body_top_m", "{:.1f}"); der("SeeRoof", "lidar_first_visible_roof_m", "{:.1f}")
    v("FusedNoRadar", "b", ["stress", "fused_radar_removed", "fused_net", "60|8", "mean"]) if "fused_radar_removed" in R.get("b", ["stress"]) else None
    v("FixedLidar", "d", ["fixed_shape_baseline_test", "lidar_net|60|8", "mean"]) if "lidar_net|60|8" in R.get("d", ["fixed_shape_baseline_test"]) else None
    tb = "primary_120kHz_1sym"; v("TbeamUs", "b4", ["T_beam_us", tb]); v("SweepAir", "b4", ["sweep263", tb, "air_ms"]); v("LatMean", "b4", ["rows", f"lidar_net|{tb}|8", "latency_mean_ms"], "{:.0f}")
    for M in (8, 16, 32, 64): v(f"Air{W[M]}", "b4", ["rows", f"lidar_net|{tb}|{M}", "air_ms"])
    # ---- motion
    v("TauMean", "m3e2", ["tau_ms", "lidar_net", "mean"], "{:.0f}"); v("TauPNF", "m3e2", ["tau_ms", "lidar_net", "p95"], "{:.0f}"); der("DispTwenty", "displacement_at_20mps_meandelay_m", "{:.1f}")
    for x in (0, 5, 10, 20):
        v(f"Stale{W[x]}", "m3e2", ["tables", f"test|lidar_net|stale|60|8|{x}|all", "mean"], "{:.1f}" if x else "{:.2f}"); v(f"Comp{W[x]}", "m3e2", ["tables", f"test|lidar_net|comp|60|8|{x}|all", "mean"])
    v("StaleErrTwentyCm", "m3e2", ["position_error", "test|lidar_net|stale|20", "median"], "{:.0f}", 100); v("CompErrTwentyCm", "m3e2", ["position_error", "test|lidar_net|comp|20", "median"], "{:.1f}", 100)
    v("SpeedErrZero", "m3e2", ["speed_error", "test|lidar_net|0", "median"]); v("SpeedErrTwenty", "m3e2", ["speed_error", "test|lidar_net|20", "median"])
    ci("CompCostRest", "m3e2", ["comp_minus_stale_M8", "test|lidar_net|60|0"]); ci("CompGainTwenty", "m3e2", ["comp_minus_stale_M8", "test|lidar_net|60|20"], "{:.1f}", sign=True)
    for x in (0, 10, 20):
        v(f"GapOneForty{W[x]}", "der", ["derived", "net_minus_sweep_varied_140_64", str(x)])
        for M in (32, 64): v(f"NFVar{W[M]}At{W[x]}", "m3e2", ["tables", f"varied|lidar_net|comp|60|{M}|{x}|adv_ge3", "mean"])
        ci(f"NFSweepAt{W[x]}", "m3e2", ["sweep263_ci", f"60|{x}|adv_ge3"])
    # ---- traffic
    P = "p4b"; ci("TrafNet", P, ["primary", "net"]); ci("TrafSweep", P, ["primary", "sweep"])
    for m, n in (("multicar_net", "Multi"), ("single_vehicle_net", "Single"), ("varied_trained_net", "Varied"), ("lidar_geometric", "Geo")):
        ci(f"TrafEffect{n}", P, ["traffic_effect_Ko_ge1_minus_Ko0", m], "{:.1f}"); v(f"TrafKoZero{n}", P, ["tables", f"{m}|3|60|32|10|K_o=0", "mean"]); v(f"TrafKoPos{n}", P, ["tables", f"{m}|3|60|32|10|K_o_ge1", "mean"])
        if m == "single_vehicle_net": v("TrafVsMultiSingleAbs", P, ["frozen_minus_multicar", m, "mean"], "{:.2f}", -1)
        if m != "multicar_net": ci(f"TrafVsMulti{n}", P, ["frozen_minus_multicar", m], sign=True)
    v("TrafKoZeroSweep", P, ["sweep263", "60|10|K_o=0", "mean"]); v("TrafKoPosSweep", P, ["sweep263", "60|10|K_o_ge1", "mean"])
    for s, n in (("1", "One"), ("3", "Three")):
        v(f"Assoc{n}", P, ["association", s, "success_rate"], "{:.1f}", 100); v(f"AssocPart{n}", P, ["association", s, "by_occlusion", "partly_occluded"], "{:.0f}", 100)
    v("BlockPct", P, ["radio_blockage", "blocked_fraction"], "{:.1f}", 100); v("BlockMax", P, ["radio_blockage", "by_K_o", "5"], "{:.1f}", 100); v("NBlocked", P, ["subset_sizes", "radio_blocked"], "{:.0f}")
    for s, n in (("visible", "Vis"), ("partly_occluded", "Part"), ("fully_occluded", "Full")): v(f"NOcc{n}", P, ["subset_sizes", s], "{:.0f}"); v(f"LossOcc{n}", P, ["tables", f"multicar_net|3|60|32|10|{s}", "mean"], "{:.1f}")
    for nm, p in (("McTrain", ["n_train"]), ("McVal", ["n_val"]), ("McTest", ["n_test"])): v(nm, P, p, "{:.0f}")
    v("AssocMs", P, ["association_time_ms_median", "R1"], "{:.0f}"); key("SigOne", P, ["association", "1"], "1"); key("SigThree", P, ["association", "3"], "3")
    key("ChHalf", "b", ["stress", "lidar_32ch"], "32"); key("ChQuarter", "b", ["stress", "lidar_16ch"], "16")
    for x in (0, 10, 20): v(f"TrafGoodGPS{W[x]}", P, ["tables", f"single_vehicle_net|1|60|64|{x}|all", "mean"])
    v("McSeeds", P, ["primary", "net", "n_runs"], "{:.0f}")
    # ---- real data
    for s, n in (("ds8", "Eight"), ("ds31", "ThirtyOne"), ("ds36", "ThirtySix")):
        v(f"RealG{n}", "c2", [s, "test_sequences"], "{:.0f}"); v(f"RealN{n}", "c2", [s, "n_test"], "{:.0f}"); key(f"Sc{n}", "c2", [s, "scenario"], s[2:])
        v(f"Learn{n}", "der", ["derived", f"learned_{s}"], "{:.0f}"); v(f"Runs{n}", "der", ["derived", f"runs_{s}"], "{:.0f}"); v(f"Change{n}", "c2", [s, "ground_truth_beam_change_rate"], "{:.0f}", 100)
    for s, n in (("ds32", "ThirtyTwo"), ("ds33", "ThirtyThree"), ("ds34", "ThirtyFour")):
        v(f"RealG{n}", "p4a", [s, "G"], "{:.0f}"); v(f"RealN{n}", "p4a", [s, "n_test"], "{:.0f}"); key(f"Sc{n}", "p4a", [s, "scenario"], s[2:]); v(f"Learn{n}", "p4a", [s, "learned_count"], "{:.0f}"); v(f"Runs{n}", "p4a", [s, "runs"], "{:.0f}")
        v(f"Change{n}", "p4a", [s, "ground_truth_beam_change_rate"], "{:.0f}", 100)
    v("VisFrames", "e3", ["n_visible"], "{:.0f}"); v("VisNet", "e3", ["visible", "network", "top1_acc", "mean"], "{:.1f}", 100); v("VisNN", "e3", ["visible", "baselines", "one_nn", "top1_acc"], "{:.1f}", 100); v("VisAll", "e3", ["all", "n"], "{:.0f}")
    return L


FN = "\\footnotesize\\setlength{\\tabcolsep}{%s}"


def build(R, wtab, headline_min_m):
    pm = lambda t, k, p, fmt="{:.2f}", sc=1.0: R.v(t, k, p + ["mean"], fmt, scale=sc) + "$\\pm$" + R.v(t, k, p + ["hi"], fmt, op="half_diff", path2=p + ["lo"], scale=sc)
    br = lambda t, k, p, lo="lo", hi="hi", fmt="{:.2f}", sc=1.0: "[" + R.v(t, k, p + [lo], fmt, scale=sc) + ", " + R.v(t, k, p + [hi], fmt, scale=sc) + "]"

    neg = lambda s: s.replace("-", "$-$")
    # ------------------------------------------------------------ main (page-width version of tab_main)
    t = "tabr_main.tex"
    b = ("\\begin{table*}[!t]\\centering\\caption{Static test users, standard car: mean loss vs.\\ the genie beam (dB), all " + R.v(t, "b", ["subset_sizes", "60", "all"], "{:.0f}")
         + " test users. Networks: mean$\\pm$half-width of the 95\\% CI over " + R.v(t, "setup", ["training", "seeds"], "{:.0f}") + " seeds. Sweep: per-user bootstrap 95\\% CI. Difference: LiDAR net minus LiDAR geometric, with paired per-user bootstrap 95\\% CI.}\\label{tab:main}\n" + FN % "2.8pt"
         + "\\begin{tabular}{@{}lcccccccc@{}}\\toprule\n & \\multicolumn{4}{c}{" + R.key(t, "b", ["d_F_m", "60"], "60") + " GHz, $M$} & \\multicolumn{4}{c}{" + R.key(t, "b", ["d_F_m", "140"], "140")
         + " GHz, $M$} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\nMethod & " + " & ".join(R.key(t, "b", ["tables", f"lidar_net|60|{M}|all"], str(M)) for _ in FR for M in MS) + " \\\\\\midrule\n")
    for m, nm in (("radar_picker", "Radar picker"), ("radar_net", "Radar net"), ("lidar_geometric", "LiDAR geometric"), ("lidar_net", "LiDAR net"), ("fused_net", "Fused net")):
        b += nm + " & " + " & ".join((pm(t, "b", ["tables", f"{m}|{f}|{M}|all"]) if m.endswith("_net") else R.v(t, "b", ["tables", f"{m}|{f}|{M}|all", "mean"])) for f in FR for M in MS) + " \\\\\n"
    b += "\\midrule\nReference sweep & " + " & ".join("\\multicolumn{4}{c}{" + R.v(t, "m3e2", ["sweep263_ci", f"{f}|0|all", "mean"]) + " " + br(t, "m3e2", ["sweep263_ci", f"{f}|0|all"]) + "}" for f in FR) + " \\\\\n\\midrule\n"
    c = lambda f, M: ["bootstrap", f"{f}|{M}|all", "lidar_net_vs_lidar_geometric"]
    b += "Difference & " + " & ".join(neg(R.v(t, "b", c(f, M) + ["mean"])) for f in FR for M in MS) + " \\\\\n & " + " & ".join(neg(br(t, "b", c(f, M))) for f in FR for M in MS) + " \\\\\n"
    wtab(t, b + "\\bottomrule\\end{tabular}\\end{table*}\n")

    # ------------------------------------------------------------ stress (60 GHz)
    t = "tabr_stress.tex"; st = R.get("b", ["stress"])
    b = ("\\begin{table}[!t]\\centering\\caption{Stress tests on frozen models, " + R.key(t, "b", ["d_F_m", "60"], "60") + " GHz, standard car, all test users: mean loss vs.\\ the genie beam (dB) and median position error.}\\label{tab:stress}\n" + FN % "4pt"
         + "\\begin{tabular}{@{}llccc@{}}\\toprule\nSetting & Method & $M$=" + R.key(t, "b", ["tables", "lidar_net|60|8|all"], "8") + " & $M$=" + R.key(t, "b", ["tables", "lidar_net|60|64|all"], "64") + " & Error (m) \\\\\\midrule\n")
    rows = (("lidar_32ch", "LiDAR, %s channels", "32", ("lidar_geometric", "lidar_net", "fused_net")), ("lidar_16ch", "LiDAR, %s channels", "16", ("lidar_geometric", "lidar_net", "fused_net")),
            ("lidar_drop30", "LiDAR, %s\\%% dropout", "30", ("lidar_geometric", "lidar_net", "fused_net")), ("lidar_noise5cm", "LiDAR, %s cm noise", "5", ("lidar_geometric", "lidar_net", "fused_net")),
            ("radar_10dB", "Radar, %s dB SNR", "10", ("radar_picker", "radar_net", "fused_net")), ("radar_0dB", "Radar, %s dB SNR", "0", ("radar_picker", "radar_net", "fused_net")),
            ("fused_radar_removed", "No radar input%s", "", ("fused_net",)), ("fused_lidar_removed", "No LiDAR input%s", "", ("fused_net",)))
    NM = dict(lidar_geometric="LiDAR geometric", lidar_net="LiDAR net", fused_net="Fused net", radar_picker="Radar picker", radar_net="Radar net")
    for k, (s, lab, num, ms) in enumerate(rows):
        for i, m in enumerate(ms):
            b += ((lab % (R.key(t, "b", ["stress", s], num) if num else "")) if i == 0 else "") + " & " + NM[m] + " & " + " & ".join(R.v(t, "b", ["stress", s, m, f"60|{M}", "mean"]) for M in (8, 64)) + " & " + R.v(t, "b", ["stress", s, m, "err_median_m"]) + " \\\\\n"
        b += "\\addlinespace[1.5pt]\n" if k < len(rows) - 1 else ""
    wtab(t, b + "\\bottomrule\\end{tabular}\\end{table}\n")

    # ------------------------------------------------------------ baselines, original and fresh test users
    t = "tabr_baselines.tex"
    b = ("\\begin{table*}[!t]\\centering\\caption{All baselines on the original test users and on " + R.v(t, "d", ["subset_sizes", "fresh", "60", "all"], "{:.0f}")
         + " new users drawn afterwards in the same test blocks (evaluated once): mean loss vs.\\ the genie beam (dB), standard car.}\\label{tab:baselines}\n" + FN % "6pt"
         + "\\begin{tabular}{@{}lcccccccc@{}}\\toprule\n & \\multicolumn{4}{c}{Original test users} & \\multicolumn{4}{c}{New test users} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n & "
         + " & ".join("\\multicolumn{2}{c}{" + R.key(t, "d", ["subset_sizes", x, str(f)], str(f)) + " GHz}" for x in ("test", "fresh") for f in FR) + " \\\\\nMethod & "
         + " & ".join("$M$=" + R.key(t, "d", ["tables", f"test|lidar_net|60|{M}|all"], str(M)) for _ in range(4) for M in (8, 16)) + " \\\\\\midrule\n")
    for m, nm in (("lidar_net", "LiDAR net"), ("varied_trained_net", "LiDAR net, varied-trained"), ("lidar_geometric", "LiDAR geometric"), ("fused_net", "Fused net"), ("radar_picker", "Radar picker"), ("radar_net", "Radar net"),
                  ("radar_ensemble3", "Radar ensemble"), ("one_nn_lidar", "1-NN, LiDAR"), ("one_nn_radar", "1-NN, radar"), ("codeword_classifier", "Direct codeword classifier")):
        b += nm + " & " + " & ".join(R.v(t, "d", ["tables", f"{x}|{m}|{f}|{M}|all", "mean"]) for x in ("test", "fresh") for f in FR for M in (8, 16)) + " \\\\\n"
    b += "\\midrule\nReference sweep & " + " & ".join("\\multicolumn{2}{c}{" + R.v(t, "d", ["tables", f"{x}|sweep263|{f}|263|all", "mean"]) + "}" for x in ("test", "fresh") for f in FR) + " \\\\\n"
    wtab(t, b + "\\bottomrule\\end{tabular}\\end{table*}\n")

    # ------------------------------------------------------------ requirement
    t = "tabr_requirement.tex"
    b = ("\\begin{table}[!t]\\centering\\caption{Localization requirement at " + R.key(t, "e23", ["freqs", "60"], "60") + " GHz / " + R.key(t, "e23", ["freqs", "140"], "140") + " GHz, independent of the sensor: position error at which a local sweep of $M$ beams reaches a mean loss of 1 dB, "
         "and mean loss (dB) for Gaussian position errors of standard deviation $\\sigma$ per horizontal axis. Interpolated between the simulated $\\sigma$ values.}\\label{tab:req}\n"
         + FN % "2.5pt" + "\\begin{tabular}{@{}lcccc@{}}\\toprule\n$M$ & " + " & ".join(R.key(t, "e23", ["freqs", "60", "sigma0.1", str(M)], str(M)) for M in MS) + " \\\\\\midrule\n")
    for nm, lab in (("euclid", "Median error (cm)"), ("sigma", "$\\sigma$ per axis (cm)")):
        b += lab + " & " + " & ".join(R.v(t, "der", ["derived", f"req_{nm}_m_60_{M}"], "{:.0f}", scale=100) + " / " + R.v(t, "der", ["derived", f"req_{nm}_m_140_{M}"], "{:.0f}", scale=100) for M in MS) + " \\\\\n"
    b += "\\midrule\n"
    for s in ("0.05", "0.1", "0.2", "0.5", "1"):
        b += "Loss, $\\sigma$ = " + R.key(t, "e23", ["freqs", "60", "sigma" + s], s) + " m & " + " & ".join(" / ".join(R.v(t, "e23", ["freqs", f, "sigma" + s, str(M), "test_mean"]) for f in ("60", "140")) for M in MS) + " \\\\\n"
    wtab(t, b + "\\bottomrule\\end{tabular}\\end{table}\n")

    # ------------------------------------------------------------ subsets (static)
    t = "tabr_subsets.tex"; g = lambda k, f, sub: R.v(t, "d", ["subset_sizes", "test", f, sub], "{:.0f}")
    b = ("\\begin{table*}[!t]\\centering\\caption{Static users by near-field criterion: mean loss vs.\\ the genie beam (dB). Geometric criterion: all "
         + R.v(t, "b", ["subset_sizes", "60", "near_field"], "{:.0f}") + " test users are inside $d_F$ at " + R.key(t, "b", ["subset_sizes", "60"], "60") + " GHz and " + R.v(t, "b", ["subset_sizes", "140", "near_field"], "{:.0f}")
         + " at " + R.key(t, "b", ["subset_sizes", "140"], "140") + " GHz. Gain criterion: genie polar beam at least 3 dB above the genie far-field beam (" + g(0, "60", "adv_ge3") + " users at 60 GHz, " + g(0, "140", "adv_ge3")
         + " at 140 GHz). Networks: mean$\\pm$half-width of the 95\\% CI over " + R.v(t, "setup", ["training", "seeds"], "{:.0f}") + " seeds.}\\label{tab:subsets}\n" + FN % "4pt"
         + "\\begin{tabular}{@{}llcccccccc@{}}\\toprule\n & & \\multicolumn{4}{c}{60 GHz, $M$} & \\multicolumn{4}{c}{140 GHz, $M$} \\\\\n\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}\nUsers & Method & "
         + " & ".join(R.key(t, "b", ["tables", f"lidar_net|60|{M}|all"], str(M)) for _ in FR for M in MS) + " \\\\\\midrule\n")
    def cell(k, p): x = R.get(k, p); return pm(t, k, p) if "lo" in x and "n_runs" not in x and len(x) >= 3 else R.v(t, k, p + ["mean"])
    for i, (m, nm) in enumerate((("radar_picker", "Radar picker"), ("lidar_geometric", "LiDAR geometric"), ("lidar_net", "LiDAR net"))):
        b += ("Inside $d_F$" if i == 0 else "") + " & " + nm + " & " + " & ".join((pm(t, "b", ["tables", f"{m}|{f}|{M}|near_field"]) if m == "lidar_net" else R.v(t, "b", ["tables", f"{m}|{f}|{M}|near_field", "mean"])) for f in FR for M in MS) + " \\\\\n"
    b += " & Reference sweep & " + " & ".join("\\multicolumn{4}{c}{" + R.v(t, "b", ["tables", f"sweep263|{f}|near_field"]) + "}" for f in FR) + " \\\\\\midrule\n"
    for st, lab in (("test", "$\\geq$3 dB gain, standard car"), ("varied", "$\\geq$3 dB gain, varied cars")):
        for i, (m, nm) in enumerate((("lidar_geometric", "LiDAR geometric"), ("lidar_net", "LiDAR net"))):
            b += (lab if i == 0 else "") + " & " + nm + " & " + " & ".join((pm(t, "d", ["tables", f"{st}|{m}|{f}|{M}|adv_ge3"]) if m == "lidar_net" else R.v(t, "d", ["tables", f"{st}|{m}|{f}|{M}|adv_ge3", "mean"])) for f in FR for M in MS) + " \\\\\n"
        b += " & Reference sweep & " + " & ".join("\\multicolumn{4}{c}{" + R.v(t, "m3e2", ["sweep263_ci", f"{f}|0|adv_ge3", "mean"]) + " " + br(t, "m3e2", ["sweep263_ci", f"{f}|0|adv_ge3"]) + "}" for f in FR) + " \\\\\n" + ("\\midrule\n" if st == "test" else "")
    wtab(t, b + "\\bottomrule\\end{tabular}\\end{table*}\n")

    # ------------------------------------------------------------ motion
    t = "tabr_motion.tex"
    b = ("\\begin{table*}[!t]\\centering\\caption{Moving vehicles with two-frame motion compensation: LiDAR net vs.\\ the " + R.key(t, "d", ["tables", "test|sweep263|60|263|all"], "263")
         + "-beam reference sweep, mean loss vs.\\ the genie beam (dB). LiDAR net: mean$\\pm$half-width of the 95\\% CI over seeds; sweep: mean and per-user bootstrap 95\\% CI. Bold: the LiDAR net is within the sweep's CI or better. "
         "Err.: median horizontal position error when the sweep runs (cm). Air time: " + " / ".join(R.v(t, "b4", ["rows", f"lidar_net|primary_120kHz_1sym|{M}", "air_ms"]) for M in MS) + " ms for $M$ = "
         + " / ".join(R.key(t, "m3e2", ["tables", f"test|lidar_net|comp|60|{M}|0|all"], str(M)) for M in MS) + ", " + R.v(t, "b4", ["sweep263", "primary_120kHz_1sym", "air_ms"]) + " ms for the sweep.}\\label{tab:motion}\n"
         + FN % "3pt" + "\\begin{tabular}{@{}lccccccccccc@{}}\\toprule\n & & & \\multicolumn{5}{c}{All users} & \\multicolumn{3}{c}{Users with $\\geq$3 dB range-focusing gain} \\\\\n\\cmidrule(lr){4-8}\\cmidrule(lr){9-11}\n"
         "Test set & $v$ (m/s) & Err. & " + " & ".join("$M$=" + R.key(t, "m3e2", ["tables", f"test|lidar_net|comp|60|{M}|0|all"], str(M)) for M in MS) + " & Sweep & "
         + " & ".join("$M$=" + R.key(t, "m3e2", ["tables", f"test|lidar_net|comp|60|{M}|0|adv_ge3"], str(M)) for M in (32, 64)) + " & Sweep \\\\\\midrule\n")
    for f in FR:
        for st, sn in (("test", "Standard car"), ("varied", "Varied cars")):
            for i, v in enumerate((0, 10, 20)):
                def c(M, sub):
                    p = ["tables", f"{st}|lidar_net|comp|{f}|{M}|{v}|{sub}"]; s = pm(t, "m3e2", p)
                    return "\\textbf{" + s.replace("$\\pm$", "$\\boldsymbol{\\pm}$") + "}" if R.get("m3e2", p + ["mean"]) <= R.get("m3e2", ["sweep263_ci", f"{f}|{v}|{sub}", "hi"]) else s
                sw = lambda sub: R.v(t, "m3e2", ["sweep263_ci", f"{f}|{v}|{sub}", "mean"]) + " " + br(t, "m3e2", ["sweep263_ci", f"{f}|{v}|{sub}"])
                b += ((sn + ", " + R.key(t, "m3e2", ["tables", f"{st}|lidar_net|comp|{f}|8|0|all"], str(f)) + " GHz") if i == 0 else "") + " & " + R.key(t, "m3e2", ["tables", f"{st}|lidar_net|comp|{f}|8|{v}|all"], str(v)) + " & "
                b += R.v(t, "m3e2", ["position_error", f"{st}|lidar_net|comp|{v}", "median"], "{:.1f}", scale=100) + " & " + " & ".join(c(M, "all") for M in MS) + " & " + sw("all") + " & " + " & ".join(c(M, "adv_ge3") for M in (32, 64)) + " & " + sw("adv_ge3") + " \\\\\n"
            b += "\\midrule\n" if not (f == 140 and st == "varied") else ""
    wtab(t, b.replace("{@{}lccccccccccc@{}}", "{@{}lcccccccccc@{}}") + "\\bottomrule\\end{tabular}\\end{table*}\n")

    # ------------------------------------------------------------ multicar
    t = "tabr_multicar.tex"
    b = ("\\begin{table*}[!t]\\centering\\caption{Multi-vehicle traffic (" + R.key(t, "p4b", ["scenes", "K_o_counts", "0"], "0") + "--" + R.key(t, "p4b", ["scenes", "K_o_counts", "5"], "5")
         + " other vehicles, varied user car), GPS association with $\\sigma$ = " + R.key(t, "p4b", ["association", "3"], "3") + " m, two-frame motion compensation: mean loss vs.\\ the genie beam (dB), all "
         + R.v(t, "p4b", ["n_test"], "{:.0f}") + " test users. $\\pm$: half-width of the 95\\% CI (networks: over seeds; geometric estimator: per-user bootstrap). Sweep: per-user bootstrap 95\\% CI. "
         "Planned primary comparison: multi-car-trained net, " + R.key(t, "p4b", ["tables", "multicar_net|3|60|32|10|all"], "60") + " GHz, $M$ = " + R.key(t, "p4b", ["tables", "multicar_net|3|60|32|10|all"], "32") + ", $v$ = " + R.key(t, "p4b", ["tables", "multicar_net|3|60|32|10|all"], "10") + " m/s.}\\label{tab:multicar}\n"
         + FN % "3pt" + "\\begin{tabular}{@{}llcccccccc@{}}\\toprule\n & & \\multicolumn{4}{c}{" + R.key(t, "p4b", ["tables", "multicar_net|3|60|8|0|all"], "60") + " GHz, $M$} & \\multicolumn{4}{c}{" + R.key(t, "p4b", ["tables", "multicar_net|3|140|8|0|all"], "140") + " GHz, $M$} \\\\\n\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}\n$v$ (m/s) & Method & "
         + " & ".join(R.key(t, "p4b", ["tables", f"multicar_net|3|60|{M}|0|all"], str(M)) for _ in FR for M in MS) + " \\\\\\midrule\n")
    for v in (0, 10, 20):
        for i, (m, nm) in enumerate((("multicar_net", "LiDAR net, multi-car-trained"), ("single_vehicle_net", "LiDAR net, single-vehicle"), ("varied_trained_net", "LiDAR net, varied-trained"), ("lidar_geometric", "LiDAR geometric"))):
            b += (R.key(t, "p4b", ["tables", f"multicar_net|3|60|8|{v}|all"], str(v)) if i == 0 else "") + " & " + nm + " & " + " & ".join(pm(t, "p4b", ["tables", f"{m}|3|{f}|{M}|{v}|all"]) for f in FR for M in MS) + " \\\\\n"
        b += " & Reference sweep & " + " & ".join("\\multicolumn{4}{c}{" + R.v(t, "p4b", ["sweep263", f"{f}|{v}|all", "mean"]) + " " + br(t, "p4b", ["sweep263", f"{f}|{v}|all"]) + "}" for f in FR) + " \\\\\n" + ("\\midrule\n" if v != 20 else "")
    b += "\\midrule\n\\multicolumn{10}{@{}l}{\\emph{Same, GPS error $\\sigma$ = " + R.key(t, "p4b", ["association", "1"], "1") + " m, LiDAR net, single-vehicle (secondary)}} \\\\\n"
    for v in (0, 10, 20):
        b += R.key(t, "p4b", ["tables", f"multicar_net|3|60|8|{v}|all"], str(v)) + " & LiDAR net, single-vehicle & " + " & ".join(pm(t, "p4b", ["tables", f"single_vehicle_net|1|{f}|{M}|{v}|all"]) for f in FR for M in MS) + " \\\\\n"
    wtab(t, b + "\\bottomrule\\end{tabular}\\end{table*}\n")

    # ------------------------------------------------------------ real-data comparisons, six scenarios
    t = "tabr_realcmp.tex"
    b = ("\\begin{table*}[!t]\\centering\\caption{DeepSense 6G, six scenarios: LiDAR network minus baseline (frame-pooled). $G$: number of test sequences behind each interval. First bracket: 95\\% sequence-cluster bootstrap CI; second: cluster-robust "
         "$t$-interval. Learned: training runs whose final loss is below 95\\% of the label-prior entropy. The last block is exploratory and post hoc. Alignment check, spread over sequences of the fitted LiDAR-to-GPS rotation (criterion: below " + R.v(t, "der", ["design", "a3_sd", "value"], "{:g}") + "$^\\circ$): "
         + ", ".join(R.v(t, f"a3s{s}", ["per_sequence_theta", "circular_sd_deg"], "{:.0f}") + "$^\\circ$ (scenario " + R.key(t, f"a3s{s}", ["scenario"], str(s)) + ")" for s in (31, 36, 32, 33, 34)) + ".}\\label{tab:realcmp}\n" + FN % "4pt"
         + "\\begin{tabular}{@{}lllll@{}}\\toprule\nScenario (learned) & $G$ & Baseline & $\\Delta$ top-1 accuracy (percentage points; higher is better) & $\\Delta$ power loss, $K$ = 1 (dB; lower is better) \\\\\\midrule\n")
    NMB = (("most_common", "Most common beam"), ("one_nn", "1-NN, LiDAR features"), ("geometric", "LiDAR geometric"))
    def two(k, base, kk, sc, fmt): q = base + [kk] if not isinstance(kk, list) else base + kk; return (R.v(t, k, q + ["mean"], fmt, scale=sc) + " " + br(t, k, q, "boot_lo", "boot_hi", fmt, sc) + " " + br(t, k, q, "t_lo", "t_hi", fmt, sc)).replace("-", "$-$")
    for s in ("ds8", "ds31", "ds36"):
        for i, (bl, bn) in enumerate([x for x in NMB if f"{x[0]}|top1_acc" in R.get("a6b", [s, "cells"])]):
            hd = (R.key(t, "c2", [s, "scenario"], s[2:]) + (" (V2V)" if s == "ds36" else " (V2I)") + ", " + R.v(t, "der", ["derived", f"learned_{s}"], "{:.0f}") + "/" + R.v(t, "der", ["derived", f"runs_{s}"], "{:.0f}") + " & " + R.v(t, "a6b", [s, "G"], "{:.0f}")) if i == 0 else " & "
            b += hd + " & " + bn + " & " + two("a6b", [s, "cells"], f"{bl}|top1_acc", 100.0, "{:.1f}") + " & " + two("a6b", [s, "cells"], f"{bl}|loss1_db", 1.0, "{:.2f}") + " \\\\\n"
        b += "\\midrule\n"
    for s in ("ds32", "ds33", "ds34"):
        for i, (bl, bn) in enumerate(NMB[:2]):
            hd = (R.key(t, "p4a", [s, "scenario"], s[2:]) + " (V2I), " + R.v(t, "p4a", [s, "learned_count"], "{:.0f}") + "/" + R.v(t, "p4a", [s, "runs"], "{:.0f}") + " & " + R.v(t, "p4a", [s, "G"], "{:.0f}")) if i == 0 else " & "
            base = [s, "baselines", bl, "network_minus_baseline"]; b += hd + " & " + bn + " & " + two("p4a", base, "top1_acc", 100.0, "{:.1f}") + " & " + two("p4a", base, "loss1_db", 1.0, "{:.2f}") + " \\\\\n"
        b += "\\midrule\n"
    for i, (bl, bn) in enumerate(NMB):
        hd = (R.key(t, "e3", ["scenario"], "31") + ", car visible ($n$ = " + R.v(t, "e3", ["visible", "n"], "{:.0f}") + ") & " + R.v(t, "e3", ["visible", "G"], "{:.0f}")) if i == 0 else " & "
        base = ["visible", "baselines", bl, "network_minus_baseline"]; b += hd + " & " + bn + " & " + two("e3", base, "top1_acc", 100.0, "{:.1f}") + " & " + two("e3", base, "loss1_db", 1.0, "{:.2f}") + " \\\\\n"
    wtab(t, b + "\\bottomrule\\end{tabular}\\end{table*}\n")

    # ------------------------------------------------------------ cost and latency
    t = "tabr_cost.tex"; tb = "primary_120kHz_1sym"
    b = ("\\begin{table}[!t]\\centering\\caption{Cost per frame and time to the selected beam at $M$ = " + R.key(t, "b4", ["rows", f"lidar_net|{tb}|8"], "8") + ". Processing: sensor data to position, laptop GPU (pickers and geometric estimator: CPU), batch 1. "
         "Beam time: " + R.v(t, "b4", ["T_beam_us", tb]) + " $\\mu$s. Latency adds the sensor frame age (LiDAR 10 Hz, radar 20 Hz).}\\label{tab:cost}\n" + FN % "3.5pt"
         + "\\begin{tabular}{@{}lccccc@{}}\\toprule\n & Param. & Proc. & Air time & \\multicolumn{2}{c}{Latency (ms)} \\\\\n\\cmidrule(lr){5-6}\nMethod & (M) & (ms) & (ms) & mean & worst \\\\\\midrule\n")
    pars = dict(radar_net="radar_net", lidar_net="lidar_net", fused_net="fused_net")
    for m, nm in (("radar_picker", "Radar picker"), ("radar_net", "Radar net"), ("radar_ensemble3", "Radar ensemble (3 nets)"), ("lidar_geometric", "LiDAR geometric"), ("lidar_net", "LiDAR net"), ("fused_net", "Fused net")):
        nm = nm.replace("(3 nets)", "(" + R.key(t, "d", ["triples", 0], "3") + " nets)"); k = ["rows", f"{m}|{tb}|8"]
        b += nm + " & " + (R.v(t, "cost", [pars[m], "parameters"], "{:.2f}", scale=1e-6) if m in pars else "--") + " & " + " & ".join(R.v(t, "b4", k + [q], "{:.2f}" if q == "air_ms" else "{:.1f}") for q in ("processing_ms", "air_ms", "latency_mean_ms", "latency_worst_ms")) + " \\\\\n"
    b += "Reference sweep & -- & -- & " + R.v(t, "b4", ["sweep263", tb, "air_ms"]) + " & " + R.v(t, "b4", ["sweep263", tb, "air_ms"], "{:.1f}") + " & " + R.v(t, "b4", ["sweep263", tb, "air_ms"], "{:.1f}") + " \\\\\n"
    wtab(t, b + "\\bottomrule\\end{tabular}\\end{table}\n")
