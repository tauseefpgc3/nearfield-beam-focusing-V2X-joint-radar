"""D-033 C3: regenerate every paper asset from banked JSON (no other inputs).

    python scripts/paper_v2/build_assets.py

Inputs : results/phase3b/{results_b,cost}.json, results/phase3c/{c1,c2,setup_params,nearfield_char,
         nearfield_beam_map,position_error_cdf,c2_design_ds*}.json, results/phase2/feasibility/e23_sweep.json
Outputs: paper_assets_v2/canonical_macros_v2.tex, paper_assets_v2/tables/*.tex, paper_assets_v2/figures/*.pdf,
         paper_assets_v2/trace_manifest.json (every number written, with its JSON source; checked by trace_check.py)
"""
import json, os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rev_assets

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "paper_assets_v2"); FIG = os.path.join(OUT, "figures"); TAB = os.path.join(OUT, "tables")
J = dict(b="results/phase3b/results_b.json", cost="results/phase3b/cost.json", c1="results/phase3c/c1.json", c2="results/phase3c/c2.json",
         setup="results/phase3c/setup_params.json", nf="results/phase3c/nearfield_char.json", map="results/phase3c/nearfield_beam_map.json",
         cdf="results/phase3c/position_error_cdf.json", e23="results/phase2/feasibility/e23_sweep.json",
         d8="results/phase3c/c2_design_ds8.json", d31="results/phase3c/c2_design_ds31.json", d36="results/phase3c/c2_design_ds36.json",
         a4="results/verify4/a4.json", a6="results/verify4/a6.json", a6b="results/verify4/a6b_realdata_ci.json",
         d="results/phase3d/results_d.json", b4="results/phase3d/b4_timing.json",
         m3e="results/phase3e/motion.json", e3="results/phase3e/e3_visible.json",
         m3e2="results/phase3e/motion_v2.json", p4a="results/phase4/a_results.json", p4b="results/phase4/b_results.json",
         a3s31="results/verify4/a3_ds31.json", a3s36="results/verify4/a3_ds36.json", a3s32="results/verify4/a3_ds32.json", a3s33="results/verify4/a3_ds33.json", a3s34="results/verify4/a3_ds34.json",
         der="results/paper_v2/derived.json", gap="results/phase2/checks_gap.json", b6="results/phase3d/b6_diagnostic.json")
# protocol constants (D-032/D-033 definitions, not results); the trace check reports them separately
CONST = {"95", "1", "3", "2", "10", "20", "0"}
FR, MS = (60, 140), (8, 16, 32, 64)
W = {1: "One", 3: "Three", 5: "Five", 8: "Eight", 16: "Sixteen", 32: "ThirtyTwo", 64: "SixtyFour", 60: "Sixty", 140: "OneForty",
     31: "ThirtyOne", 36: "ThirtySix"}
# entity -> fixed categorical slot (reference palette slots 1-6 in order) + marker (secondary encoding)
STY = dict(lidar_net=("#2a78d6", "o", "LiDAR net"), lidar_geometric=("#eb6834", "s", "LiDAR geometric"),
           fused_net=("#1baf7a", "^", "Fused net"), radar_net=("#eda100", "D", "Radar net"),
           radar_picker=("#e87ba4", "v", "Radar picker"), varied_trained_net=("#008300", "P", "LiDAR net, varied-trained"))
STY["single_vehicle_net"] = (STY["lidar_net"][0], "o", "LiDAR net, single-vehicle")
INK, MUTED = "#0b0b0b", "#52514e"
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.5, "lines.linewidth": 1.4,
                     "lines.markersize": 4, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False})


class Reg:
    """Every number written to an asset goes through here; the manifest is re-checked by trace_check.py."""
    def __init__(self): self.items, self.cache, self.skipped = [], {}, []

    def has(self, k): return os.path.exists(os.path.join(ROOT, J[k]))

    def get(self, k, path):
        if k not in self.cache: self.cache[k] = json.load(open(os.path.join(ROOT, J[k]), encoding="utf8"))
        v = self.cache[k]
        for p in path: v = v[p]
        return v

    def v(self, target, k, path, fmt="{:.2f}", op=None, path2=None, scale=1.0):
        x = self.get(k, path)
        if op == "half_diff": x = (x - self.get(k, path2)) / 2
        x = x * scale; s = fmt.format(x)
        if s.startswith("-") and float(s) == 0: s = s[1:]
        self.items.append(dict(kind="value", target=target, src=J[k], path=list(path), op=op, path2=path2 and list(path2), scale=scale, fmt=fmt, text=s))
        return s

    def key(self, target, k, path, text):
        self.get(k, path); self.items.append(dict(kind="key", target=target, src=J[k], path=list(path), text=text)); return text

    def claim(self, target, k, path, text, lo, hi):
        """Rounded or interval wording approved by the authors; trace_check verifies lo <= banked value <= hi."""
        x = self.get(k, path); assert lo <= x <= hi, (text, x)
        self.items.append(dict(kind="claim", target=target, src=J[k], path=list(path), text=text, lo=lo, hi=hi)); return text

    def ticks(self, target, fig):
        fig.canvas.draw()
        for ax in fig.axes:
            for t in ax.get_xticklabels() + ax.get_yticklabels():
                if t.get_text(): self.items.append(dict(kind="tick", target=target, text=t.get_text()))


R = Reg()
mean_of = lambda c: c["mean"] if isinstance(c, dict) else c


def save(fig, name):
    R.ticks(name, fig); fig.savefig(os.path.join(FIG, name), bbox_inches="tight"); plt.close(fig)


def mtag(f, M=None): return W[f] + ("M" + W[M] if M else "")


# ============================================================== macros
def macros():
    L = ["% D-033 canonical macros v2 (AUTO-GENERATED by scripts/paper_v2/build_assets.py; do not hand-edit)."]
    def add(name, text):
        assert re.fullmatch(r"[A-Za-z]+", name), name; L.append(f"\\newcommand{{\\{name}}}{{{text}}}")
    t = "canonical_macros_v2.tex"; NMc = dict(radar_picker="RadarPicker", lidar_geometric="LidarGeo", radar_net="RadarNet", lidar_net="LidarNet", fused_net="FusedNet")
    for m, nm in NMc.items():
        for f in FR:
            for M in MS: add(f"Loss{nm}{mtag(f, M)}", R.v(t, "b", ["tables", f"{m}|{f}|{M}|all", "mean"]))
    for f in FR:
        add(f"SweepRef{W[f]}", R.v(t, "b", ["tables", f"sweep263|{f}|all"]))
        for M in (8, 16):
            c = ["primary", "cells", f"{f}|{M}"]
            for part, nm in (("mean", ""), ("lo", "Lo"), ("hi", "Hi")): add(f"PrimDelta{nm}{mtag(f, M)}", R.v(t, "b", c + ["bootstrap", part]))
            add(f"PrimHolmP{mtag(f, M)}", R.v(t, "b", c + ["p_t_holm"], "{:.1e}"))
        add(f"FocusLidarNet{mtag(f, 8)}", R.v(t, "b", ["far_field_only", f"lidar_net|{f}|8|all", "delta_focus", "mean"]))
        add(f"FocusLidarNet{mtag(f, 64)}", R.v(t, "b", ["far_field_only", f"lidar_net|{f}|64|all", "delta_focus", "mean"]))
        add(f"GenieFarFieldOnly{W[f]}", R.v(t, "b", ["far_field_only", f"genie_ff_only|{f}|all"]))
        add(f"ShareAdvPct{W[f]}", R.v(t, "nf", [str(f), "share_adv_ge3_all"], "{:.1f}", scale=100))
        add(f"FraunhoferM{W[f]}", R.v(t, "setup", ["frequencies", str(f), "fraunhofer_m"], "{:.1f}"))
    # D-034 A4: horizontal Euclidean error everywhere (quantile index 50 = median, 90 = p90 of position_error_cdf.json)
    for m, nm in (("lidar_net", "LidarNet"), ("lidar_geometric", "LidarGeo"), ("radar_net", "RadarNet"), ("radar_picker", "RadarPicker"), ("fused_net", "FusedNet")):
        R.key(t, "cdf", ["quantiles", 50], "50"); R.key(t, "cdf", ["quantiles", 90], "90")
        add(f"PosErr{nm}MedianCm", R.v(t, "cdf", ["standard", m, 50], "{:.1f}", scale=100))
        add(f"PosErr{nm}PNinetyCm", R.v(t, "cdf", ["standard", m, 90], "{:.1f}", scale=100))
    add("StressSixteenChLidarNetSixtyMEight", R.v(t, "b", ["stress", "lidar_16ch", "lidar_net", "60|8", "mean"]))
    add("StressSixteenChGeoSixtyMEight", R.v(t, "b", ["stress", "lidar_16ch", "lidar_geometric", "60|8", "mean"]))
    for d, dn in (("+0.1", "PointOne"), ("+0.2", "PointTwo"), ("+0.5", "PointFive")):
        add(f"OffsetPlus{dn}LidarNetSixtyMEight", R.v(t, "b", ["antenna_offset_error", d, "lidar_net", "60|8", "mean"]))
    for s, sn in (("radar_net", "RadarNet"), ("lidar_net", "LidarNet"), ("fused_net", "FusedNet")):
        add(f"Params{sn}", R.v(t, "cost", [s, "parameters"], "{:,.0f}").replace(",", "{,}"))
        add(f"InfGpuMs{sn}", R.v(t, "cost", [s, "inference_ms_cuda"], "{:.1f}")); add(f"InfCpuMs{sn}", R.v(t, "cost", [s, "inference_ms_cpu"], "{:.0f}"))
    if R.has("c1"):
        for f in FR:
            for M in (8, 16):
                c = ["headline", "cells", f"{f}|{M}"]
                for part, nm in (("mean", ""), ("lo", "Lo"), ("hi", "Hi")): add(f"VarDelta{nm}{mtag(f, M)}", R.v(t, "c1", c + ["bootstrap", part]))
                for ts, tn in (("varied", "OnVaried"), ("standard", "OnStandard")):
                    for m, nm in (("lidar_geometric", "Geo"), ("single_vehicle_net", "SingleNet"), ("varied_trained_net", "VariedNet")):
                        add(f"C{nm}{tn}{mtag(f, M)}", R.v(t, "c1", ["tables", f"{ts}|{m}|{f}|{M}|all", "mean"]))
        for m, nm in (("lidar_geometric", "Geo"), ("single_vehicle_net", "SingleNet"), ("varied_trained_net", "VariedNet")):
            add(f"CPosErr{nm}OnVariedCm", R.v(t, "c1", ["position_error", f"varied|{m}", "all", "euclid", "median"], "{:.1f}", scale=100))
    else: R.skipped.append("C1 macros (c1.json missing)")
    if R.has("c2"):
        for s in R.get("c2", []):
            sc = W[int(s[2:])] if int(s[2:]) in W else "Eight"
            for K in (1, 3):
                add(f"RealNetTop{W[K]}Pct{sc}", R.v(t, "c2", [s, "network", f"top{K}_acc", "mean"], "{:.1f}", scale=100))
                for b, bn in (("most_common", "MostCommon"), ("one_nn", "OneNN"), ("geometric", "Geo")):
                    if b in R.get("c2", [s, "baselines"]): add(f"Real{bn}Top{W[K]}Pct{sc}", R.v(t, "c2", [s, "baselines", b, f"top{K}_acc"], "{:.1f}", scale=100))
    else: R.skipped.append("C2 macros (c2.json missing)")
    L.append("% Phase 5 (main_rev.tex), from scripts/paper_v2/rev_assets.py")
    for name, text in rev_assets.macro_list(R): add(name, text)
    names = [re.match(r"\\newcommand\{\\(\w+)\}", x).group(1) for x in L if x.startswith("\\newcommand")]
    assert len(names) == len(set(names)), sorted({n for n in names if names.count(n) > 1})
    open(os.path.join(OUT, "canonical_macros_v2.tex"), "w").write("\n".join(L) + "\n")


# ============================================================== tables
def wtab(name, body): open(os.path.join(TAB, name), "w").write(body)


def tab_setup():
    t = "tab_setup.tex"; g = lambda path, fmt="{:g}": R.v(t, "setup", path, fmt)
    rows = [("Array", f"ULA, {g(['array','elements'])} elements, half-wavelength spacing, height {g(['array','height_m'])} m"),
            ("Carriers", f"{R.key(t,'setup',['frequencies','60'],'60')} and {R.key(t,'setup',['frequencies','140'],'140')} GHz; "
                         f"$d_F$ = {g(['frequencies','60','fraunhofer_m'],'{:.1f}')} / {g(['frequencies','140','fraunhofer_m'],'{:.1f}')} m"),
            ("Codebook", f"{g(['codebook','angles'])} angles $\\times$ {g(['codebook','rings'])} rings = {g(['codebook','size'])} beams; reference sweep {g(['codebook','sweep_reference_beams'])} beams"),
            ("Users", f"{g(['users','total'])} drawn; distance {g(['users','distance_min_m'])}--{g(['users','distance_max_m'])} m, angle $\\pm${g(['users','angle_max_deg'])}$^\\circ$, "
                      f"antenna height {g(['users','antenna_height_m'])} m, {g(['users','reflections_min'])}--{g(['users','reflections_max'])} reflections"),
            ("Split", f"train {g(['users','split','train'])} / validation {g(['users','split','val'])} / test {g(['users','split','test'])}; {g(['users','guard_dropped'])} guard-dropped"),
            ("LiDAR", f"{g(['lidar','channels'])} channels, {g(['lidar','elevation_min_deg'])} to {g(['lidar','elevation_max_deg'])}$^\\circ$, {g(['lidar','azimuth_step_deg'])}$^\\circ$ azimuth, "
                      f"range noise {g(['lidar','range_noise_m'],'{:.2f}')} m, dropout {g(['lidar','dropout'],'{:.0%}').replace('%','\\%')}, height {g(['lidar','sensor_height_m'])} m"),
            ("BEV grid", f"{g(['lidar','bev_cell_m'])} m cells, {g(['lidar','bev_cells_x'])} $\\times$ {g(['lidar','bev_cells_y'])}"),
            ("Vehicle", f"{g(['lidar','body_length_m'])} $\\times$ {g(['lidar','body_width_m'])} m body, antenna {g(['lidar','antenna_offset_m'])} m behind center"),
            ("Radar", f"{g(['radar','carrier_ghz'])} GHz, {g(['radar','virtual_elements'])} virtual elements, {g(['radar','samples'])} samples $\\times$ {g(['radar','chirps'])} chirps, "
                      f"{g(['radar','vehicle_scatterers'])} vehicle + {g(['radar','clutter'])} clutter reflectors"),
            ("Training", f"{R.key(t,'setup',['training','optimizer'],'AdamW')}, lr {g(['training','lr'])}, weight decay {g(['training','weight_decay'])}, "
                         f"{g(['training','epochs'])} epochs, batch {g(['training','batch'])}, {g(['training','seeds'])} seeds")]
    body = "\\begin{table}[t]\\centering\\caption{Simulation setup.}\\label{tab:setup}\n\\small\\begin{tabular}{@{}lp{6.2cm}@{}}\\toprule\n"
    body += "\n".join(f"{a} & {b} \\\\" for a, b in rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n"
    wtab(t, body)


def tab_main():
    t = "tab_main.tex"; NM = [("radar_picker", "Radar picker"), ("lidar_geometric", "LiDAR geometric"), ("radar_net", "Radar net"), ("lidar_net", "LiDAR net"), ("fused_net", "Fused net")]
    hdr = " & ".join(R.key(t, "b", ["tables", f"lidar_net|60|{M}|all"], str(M)) for M in MS)
    body = ("\\begin{table*}[t]\\centering\\caption{Loss vs.\\ the genie beam (dB), all test users; networks: mean $\\pm$ half-width of the 95\\% CI over seeds.}\\label{tab:main}\n"
            "\\small\\begin{tabular}{@{}l" + "c" * 8 + "@{}}\\toprule\n & \\multicolumn{4}{c}{" + R.key(t, "b", ["d_F_m", "60"], "60") + " GHz, $M$} & \\multicolumn{4}{c}{"
            + R.key(t, "b", ["d_F_m", "140"], "140") + " GHz, $M$} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n & " + hdr + " & " + hdr + " \\\\\\midrule\n")
    for m, nm in NM:
        cells = []
        for f in FR:
            for M in MS:
                c = ["tables", f"{m}|{f}|{M}|all"]; s = R.v(t, "b", c + ["mean"])
                if "lo" in R.get("b", c): s += " $\\pm$ " + R.v(t, "b", c + ["hi"], op="half_diff", path2=c + ["lo"])
                cells.append(s)
        body += f"{nm} & " + " & ".join(cells) + " \\\\\n"
    body += "\\midrule Reference sweep & \\multicolumn{4}{c}{" + R.v(t, "b", ["tables", "sweep263|60|all"]) + "} & \\multicolumn{4}{c}{" + R.v(t, "b", ["tables", "sweep263|140|all"]) + "} \\\\\n"
    body += "LiDAR net $-$ geometric & " + " & ".join(
        (R.v(t, "b", ["primary", "cells", f"{f}|{M}", "bootstrap", "mean"]) + " [" + R.v(t, "b", ["primary", "cells", f"{f}|{M}", "bootstrap", "lo"]) + ", "
         + R.v(t, "b", ["primary", "cells", f"{f}|{M}", "bootstrap", "hi"]) + "]") if M in (8, 16) else "" for f in FR for M in MS) + " \\\\\n"
    body += "\\bottomrule\\end{tabular}\\end{table*}\n"; wtab(t, body)


def tab_varied():
    t = "tab_varied.tex"
    if not R.has("c1"): R.skipped.append(t); return
    NM = [("lidar_geometric", "LiDAR geometric"), ("single_vehicle_net", "LiDAR net, single vehicle"), ("varied_trained_net", "LiDAR net, varied-trained")]
    body = ("\\begin{table*}[t]\\centering\\caption{Varied vehicles: loss vs.\\ the genie beam (dB) and horizontal position error (cm). Varied test set: antenna position on the car unknown; "
            "standard test set: identical vehicles, antenna position known. Networks: mean over seeds.}\\label{tab:varied}\n\\small\\begin{tabular}{@{}ll" + "c" * 8 + "@{}}\\toprule\n"
            " & & \\multicolumn{2}{c}{" + R.key(t, "c1", ["subset_sizes", "60"], "60") + " GHz} & \\multicolumn{2}{c}{" + R.key(t, "c1", ["subset_sizes", "140"], "140") + " GHz} & "
            "adv$\\geq$" + R.key(t, "c1", ["subset_sizes", "60", "adv_ge3"], "3") + "\\,dB & $\\geq$" + R.key(t, "c1", ["subset_sizes", "60", "d_ge_2m"], "2") + "\\,m & \\multicolumn{2}{c}{error (cm)} \\\\\n"
            "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){9-10}\nTest set & Method & $M$=" + R.key(t, "c1", ["tables", "varied|lidar_geometric|60|8|all"], "8") + " & $M$="
            + R.key(t, "c1", ["tables", "varied|lidar_geometric|60|16|all"], "16") + " & $M$=" + R.key(t, "c1", ["tables", "varied|lidar_geometric|140|8|all"], "8") + " & $M$="
            + R.key(t, "c1", ["tables", "varied|lidar_geometric|140|16|all"], "16") + " & \\multicolumn{2}{c}{" + R.key(t, "c1", ["subset_sizes", "60"], "60") + " GHz, $M$="
            + R.key(t, "c1", ["tables", "varied|lidar_geometric|60|8|adv_ge3"], "8") + "} & median & p" + R.key(t, "c1", ["position_error", "varied|lidar_geometric", "all", "euclid", "p90"], "90") + " \\\\\\midrule\n")
    for ts, tn in (("varied", "Varied"), ("standard", "Standard")):
        for m, nm in NM:
            row = [R.v(t, "c1", ["tables", f"{ts}|{m}|{f}|{M}|all", "mean"]) for f in FR for M in (8, 16)]
            row += [R.v(t, "c1", ["tables", f"{ts}|{m}|60|8|{k}", "mean"]) for k in ("adv_ge3", "d_ge_2m")]
            row += [R.v(t, "c1", ["position_error", f"{ts}|{m}", "all", "euclid", q], "{:.1f}", scale=100) for q in ("median", "p90")]
            body += f"{tn if m == 'lidar_geometric' else ''} & {nm} & " + " & ".join(row) + " \\\\\n"
        body += "\\midrule\n" if ts == "varied" else ""
    body += "\\bottomrule\\end{tabular}\\end{table*}\n"; wtab(t, body)


def tab_stress():
    t = "tab_stress.tex"; ST = R.get("b", ["stress"])
    LBL = dict(lidar_32ch="LiDAR, 32 channels", lidar_16ch="LiDAR, 16 channels", lidar_drop30="LiDAR, 30\\% dropout", lidar_noise5cm="LiDAR, 5 cm noise",
               radar_10dB="Radar, 10 dB", radar_0dB="Radar, 0 dB", fused_radar_removed="Fused, radar removed", fused_lidar_removed="Fused, LiDAR removed")
    MN = dict(lidar_geometric="LiDAR geometric", lidar_net="LiDAR net", fused_net="Fused net", radar_net="Radar net", radar_picker="Radar picker")
    body = ("\\begin{table}[t]\\centering\\caption{Stress tests on frozen models: loss vs.\\ the genie beam (dB), all test users, and median position error.}\\label{tab:stress}\n"
            "\\small\\begin{tabular}{@{}llcccc@{}}\\toprule\nSetting & Method & " + R.key(t, "b", ["d_F_m", "60"], "60") + ", $M$=" + R.key(t, "b", ["tables", "lidar_net|60|8|all"], "8")
            + " & " + R.key(t, "b", ["d_F_m", "60"], "60") + ", $M$=" + R.key(t, "b", ["tables", "lidar_net|60|64|all"], "64") + " & " + R.key(t, "b", ["d_F_m", "140"], "140")
            + ", $M$=" + R.key(t, "b", ["tables", "lidar_net|140|8|all"], "8") + " & error (m) \\\\\\midrule\n")
    for st, row in ST.items():
        lbl = LBL[st]
        for tok in re.findall(r"\d+", lbl): R.key(t, "b", ["stress", st], tok)
        for j, (m, c) in enumerate(row.items()):
            vals = [R.v(t, "b", ["stress", st, m, k, "mean"]) for k in ("60|8", "60|64", "140|8")] + [R.v(t, "b", ["stress", st, m, "err_median_m"], "{:.3f}")]
            body += (lbl if j == 0 else "") + f" & {MN[m]} & " + " & ".join(vals) + " \\\\\n"
    body += "\\bottomrule\\end{tabular}\\end{table}\n"; wtab(t, body)


def tab_cost():
    t = "tab_cost.tex"; v = lambda p, fmt="{:.1f}": R.v(t, "cost", p, fmt)
    body = ("\\begin{table}[t]\\centering\\caption{Cost per frame (batch 1, median ms; GPU: " + R.key(t, "cost", ["hardware", "gpu"], "laptop GPU")
            + "). Preprocessing: point cloud or radar cube to BEV.}\\label{tab:cost}\n\\small\\begin{tabular}{@{}lrcccc@{}}\\toprule\n"
            "Method & Parameters & \\multicolumn{2}{c}{Preprocessing} & \\multicolumn{2}{c}{Inference} \\\\\n & & GPU & CPU & GPU & CPU \\\\\\midrule\n")
    for s, nm, pre in (("radar_net", "Radar net", "r"), ("lidar_net", "LiDAR net", "l")):
        p = (["radar_preprocess_ms", "cuda"], ["radar_preprocess_ms", "cpu"]) if pre == "r" else (["lidar_bev_ms", "gpu_torch"], ["lidar_bev_ms", "cpu_numpy"])
        body += f"{nm} & {v([s, 'parameters'], '{:,.0f}').replace(',', '{,}')} & {v(p[0])} & {v(p[1])} & {v([s, 'inference_ms_cuda'])} & {v([s, 'inference_ms_cpu'], '{:.0f}')} \\\\\n"
    body += (f"Fused net & {v(['fused_net', 'parameters'], '{:,.0f}').replace(',', '{,}')} & {v(['lidar_bev_ms', 'gpu_torch'])} + {v(['radar_preprocess_ms', 'cuda'])} & "
             f"{v(['lidar_bev_ms', 'cpu_numpy'])} + {v(['radar_preprocess_ms', 'cpu'])} & {v(['fused_net', 'inference_ms_cuda'])} & {v(['fused_net', 'inference_ms_cpu'], '{:.0f}')} \\\\\n")
    body += f"LiDAR geometric & -- & -- & -- & -- & {v(['geometric_estimator_cpu_ms'])} \\\\\n"
    body += f"Radar picker & -- & {v(['radar_preprocess_ms', 'cuda'])} & {v(['radar_preprocess_ms', 'cpu'])} & -- & {v(['radar_picker_cpu_ms'])} \\\\\n"
    body += "\\bottomrule\\end{tabular}\\end{table}\n"; wtab(t, body)


def tab_realdata():
    t = "tab_realdata.tex"
    if not R.has("c2"): R.skipped.append(t); return
    body = ("\\begin{table*}[t]\\centering\\caption{DeepSense 6G test splits (whole sequences held out): top-$K$ accuracy (\\%), power loss vs.\\ the best beam (dB, mean), "
            "and the top-1 beam-change rate between consecutive frames (\\%). Network: mean $\\pm$ half-width of the 95\\% CI over seeds"
            + ("; for the cross-validated scenarios, over runs (one run = one seed across all folds)" if R.has("p4a") else "") + ".}\\label{tab:realdata}\n"
            "\\resizebox{\\textwidth}{!}{\\begin{tabular}{@{}ll" + "c" * 7 + "@{}}\\toprule\nScenario & Method & top-" + "& top-".join(R.key(t, "c2", [s0, "network", f"top{K}_acc"], str(K)) + " " for K, s0 in
            zip((1, 3, 5, 8), [next(iter(R.get("c2", [])))] * 4)) + "& loss, $K$=" + R.key(t, "c2", [next(iter(R.get("c2", []))), "network", "loss1_mean_db"], "1")
            + " & loss, $K$=" + R.key(t, "c2", [next(iter(R.get("c2", []))), "network", "loss3_mean_db"], "3") + " & change \\\\\\midrule\n")
    NMB = dict(most_common="Most common beam", one_nn="1-NN, LiDAR features", geometric="LiDAR geometric")
    for s in R.get("c2", []):
        sn = R.key(t, "c2", [s, "scenario"], s[2:]) + (" (V2V)" if s == "ds36" else " (V2I)") + ", $G$=" + R.v(t, "c2", [s, "test_sequences"], "{:.0f}")
        net = [s, "network"]; cell = lambda k, sc=100.0, fmt="{:.1f}": R.v(t, "c2", net + [k, "mean"], fmt, scale=sc) + " $\\pm$ " + R.v(t, "c2", net + [k, "hi"], fmt, op="half_diff", path2=net + [k, "lo"], scale=sc)
        body += f"{sn} & LiDAR net & " + " & ".join([cell(f"top{K}_acc") for K in (1, 3, 5, 8)] + [cell(f"loss{K}_mean_db", 1.0, "{:.2f}") for K in (1, 3)] + [cell("beam_change_rate")]) + " \\\\\n"
        for b, bn in NMB.items():
            if b not in R.get("c2", [s, "baselines"]): continue
            bb = [s, "baselines", b]
            body += f" & {bn} & " + " & ".join([R.v(t, "c2", bb + [f"top{K}_acc"], "{:.1f}", scale=100) for K in (1, 3, 5, 8)] + [R.v(t, "c2", bb + [f"loss{K}_mean_db"]) for K in (1, 3)]
                                               + [R.v(t, "c2", bb + ["beam_change_rate"], "{:.1f}", scale=100)]) + " \\\\\n"
        body += f" & Ground truth & \\multicolumn{{6}}{{c}}{{}} & {R.v(t, 'c2', [s, 'ground_truth_beam_change_rate'], '{:.1f}', scale=100)} \\\\\n"
        body += "\\midrule\n" if (s != list(R.get("c2", []))[-1] or R.has("p4a")) else ""
    if R.has("p4a"):
        body += "\\multicolumn{9}{@{}l}{\\emph{Unseen scenarios, grouped sequence cross-validation (each sequence tested once)}} \\\\\n"
        for s in R.get("p4a", []):
            sn = R.key(t, "p4a", [s, "scenario"], s[2:]) + (" (V2I, day)" if s == "ds32" else " (V2I, night)") + ", $G$=" + R.v(t, "p4a", [s, "G"], "{:.0f}")
            net = [s, "network"]; cell = lambda k, sc=100.0, fmt="{:.1f}": R.v(t, "p4a", net + [k, "mean"], fmt, scale=sc) + " $\\pm$ " + R.v(t, "p4a", net + [k, "hi"], fmt, op="half_diff", path2=net + [k, "lo"], scale=sc)
            body += f"{sn} & LiDAR net & " + " & ".join([cell(f"top{K}_acc") for K in (1, 3, 5, 8)] + [cell(f"loss{K}_mean_db", 1.0, "{:.2f}") for K in (1, 3)] + [cell("beam_change_rate")]) + " \\\\\n"
            for b, bn in (("most_common", "Most common beam"), ("one_nn", "1-NN, LiDAR features")):
                bb = [s, "baselines", b]
                body += f" & {bn} & " + " & ".join([R.v(t, "p4a", bb + [f"top{K}_acc"], "{:.1f}", scale=100) for K in (1, 3, 5, 8)] + [R.v(t, "p4a", bb + [f"loss{K}_mean_db"]) for K in (1, 3)]
                                                   + [R.v(t, "p4a", bb + ["beam_change_rate"], "{:.1f}", scale=100)]) + " \\\\\n"
            body += f" & Ground truth & \\multicolumn{{6}}{{c}}{{}} & {R.v(t, 'p4a', [s, 'ground_truth_beam_change_rate'], '{:.1f}', scale=100)} \\\\\n"
            body += "\\midrule\n" if s != list(R.get("p4a", []))[-1] else ""
    body += "\\bottomrule\\end{tabular}}\\end{table*}\n"; wtab(t, body)


def tab_realdata_cv_cmp():
    """D-036 A: network minus baseline on DeepSense 32-34 (5-fold sequence CV), with G next to every CI."""
    t = "tab_realdata_cv_cmp.tex"
    if not R.has("p4a"): R.skipped.append(t); return
    body = ("\\begin{table*}[t]\\centering\\caption{Unseen DeepSense 6G scenarios (grouped sequence cross-validation): network (run mean) minus baseline, frame-pooled. "
            "First bracket: sequence-cluster bootstrap 95\\% CI; second: cluster-robust $t$-interval, both over all $G$ sequences. Top-1 in percentage points (higher is better); "
            "losses in dB (lower is better). Learned: runs whose final training loss is below 95\\% of the label-prior entropy.}\\label{tab:realdata_cv_cmp}\n"
            "\\resizebox{\\textwidth}{!}{\\begin{tabular}{@{}lllccc@{}}\\toprule\nScenario & $G$ & Baseline & $\\Delta$ top-1 (pp) & $\\Delta$ loss, $K$=1 (dB) & $\\Delta$ loss, $K$=3 (dB) \\\\\\midrule\n")
    for s in R.get("p4a", []):
        first = True
        for b, bn in (("most_common", "Most common beam"), ("one_nn", "1-NN, LiDAR features")):
            row = (R.key(t, "p4a", [s, "scenario"], s[2:]) + " (learned " + R.v(t, "p4a", [s, "learned_count"], "{:.0f}") + "/" + R.v(t, "p4a", [s, "runs"], "{:.0f}") + ")" if first else "") + " & "
            row += (R.v(t, "p4a", [s, "G"], "{:.0f}") if first else "") + f" & {bn}"
            for k, sc, fmt in (("top1_acc", 100.0, "{:.1f}"), ("loss1_db", 1.0, "{:.2f}"), ("loss3_db", 1.0, "{:.2f}")):
                c = [s, "baselines", b, "network_minus_baseline", k]
                row += (" & " + R.v(t, "p4a", c + ["mean"], fmt, scale=sc) + " [" + R.v(t, "p4a", c + ["boot_lo"], fmt, scale=sc) + ", " + R.v(t, "p4a", c + ["boot_hi"], fmt, scale=sc)
                        + "] [" + R.v(t, "p4a", c + ["t_lo"], fmt, scale=sc) + ", " + R.v(t, "p4a", c + ["t_hi"], fmt, scale=sc) + "]")
            body += row + " \\\\\n"; first = False
        body += "\\midrule\n" if s != list(R.get("p4a", []))[-1] else ""
    body += "\\bottomrule\\end{tabular}}\\end{table*}\n"; wtab(t, body)


B_MODELS = (("multicar_net", "LiDAR net, multi-car-trained"), ("single_vehicle_net", "LiDAR net, single-vehicle (frozen)"),
            ("varied_trained_net", "LiDAR net, varied-trained (frozen)"), ("lidar_geometric", "LiDAR geometric (frozen)"))


def tab_multicar():
    """D-036 B: multi-car scenes, motion-compensated, sigma = 3 m, all test users."""
    t = "tab_multicar.tex"
    if not R.has("p4b"): R.skipped.append(t); return
    ci = lambda c: R.v(t, "p4b", c + ["mean"]) + "\\,[" + R.v(t, "p4b", c + ["lo"]) + ", " + R.v(t, "p4b", c + ["hi"]) + "]"
    pr = R.get("p4b", ["primary"])
    body = ("\\begin{table*}[t]\\centering\\caption{Multi-car scenes (user car plus " + R.key(t, "p4b", ["scenes", "K_o_counts", "0"], "0") + "--" + R.key(t, "p4b", ["scenes", "K_o_counts", "5"], "5") + " other vehicles, varied user car), GPS association with $\\sigma$ = "
            + R.key(t, "p4b", ["association", "3"], "3") + " m, two-frame motion compensation: mean loss vs.\\ genie (dB) with 95\\% CI, all "
            + R.v(t, "p4b", ["n_test"], "{:.0f}") + " test users. Association rule per model chosen on validation. Primary read (pre-registered): multi-car-trained net at "
            + R.key(t, "p4b", ["tables", "multicar_net|3|60|32|10|all"], "60") + " GHz, $M$=" + R.key(t, "p4b", ["tables", "multicar_net|3|60|32|10|all"], "32") + ", $v$=10 m/s: "
            + ci(["primary", "net"]) + " dB vs.\\ sweep " + ci(["primary", "sweep"]) + " dB, " + ("matches" if pr["matches_sweep_in_traffic"] else "does not match")
            + " the sweep in traffic. The channel model has no blockage by other vehicles (" + R.v(t, "p4b", ["radio_blockage", "blocked_fraction"], "{:.1f}", scale=100)
            + "\\% of test users have another vehicle on the array-to-antenna line), so all results, including the sweep, are optimistic for those users.}\\label{tab:multicar}\n"
            "\\resizebox{\\textwidth}{!}{\\begin{tabular}{@{}ll" + "c" * 8 + "@{}}\\toprule\n & & \\multicolumn{4}{c}{" + R.key(t, "p4b", ["tables", "multicar_net|3|60|8|0|all"], "60")
            + " GHz} & \\multicolumn{4}{c}{" + R.key(t, "p4b", ["tables", "multicar_net|3|140|8|0|all"], "140") + " GHz} \\\\\n\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}\n$v$ (m/s) & Method & "
            + " & ".join("$M$=" + R.key(t, "p4b", ["tables", f"multicar_net|3|60|{M}|0|all"], str(M)) for _ in FR for M in MS) + " \\\\\\midrule\n")
    for v in (0, 10, 20):
        vs = R.key(t, "p4b", ["tables", f"multicar_net|3|60|8|{v}|all"], str(v))
        for i, (m, nm) in enumerate(B_MODELS):
            body += (vs if i == 0 else "") + " & " + nm + " (" + R.get("p4b", ["chosen_rule", m]) + ") & " + " & ".join(ci(["tables", f"{m}|3|{f}|{M}|{v}|all"]) for f in FR for M in MS) + " \\\\\n"
        body += " & Sweep & " + " & ".join("\\multicolumn{4}{c}{" + ci(["sweep263", f"{f}|{v}|all"]) + "}" for f in FR) + " \\\\\n"
        body += "\\midrule\n" if v != 20 else ""
    body += "\\bottomrule\\end{tabular}}\\end{table*}\n"; wtab(t, body)


def tab_multicar_scene():
    """D-036 B: association, occlusion, radio blockage, and loss by traffic (primary condition)."""
    t = "tab_multicar_scene.tex"
    if not R.has("p4b"): R.skipped.append(t); return
    body = ("\\begin{table*}[t]\\centering\\caption{Multi-car test scenes. Top: association success (selected cluster holds at least half of the user car's returns) and "
            "radio blockage (another vehicle on the array-to-antenna line; not in the channel model). Bottom: mean loss (dB) at the primary condition by number of other "
            "vehicles $K_o$ and by LiDAR occlusion of the user car.}\\label{tab:multicar_scene}\n\\small\\begin{tabular}{@{}l" + "c" * 6 + "@{}}\\toprule\n")
    body += ("Association success, $\\sigma$=" + R.key(t, "p4b", ["association", "1"], "1") + " m / " + R.key(t, "p4b", ["association", "3"], "3") + " m & \\multicolumn{6}{l}{"
             + R.v(t, "p4b", ["association", "1", "success_rate"], "{:.1f}", scale=100) + "\\% / " + R.v(t, "p4b", ["association", "3", "success_rate"], "{:.1f}", scale=100) + "\\%} \\\\\n")
    body += "$K_o$ & " + " & ".join(R.key(t, "p4b", ["scenes", "K_o_counts", str(k)], str(k)) for k in range(6)) + " \\\\\n"
    body += "Test users & " + " & ".join(R.v(t, "p4b", ["scenes", "K_o_counts", str(k)], "{:.0f}") for k in range(6)) + " \\\\\n"
    body += "Radio-blocked (\\%) & " + " & ".join(R.v(t, "p4b", ["radio_blockage", "by_K_o", str(k)], "{:.1f}", scale=100) for k in range(6)) + " \\\\\\midrule\n"
    for m, nm in B_MODELS:
        body += nm + " & " + " & ".join(R.v(t, "p4b", ["tables", f"{m}|3|60|32|10|K_o={k}", "mean"]) for k in range(6)) + " \\\\\n"
    body += "Sweep & " + " & ".join(R.v(t, "p4b", ["sweep263", f"60|10|K_o={k}", "mean"]) for k in range(6)) + " \\\\\\midrule\n"
    occ = [c for c in ("visible", "partly_occluded", "fully_occluded") if f"60|10|{c}" in R.get("p4b", ["sweep263"])]
    body += "Occlusion & " + " & ".join(c.replace("_", " ") + " (" + R.v(t, "p4b", ["subset_sizes", c], "{:.0f}") + ")" for c in occ) + " & \\multicolumn{" + str(6 - len(occ)) + "}{c}{} \\\\\n"
    for sg in ("1", "3"):
        body += ("Association success (\\%), $\\sigma$=" + R.key(t, "p4b", ["association", sg], sg) + " m & " + " & ".join(R.v(t, "p4b", ["association", sg, "by_occlusion", c], "{:.1f}", scale=100) for c in occ)
                 + " & \\multicolumn{" + str(6 - len(occ)) + "}{c}{} \\\\\n")
    for m, nm in B_MODELS:
        body += nm + " & " + " & ".join(R.v(t, "p4b", ["tables", f"{m}|3|60|32|10|{c}", "mean"]) for c in occ) + " & \\multicolumn{" + str(6 - len(occ)) + "}{c}{} \\\\\n"
    body += "\\bottomrule\\end{tabular}\\end{table*}\n"; wtab(t, body)


def tab_realdata_cmp():
    """D-034 A6: paired real-data comparisons with the number of test sequences G next to every CI;
    cluster-robust t-interval added where the A6 coverage check switched the rule (G small)."""
    t = "tab_realdata_cmp.tex"
    if not R.has("a6b"): R.skipped.append(t); return
    A = R.get("a6b", []); NMB = dict(most_common="Most common beam", one_nn="1-NN, LiDAR features", geometric="LiDAR geometric")
    body = ("\\begin{table*}[t]\\centering\\caption{DeepSense 6G test splits: network (20-seed mean) minus baseline, frame-pooled. Brackets: 95\\% sequence-cluster "
            "bootstrap CI over the $G$ held-out test sequences; second line ($t$): cluster-robust $t$-interval with $G-1$ degrees of freedom, reported where the "
            "coverage check found the bootstrap under-covering. Top-1 in percentage points (higher is better); losses in dB (lower is better).}\\label{tab:realdata_cmp}\n"
            "\\small\\begin{tabular}{@{}lllccc@{}}\\toprule\nScenario & $G$ & Baseline & $\\Delta$ top-" + R.key(t, "a6b", ["ds8", "cells", "most_common|top1_acc"], "1")
            + " (pp) & $\\Delta$ loss, $K$=" + R.key(t, "a6b", ["ds8", "cells", "most_common|loss1_db"], "1") + " (dB) & $\\Delta$ loss, $K$="
            + R.key(t, "a6b", ["ds8", "cells", "most_common|loss3_db"], "3") + " (dB) \\\\\\midrule\n")
    keys = list(A); ms = [("top1_acc", 100.0, "{:.1f}"), ("loss1_db", 1.0, "{:.2f}"), ("loss3_db", 1.0, "{:.2f}")]
    for s in keys:
        sn = R.key(t, "c2", [s, "scenario"], s[2:]) + (" (V2V)" if s == "ds36" else " (V2I)"); g = R.v(t, "a6b", [s, "G"], "{:.0f}"); first = True
        for b, bn in NMB.items():
            if f"{b}|top1_acc" not in A[s]["cells"]: continue
            c = lambda k, q, sc, fmt: R.v(t, "a6b", [s, "cells", f"{b}|{k}", q], fmt, scale=sc)
            body += (f"{sn if first else ''} & {g if first else ''} & {bn} & "
                     + " & ".join(f"{c(k, 'mean', sc, fm)} [{c(k, 'boot_lo', sc, fm)}, {c(k, 'boot_hi', sc, fm)}]" for k, sc, fm in ms) + " \\\\\n")
            if R.get("a6b", [s, "report_t"]):
                body += " & & \\quad $t$ & " + " & ".join(f"[{c(k, 't_lo', sc, fm)}, {c(k, 't_hi', sc, fm)}]" for k, sc, fm in ms) + " \\\\\n"
            first = False
        body += "\\midrule\n" if s != keys[-1] else ""
    body += "\\bottomrule\\end{tabular}\\end{table*}\n"; wtab(t, body)


D_METHODS = [("lidar_net", "LiDAR net"), ("fused_net", "Fused net"), ("lidar_geometric", "LiDAR geometric"), ("varied_trained_net", "LiDAR net, varied-trained"),
             ("codeword_classifier", "Direct codeword classifier"), ("one_nn_lidar", "1-NN, LiDAR"), ("radar_net", "Radar net"),
             ("radar_ensemble3", "Radar net, 3-model ensemble"), ("radar_picker", "Radar picker"), ("one_nn_radar", "1-NN, radar")]


def tab_baselines():
    """D-034 B1/B2/B5/B6: added baselines on the standard test set and the fresh test set (evaluated once)."""
    t = "tab_baselines.tex"
    if not R.has("d"): R.skipped.append(t); return
    cols = [(st, f, M) for st in ("test", "fresh") for f in FR for M in (8, 16)]
    body = ("\\begin{table*}[t]\\centering\\caption{Mean loss vs.\\ genie (dB, all users) on the standard test set and on a fresh test set of new users drawn in the "
            "test blocks with a new seed (evaluated once). Networks: mean over seeds; shape chosen on validation. Last row: the reference sweep.}\\label{tab:baselines}\n"
            "\\small\\begin{tabular}{@{}l" + "c" * len(cols) + "@{}}\\toprule\n & \\multicolumn{4}{c}{Standard test set} & \\multicolumn{4}{c}{Fresh test set} \\\\\n"
            "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\nMethod & " + " & ".join(R.key(t, "d", ["tables", f"{st}|lidar_net|{f}|{M}|all"], str(f)) + " GHz, $M$=" + R.key(t, "d", ["tables", f"{st}|lidar_net|{f}|{M}|all"], str(M)) for st, f, M in cols) + " \\\\\\midrule\n")
    for m, nm in D_METHODS:
        body += nm + " & " + " & ".join(R.v(t, "d", ["tables", f"{st}|{m}|{f}|{M}|all", "mean"]) for st, f, M in cols) + " \\\\\n"
    body += ("Reference sweep (" + R.key(t, "d", ["tables", "test|sweep263|60|263|all"], "263") + " beams) & "
             + " & ".join(R.v(t, "d", ["tables", f"{st}|sweep263|{f}|263|all", "mean"]) for st, f, M in cols) + " \\\\\n")
    body += "\\bottomrule\\end{tabular}\\end{table*}\n"; wtab(t, body)


def tab_fixed_shape():
    """D-034 B3: validation-chosen sweep shape vs the fixed 'top M/8 angles x 8 rings' shape (standard test set, 60 GHz)."""
    t = "tab_fixed_shape.tex"
    if not R.has("d"): R.skipped.append(t); return
    body = ("\\begin{table}[t]\\centering\\caption{Standard test set, " + R.key(t, "d", ["tables", "test|lidar_net|60|8|all"], "60") + " GHz, mean loss vs.\\ genie (dB): "
            "sweep shape chosen on validation vs.\\ a fixed shape of the top $M/8$ angles $\\times$ all " + R.key(t, "setup", ["codebook", "rings"], "8") + " rings.}\\label{tab:fixed_shape}\n"
            "\\small\\begin{tabular}{@{}lcccc@{}}\\toprule\nMethod & \\multicolumn{2}{c}{$M$=" + R.key(t, "d", ["tables", "test|lidar_net|60|8|all"], "8") + "} & \\multicolumn{2}{c}{$M$="
            + R.key(t, "d", ["tables", "test|lidar_net|60|16|all"], "16") + "} \\\\\n & chosen & fixed & chosen & fixed \\\\\\midrule\n")
    for m, nm in D_METHODS:
        if f"{m}|60|8" not in R.get("d", ["fixed_shape_baseline_test"]): continue
        body += nm + " & " + " & ".join(R.v(t, "d", ["tables", f"test|{m}|60|{M}|all", "mean"]) + " & " + R.v(t, "d", ["fixed_shape_baseline_test", f"{m}|60|{M}", "mean"]) for M in (8, 16)) + " \\\\\n"
    body += "\\bottomrule\\end{tabular}\\end{table}\n"; wtab(t, body)


def tab_acq_time():
    """D-034 B4: acquisition time = M x T_beam + sensor frame age + processing, vs the reference sweep."""
    t = "tab_acq_time.tex"
    if not R.has("b4"): R.skipped.append(t); return
    tb = "primary_120kHz_1sym"
    body = ("\\begin{table}[t]\\centering\\caption{Acquisition time (ms), $M$=" + R.key(t, "b4", ["rows", f"lidar_net|{tb}|8"], "8") + ", $T_\\mathrm{beam}$ = one OFDM symbol with normal CP at "
            + R.key(t, "b4", ["T_beam_us", tb], "120") + " kHz (" + R.v(t, "b4", ["T_beam_us", tb]) + " $\\mu$s). Latency adds the sensor frame age: LiDAR at "
            + R.key(t, "b4", ["sensor_latency_s", "lidar"], "10") + " Hz (mean " + R.v(t, "b4", ["sensor_latency_s", "lidar", "mean"], "{:.0f}", scale=1000) + ", worst "
            + R.v(t, "b4", ["sensor_latency_s", "lidar", "worst"], "{:.0f}", scale=1000) + " ms), radar (mean " + R.v(t, "b4", ["sensor_latency_s", "radar", "mean"], "{:.0f}", scale=1000)
            + ", worst " + R.v(t, "b4", ["sensor_latency_s", "radar", "worst"], "{:.0f}", scale=1000) + " ms). Processing measured on one laptop GPU, batch 1.}\\label{tab:acq_time}\n"
            "\\small\\begin{tabular}{@{}lcccc@{}}\\toprule\nMethod & air & processing & latency, mean & latency, worst \\\\\\midrule\n")
    for m, nm in D_METHODS:
        if m == "varied_trained_net": continue
        k = ["rows", f"{m}|{tb}|8"]
        body += nm + " & " + " & ".join(R.v(t, "b4", k + [q], "{:.3f}" if q == "air_ms" else "{:.1f}") for q in ("air_ms", "processing_ms", "latency_mean_ms", "latency_worst_ms")) + " \\\\\n"
    body += ("Reference sweep (" + R.key(t, "d", ["tables", "test|sweep263|60|263|all"], "263") + " beams) & " + R.v(t, "b4", ["sweep263", tb, "air_ms"], "{:.3f}") + " & -- & "
             + R.v(t, "b4", ["sweep263", tb, "air_ms"], "{:.1f}") + " & " + R.v(t, "b4", ["sweep263", tb, "air_ms"], "{:.1f}") + " \\\\\n")
    body += "\\bottomrule\\end{tabular}\\end{table}\n"; wtab(t, body)


# ============================================================== figures
def legend_top(fig, ax, ncol):
    h, l = ax.get_legend_handles_labels(); fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=ncol, handlelength=1.8, columnspacing=1.2)


def fig_loss_vs_beams():
    name = "fig_loss_vs_beams.pdf"; fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)
    for ax, f in zip(axs, FR):
        for m in ("radar_picker", "radar_net", "lidar_geometric", "fused_net", "lidar_net"):
            c, mk, nm = STY[m]; cs = [R.get("b", ["tables", f"{m}|{f}|{M}|all"]) for M in MS]
            y = np.array([x["mean"] for x in cs]); ax.plot(MS, y, color=c, marker=mk, label=nm)
            if "lo" in cs[0]: ax.fill_between(MS, [x["lo"] for x in cs], [x["hi"] for x in cs], color=c, alpha=0.18, lw=0)
        ref = R.get("b", ["tables", f"sweep263|{f}|all"]); ax.axhline(ref, color=MUTED, ls="--", lw=1.0, label="Reference sweep (all angles)")
        ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(MS, [str(M) for M in MS]); ax.minorticks_off()
        ax.set_yticks([0.1, 0.3, 1, 3, 10, 30], ["0.1", "0.3", "1", "3", "10", "30"]); ax.set_xlabel("Beams swept, $M$")
        ax.set_title(R.key(name, "b", ["d_F_m", str(f)], str(f)) + " GHz")
    axs[0].set_ylabel("Loss vs. genie (dB)"); legend_top(fig, axs[0], 6); save(fig, name)


def fig_required_accuracy():
    name = "fig_required_accuracy.pdf"; E = R.get("e23", []); sig = ["sigma0.02", "sigma0.05", "sigma0.1", "sigma0.2", "sigma0.5", "sigma1"]
    xerr = np.array([R.get("a4", ["e2_euclidean", s, "euclid_median_m"]) for s in sig])   # D-034 A4: Euclidean
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    for f, ls in ((60, "-"), (140, "--")):
        req = []
        for M in MS:
            y = np.array([E["freqs"][str(f)][s][str(M)]["test_mean"] for s in sig])
            k = np.where(y >= 1.0)[0]
            if len(k) == 0: req.append(np.nan); continue
            k = k[0]
            req.append(xerr[0] if k == 0 else 10 ** np.interp(1.0, [y[k - 1], y[k]], np.log10([xerr[k - 1], xerr[k]])))
        ax.plot(MS, np.array(req) * 100, color=INK, ls=ls, marker="o", label=f"Required for 1 dB, {R.key(name, 'e23', ['freqs', str(f)], str(f))} GHz")
    for m in ("lidar_net", "lidar_geometric", "radar_net", "radar_picker"):
        a = R.get("cdf", ["standard", m, 50]) * 100
        ax.axhline(a, color=STY[m][0], lw=1.2, label=f"Achieved: {STY[m][2]}")
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(MS, [str(M) for M in MS]); ax.minorticks_off()
    ax.set_yticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"]); ax.set_xlabel("Beams swept, $M$"); ax.set_ylabel("Median position error (cm)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, handlelength=1.6, columnspacing=0.9); save(fig, name)


def fig_position_cdf():
    name = "fig_position_cdf.pdf"
    if not R.has("cdf"): R.skipped.append(name); return
    D = R.get("cdf", []); q = np.array(D["quantiles"]) / 100; fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)
    for ax, (ts, title) in zip(axs, (("standard", "Identical vehicles (antenna position known)"), ("varied", "Varied vehicles (antenna position unknown)"))):
        for m, v in D[ts].items():
            c, mk, nm = STY[m]; ax.plot(np.maximum(v, 1e-3) * 100, q, color=c, label=nm, ls="-" if m != "varied_trained_net" else "--")
        ax.set_xscale("log"); ax.set_xlim(0.3, 1000); ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"]); ax.minorticks_off()
        ax.set_xlabel("Horizontal position error (cm)"); ax.set_title(title)
    axs[0].set_ylabel("CDF"); legend_top(fig, axs[0], 6); save(fig, name)


def fig_varied_offset():
    name = "fig_varied_offset.pdf"
    if not R.has("c1"): R.skipped.append(name); return
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4)); ax = axs[0]
    for m in ("lidar_geometric", "single_vehicle_net", "varied_trained_net"):
        c, mk, nm = STY[m]; cs = [R.get("c1", ["tables", f"varied|{m}|60|{M}|all"]) for M in MS]
        ax.plot(MS, [x["mean"] for x in cs], color=c, marker=mk, label=nm + " (varied test)")
        if "lo" in cs[0]: ax.fill_between(MS, [x["lo"] for x in cs], [x["hi"] for x in cs], color=c, alpha=0.18, lw=0)
    ax.plot(MS, [R.get("c1", ["tables", f"standard|single_vehicle_net|60|{M}|all", "mean"]) for M in MS], color=STY["lidar_net"][0], ls=":", label="LiDAR net, identical vehicles")
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(MS, [str(M) for M in MS]); ax.minorticks_off(); ax.set_yticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
    ax.set_xlabel("Beams swept, $M$"); ax.set_ylabel("Loss vs. genie (dB)"); ax.set_title("(a) Varied vehicles, " + R.key(name, "c1", ["subset_sizes", "60"], "60") + " GHz", y=1.28); ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.6, columnspacing=0.8, fontsize=6.6)
    ax = axs[1]; O = R.get("b", ["antenna_offset_error"]); ds = sorted(O, key=float)
    for m in ("lidar_geometric", "lidar_net"):
        c, mk, nm = STY[m]
        for M, ls in ((8, "-"), (16, "--")):
            xs = [float(d) for d in ds] + [0.0]; ys = [O[d][m][f"60|{M}"]["mean"] for d in ds] + [R.get("b", ["tables", f"{m}|60|{M}|all", "mean"])]
            o = np.argsort(xs); ax.plot(np.array(xs)[o], np.array(ys)[o], color=c, marker=mk, ls=ls, label=f"{nm}, $M$={R.key(name, 'b', ['tables', f'{m}|60|{M}|all'], str(M))}")
    ax.set_xlabel("Antenna-offset error $\\delta$ (m)"); ax.set_ylabel("Loss vs. genie (dB)"); ax.set_title("(b) Antenna-offset error, " + R.key(name, "b", ["d_F_m", "60"], "60") + " GHz", y=1.28)
    ax.set_xticks([-0.5, -0.2, 0, 0.2, 0.5], ["-0.5", "-0.2", "0", "0.2", "0.5"]); ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.6, columnspacing=0.8, fontsize=6.6); fig.tight_layout(); save(fig, name)


def fig_stress():
    name = "fig_stress.pdf"; ST = R.get("b", ["stress"]); sets = ["nominal", "lidar_32ch", "lidar_16ch", "lidar_drop30", "lidar_noise5cm"]
    lab = dict(nominal="Nominal", lidar_32ch="32 channels", lidar_16ch="16 channels", lidar_drop30="30% dropout", lidar_noise5cm="5 cm noise")
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True); meth = ("lidar_geometric", "lidar_net", "fused_net"); w = 0.26
    for ax, M in zip(axs, (8, 64)):
        for j, m in enumerate(meth):
            ys = [R.get("b", ["tables", f"{m}|60|{M}|all", "mean"]) if s == "nominal" else ST[s][m][f"60|{M}"]["mean"] for s in sets]
            ax.bar(np.arange(len(sets)) + (j - 1) * w, ys, w * 0.92, color=STY[m][0], label=STY[m][2], edgecolor="white", linewidth=0.6,
                   hatch=["", "///", "..."][j])
        tl = []
        for s in sets:
            for tok in re.findall(r"\d+", lab[s]): R.key(name, "b", ["stress", s], tok)
            tl.append(lab[s])
        ax.set_xticks(range(len(sets)), tl, rotation=20); ax.grid(axis="x", visible=False)
        ax.set_title(R.key(name, "b", ["d_F_m", "60"], "60") + " GHz, $M$=" + R.key(name, "b", ["tables", f"lidar_net|60|{M}|all"], str(M)))
    axs[0].set_ylabel("Loss vs. genie (dB)"); legend_top(fig, axs[0], 3); save(fig, name)


def fig_focus_value():
    name = "fig_focus_value.pdf"; FF = R.get("b", ["far_field_only"]); fig, axs = plt.subplots(2, 2, figsize=(7.0, 3.5), sharex=True)
    for r, (sub, st) in enumerate((("all", "all users"), ("adv_ge3", "users with adv $\\geq$ " + R.key(name, "b", ["subset_sizes", "60", "adv_ge3"], "3") + " dB"))):
        for cidx, f in enumerate(FR):
            ax = axs[r, cidx]
            for m in ("radar_picker", "radar_net", "lidar_geometric", "fused_net", "lidar_net"):
                c, mk, nm = STY[m]; ax.plot(MS, [FF[f"{m}|{f}|{M}|{sub}"]["delta_focus"]["mean"] for M in MS], color=c, marker=mk, label=nm)
            ax.axhline(FF[f"genie_ff_only|{f}|{sub}"], color=MUTED, ls="--", lw=1.0, label="Genie (upper bound)"); ax.axhline(0, color=MUTED, lw=0.6)
            ax.set_xscale("log", base=2); ax.set_xticks(MS, [str(M) for M in MS]); ax.minorticks_off()
            ax.set_title(R.key(name, "b", ["d_F_m", str(f)], str(f)) + " GHz, " + st)
            if r == 1: ax.set_xlabel("Beams swept, $M$")
            if cidx == 0: ax.set_ylabel("Range-focusing gain (dB)")
    legend_top(fig, axs[0, 0], 6); fig.tight_layout(); save(fig, name)


def fig_nearfield():
    name = "fig_nearfield_char.pdf"; N = R.get("nf", []); e = np.array(N["distance_bin_edges_m"]); fig, ax = plt.subplots(figsize=(3.5, 2.2))
    for f, ls in ((60, "-"), (140, "--")):
        ax.stairs(np.array(N[str(f)]["share_adv_ge3"]) * 100, e, color=INK, ls=ls, lw=1.4, label=R.key(name, "nf", [str(f)], str(f)) + " GHz")
    ax.set_xlabel("Horizontal distance to the array (m)"); ax.set_ylabel("Users with adv $\\geq$ " + R.key(name, "b", ["subset_sizes", "60", "adv_ge3"], "3") + " dB (%)")
    ax.set_xlim(1, 10); ax.legend(); save(fig, name)
    name = "fig_beam_ula.pdf"; Mp = R.get("map", []); x, y = np.array(Mp["x_m"]), np.array(Mp["y_m"])
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, k, tt in ((axs[0], "far_field", "(a) Far-field codeword"), (axs[1], "focused", "(b) Range-focused codeword")):
        im = ax.pcolormesh(x, y, np.array(Mp[k]).T, cmap="Blues", vmin=-20, vmax=0, shading="auto", rasterized=True)
        th = np.deg2rad(Mp["focus_angle_deg"]); r0 = Mp["focus_range_m"]
        ax.plot([r0 * np.cos(th)], [r0 * np.sin(th)], marker="x", color="#eb6834", ms=7, mew=1.6)
        ax.set_title(tt); ax.set_xlabel("x (m)"); ax.set_aspect("equal"); ax.grid(False)
    axs[0].set_ylabel("y (m), array axis")
    fs = (R.v(name, "map", ["frequency_ghz"], "{:.0f}") + " GHz, focus at " + R.v(name, "map", ["focus_range_m"], "{:.0f}") + " m, "
          + R.v(name, "map", ["focus_angle_deg"], "{:.0f}") + "°; 3 dB depth " + R.v(name, "map", ["depth_3db_min_m"], "{:.1f}") + "–" + R.v(name, "map", ["depth_3db_max_m"], "{:.1f}") + " m")
    fig.text(0.5, -0.02, fs, ha="center", va="top", fontsize=7, color=INK)
    cb = fig.colorbar(im, ax=axs, shrink=0.9, pad=0.02); cb.set_label("Gain rel. to peak (dB)")
    cb.set_ticks([-20, -15, -10, -5, 0]); cb.set_ticklabels(["-20", "-15", "-10", "-5", "0"]); save(fig, name)


# ============================================================== D-035 (sensor age and speed)
MOT_ROWS = [("lidar_net", "stale", "LiDAR net"), ("lidar_net", "comp", "LiDAR net, motion-compensated"),
            ("lidar_geometric", "stale", "LiDAR geometric"), ("lidar_geometric", "comp", "LiDAR geometric, motion-compensated")]


def _speeds(t):
    return [R.key(t, "m3e", ["speeds", k], str(v)) for k, v in enumerate(R.get("m3e", ["speeds"]))]


def tab_motion():
    t = "tab_motion.tex"
    if not R.has("m3e"): R.skipped.append(t); return
    V = R.get("m3e", ["speeds"]); sp = _speeds(t); n = len(V)
    body = ("\\begin{table*}[t]\\centering\\caption{Moving vehicle, standard test set, $M$=" + R.key(t, "m3e", ["tables", "test|lidar_net|stale|60|8|0|all"], "8")
            + ": mean loss vs.\\ genie (dB) when the car moves at speed $v$ along its heading between the LiDAR frame and the beam sweep. Delay $\\tau$ = LiDAR frame age, "
            "uniform over one frame period, plus processing (LiDAR net: mean " + R.v(t, "m3e", ["tau_ms", "lidar_net", "mean"], "{:.1f}") + " ms, 95th percentile "
            + R.v(t, "m3e", ["tau_ms", "lidar_net", "p95"], "{:.1f}") + " ms). Motion-compensated: position projected forward with the velocity from two consecutive LiDAR "
            "estimates of the same car. Reference sweep: beams chosen at the frame instant and used " + R.v(t, "m3e", ["sweep_time_ms"], "{:.2f}") + " ms later.}\\label{tab:motion}\n"
            "\\small\\begin{tabular}{@{}l" + "c" * (2 * n) + "@{}}\\toprule\n & \\multicolumn{" + str(n) + "}{c}{" + R.key(t, "m3e", ["tables", "test|lidar_net|stale|60|8|0|all"], "60")
            + " GHz, $v$ (m/s)} & \\multicolumn{" + str(n) + "}{c}{" + R.key(t, "m3e", ["tables", "test|lidar_net|stale|140|8|0|all"], "140") + " GHz, $v$ (m/s)} \\\\\n"
            "\\cmidrule(lr){2-" + str(n + 1) + "}\\cmidrule(lr){" + str(n + 2) + "-" + str(2 * n + 1) + "}\nMethod & " + " & ".join(sp + sp) + " \\\\\\midrule\n")
    for sub, st in (("all", "All users"), ("adv_ge3", "Users with near-field advantage $\\geq$ " + R.key(t, "b", ["subset_sizes", "60", "adv_ge3"], "3") + " dB")):
        body += f"\\multicolumn{{{2 * n + 1}}}{{@{{}}l}}{{\\emph{{{st}}}}} \\\\\n"
        for m, mode, nm in MOT_ROWS:
            body += nm + " & " + " & ".join(R.v(t, "m3e", ["tables", f"test|{m}|{mode}|{f}|8|{v}|{sub}", "mean"]) for f in FR for v in V) + " \\\\\n"
        body += "Reference sweep & " + " & ".join(R.v(t, "m3e", ["sweep263", f"{f}|{v}|{sub}"]) for f in FR for v in V) + " \\\\\n"
        body += "\\midrule\n" if sub == "all" else ""
    body += "\\bottomrule\\end{tabular}\\end{table*}\n"; wtab(t, body)


HL_SUBS = (("all", "all users"), ("adv_ge3", "adv. $\\geq$ 3 dB"), ("d_ge_2m", "$\\geq$ 2 m"))
HL_V = (0, 10, 20)


def headline_min_m(st, f, v):
    """Smallest M at which the compensated LiDAR net's mean loss (all users) is <= the upper end of the
    sweep's 95% CI at that speed (D-035 addendum); returns (M, cell key) or (None, None)."""
    hi = R.get("m3e2", ["sweep263_ci", f"{f}|{v}|all", "hi"])
    for M in MS:
        k = f"{st}|lidar_net|comp|{f}|{M}|{v}|all"
        if R.get("m3e2", ["tables", k, "mean"]) <= hi: return M, k
    return None, None


def tab_headline():
    """D-035 addendum: headline table, compensated methods vs the 263-beam sweep, from motion_v2.json."""
    t = "tab_headline.tex"
    if not R.has("m3e2"): R.skipped.append(t); return
    tb = "primary_120kHz_1sym"; ci = lambda c: (R.v(t, "m3e2", c + ["mean"]) + "\\,[" + R.v(t, "m3e2", c + ["lo"]) + ", " + R.v(t, "m3e2", c + ["hi"]) + "]")
    sw_air = R.v(t, "b4", ["sweep263", tb, "air_ms"])
    body = ("\\begin{table*}[t]\\centering\\caption{Headline comparison: mean loss vs.\\ genie (dB) with 95\\% CI, car moving at speed $v$ along its heading. "
            "Estimators are motion-compensated with the velocity from two consecutive LiDAR frames; delay = frame age plus processing (LiDAR net mean "
            + R.v(t, "m3e2", ["tau_ms", "lidar_net", "mean"], "{:.1f}") + " ms). CIs: networks, t-interval over " + R.v(t, "m3e2", ["tables", "test|lidar_net|comp|60|8|0|all", "n_runs"], "{:.0f}")
            + " seeds; geometric estimator and sweep, per-user bootstrap. Reference sweep: " + R.key(t, "d", ["tables", "test|sweep263|60|263|all"], "263")
            + " beams chosen at the frame instant (air time " + sw_air + " ms); its users and channels are the same for both test sets. "
            "Subsets: all " + R.key(t, "d", ["subset_sizes", "test", "60", "all"], "1193") + " users; near-field advantage $\\geq$ 3 dB ("
            + R.v(t, "m3e2", ["subset_sizes", "60"], "{:.0f}") + " users at 60 GHz, " + R.v(t, "m3e2", ["subset_sizes", "140"], "{:.0f}") + " at 140 GHz); range $\\geq$ 2 m ("
            + R.v(t, "d", ["subset_sizes", "test", "60", "d_ge_2m"], "{:.0f}") + " users). Pos.\\ err.: median horizontal residual position error at the sweep instant (cm).}\\label{tab:headline}\n"
            "\\resizebox{\\textwidth}{!}{\\begin{tabular}{@{}llc" + "c" * 12 + "@{}}\\toprule\n & & & "
            + " & ".join("\\multicolumn{4}{c}{" + nm + "}" for _, nm in HL_SUBS) + " \\\\\n"
            "\\cmidrule(lr){4-7}\\cmidrule(lr){8-11}\\cmidrule(lr){12-15}\n$v$ (m/s) & Method & Pos.\\ err. & "
            + " & ".join("$M$=" + R.key(t, "m3e2", ["tables", f"test|lidar_net|comp|60|{M}|0|all"], str(M)) for _ in HL_SUBS for M in MS) + " \\\\\n"
            " & air time (ms) & & " + " & ".join(R.v(t, "b4", ["rows", f"lidar_net|{tb}|{M}", "air_ms"], "{:.3f}") for _ in HL_SUBS for M in MS) + " \\\\\\midrule\n")
    rows = (("lidar_net", "LiDAR net, comp."), ("lidar_geometric", "LiDAR geometric, comp."))
    for st, stn in (("test", "Standard test set"), ("varied", "Varied test set")):
        for f in FR:
            body += "\\multicolumn{15}{@{}l}{\\emph{" + stn + ", " + R.key(t, "m3e2", ["tables", f"{st}|lidar_net|comp|{f}|8|0|all"], str(f)) + " GHz}} \\\\\n"
            for v in HL_V:
                vs = R.key(t, "m3e2", ["tables", f"{st}|lidar_net|comp|{f}|8|{v}|all"], str(v))
                for i, (m, nm) in enumerate(rows):
                    body += (vs if i == 0 else "") + " & " + nm + " & " + R.v(t, "m3e2", ["position_error", f"{st}|{m}|comp|{v}", "median"], "{:.1f}", scale=100) + " & "
                    body += " & ".join(ci(["tables", f"{st}|{m}|comp|{f}|{M}|{v}|{sub}"]) for sub, _ in HL_SUBS for M in MS) + " \\\\\n"
                body += " & Sweep (" + sw_air + " ms) & -- & " + " & ".join("\\multicolumn{4}{c}{" + ci(["sweep263_ci", f"{f}|{v}|{sub}"]) + "}" for sub, _ in HL_SUBS) + " \\\\\n"
            body += "\\midrule\n" if not (st == "varied" and f == FR[-1]) else ""
    body += "\\bottomrule\\end{tabular}}\n\n\\medskip\\small Smallest $M$ at which the compensated LiDAR net (all users) is within the sweep's 95\\% CI or better:\n\n"
    body += "\\begin{tabular}{@{}l" + "c" * len(HL_V) + "@{}}\\toprule\n$v$ (m/s) & " + " & ".join(R.key(t, "m3e2", ["speeds", list(R.get("m3e2", ["speeds"])).index(v)], str(v)) for v in HL_V) + " \\\\\\midrule\n"
    for st, stn in (("test", "Standard"), ("varied", "Varied")):
        for f in FR:
            cells = []
            for v in HL_V:
                M, k = headline_min_m(st, f, v)
                cells.append(R.key(t, "m3e2", ["tables", k], str(M)) if M else "none ($M\\leq$" + R.key(t, "m3e2", ["tables", f"{st}|lidar_net|comp|{f}|64|{v}|all"], "64") + ")")
            body += stn + ", " + R.key(t, "m3e2", ["tables", f"{st}|lidar_net|comp|{f}|8|0|all"], str(f)) + " GHz & " + " & ".join(cells) + " \\\\\n"
    body += "\\bottomrule\\end{tabular}\\end{table*}\n"; wtab(t, body)


def tab_motion_poserr():
    t = "tab_motion_poserr.tex"
    if not R.has("m3e"): R.skipped.append(t); return
    V = R.get("m3e", ["speeds"]); sp = _speeds(t)
    body = ("\\begin{table}[t]\\centering\\caption{Moving vehicle, standard test set: horizontal position error (cm, median / p90) at the sweep instant, "
            "and speed-estimate error (m/s, median) of the two-frame velocity.}\\label{tab:motion_poserr}\n"
            "\\small\\begin{tabular}{@{}l" + "c" * len(V) + "@{}}\\toprule\n$v$ (m/s) & " + " & ".join(sp) + " \\\\\\midrule\n")
    for m, mode, nm in MOT_ROWS:
        body += nm + " & " + " & ".join(R.v(t, "m3e", ["position_error", f"test|{m}|{mode}|{v}", "median"], "{:.1f}", scale=100) + " / "
                                       + R.v(t, "m3e", ["position_error", f"test|{m}|{mode}|{v}", "p90"], "{:.0f}", scale=100) for v in V) + " \\\\\n"
    body += "\\midrule\n"
    for m, nm in (("lidar_net", "Speed error, LiDAR net"), ("lidar_geometric", "Speed error, LiDAR geometric")):
        body += nm + " & " + " & ".join(R.v(t, "m3e", ["speed_error", f"test|{m}|{v}", "median"]) for v in V) + " \\\\\n"
    body += "\\bottomrule\\end{tabular}\\end{table}\n"; wtab(t, body)


def tab_realdata_visible():
    t = "tab_realdata_visible.tex"
    if not R.has("e3"): R.skipped.append(t); return
    body = ("\\begin{table*}[t]\\centering\\caption{Exploratory, post-hoc: DeepSense 6G scenario " + R.key(t, "e3", ["scenario"], "31")
            + " test frames, all frames vs.\\ frames where the receiving car is visible in the LiDAR (at least 3 returns within 2 m of its GPS-projected position; subset "
            "defined after the results were seen). Top-$K$ accuracy (\\%) and mean power loss (dB); network: mean $\\pm$ half-width of the 95\\% CI over seeds. "
            "Last two columns: network minus baseline, top-1 (pp), 95\\% sequence-cluster bootstrap and cluster-robust $t$ intervals over the $G$ test sequences.}\\label{tab:realdata_visible}\n"
            "\\small\\begin{tabular}{@{}llcccccc@{}}\\toprule\nFrames & Method & top-" + R.key(t, "e3", ["all", "network", "top1_acc"], "1") + " & top-"
            + R.key(t, "e3", ["all", "network", "top3_acc"], "3") + " & loss, $K$=" + R.key(t, "e3", ["all", "network", "loss1_mean_db"], "1") + " & loss, $K$="
            + R.key(t, "e3", ["all", "network", "loss3_mean_db"], "3") + " & $\\Delta$ top-1, bootstrap & $\\Delta$ top-1, $t$ \\\\\\midrule\n")
    NMB = dict(most_common="Most common beam", one_nn="1-NN, LiDAR features", geometric="LiDAR geometric")
    for sub, sn in (("all", "All"), ("visible", "Car visible")):
        lab = sn + " ($n$=" + R.v(t, "e3", [sub, "n"], "{:.0f}") + ", $G$=" + R.v(t, "e3", [sub, "G"], "{:.0f}") + ")"
        net = [sub, "network"]
        cell = lambda k, sc, fmt: R.v(t, "e3", net + [k, "mean"], fmt, scale=sc) + " $\\pm$ " + R.v(t, "e3", net + [k, "hi"], fmt, op="half_diff", path2=net + [k, "lo"], scale=sc)
        body += (lab + " & Network & " + " & ".join([cell("top1_acc", 100.0, "{:.1f}"), cell("top3_acc", 100.0, "{:.1f}"), cell("loss1_mean_db", 1.0, "{:.2f}"),
                                                    cell("loss3_mean_db", 1.0, "{:.2f}")]) + " & & \\\\\n")
        for b, bn in NMB.items():
            bb = [sub, "baselines", b]; c = bb + ["network_minus_baseline", "top1_acc"]
            ci = lambda lo, hi: "[" + R.v(t, "e3", c + [lo], "{:.1f}", scale=100) + ", " + R.v(t, "e3", c + [hi], "{:.1f}", scale=100) + "]"
            body += (" & " + bn + " & " + R.v(t, "e3", bb + ["top1_acc"], "{:.1f}", scale=100) + " & " + R.v(t, "e3", bb + ["top3_acc"], "{:.1f}", scale=100) + " & "
                     + R.v(t, "e3", bb + ["loss1_mean_db"]) + " & " + R.v(t, "e3", bb + ["loss3_mean_db"]) + " & " + ci("boot_lo", "boot_hi") + " & " + ci("t_lo", "t_hi") + " \\\\\n")
        body += "\\midrule\n" if sub == "all" else ""
    body += "\\bottomrule\\end{tabular}\\end{table*}\n"; wtab(t, body)


def fig_motion():
    name = "fig_motion.pdf"
    if not R.has("m3e"): R.skipped.append(name); return
    V = np.array(R.get("m3e", ["speeds"])); fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)
    for ax, f in zip(axs, FR):
        for m, mode, nm in MOT_ROWS:
            cs = [R.get("m3e", ["tables", f"test|{m}|{mode}|{f}|8|{v}|all"]) for v in V]; c, mk, _ = STY[m]
            ax.plot(V, [x["mean"] for x in cs], color=c, marker=mk, ls="-" if mode == "stale" else "--", label=nm)
            if mode == "stale" and m == "lidar_net": ax.fill_between(V, [x["lo"] for x in cs], [x["hi"] for x in cs], color=c, alpha=0.18, lw=0)
        ax.plot(V, [R.get("m3e", ["sweep263", f"{f}|{v}|all"]) for v in V], color=MUTED, ls=":", lw=1.2, label="Reference sweep")
        ax.set_yscale("log"); ax.minorticks_off(); ax.set_yticks([0.1, 0.3, 1, 3, 10, 30], ["0.1", "0.3", "1", "3", "10", "30"])
        xt = [v for v in V if v != 2]; ax.set_xticks(xt, [str(int(v)) for v in xt]); ax.set_xlabel("Vehicle speed, $v$ (m/s)")
        ax.set_title(R.key(name, "m3e", ["tables", f"test|lidar_net|stale|{f}|8|0|all"], str(f)) + " GHz, $M$=" + R.key(name, "m3e", ["tables", f"test|lidar_net|stale|{f}|8|0|all"], "8"))
    axs[0].set_ylabel("Loss vs. genie (dB)"); legend_top(fig, axs[0], 3); save(fig, name)


def main():
    for d in (FIG, TAB): os.makedirs(d, exist_ok=True)
    macros(); tab_setup(); tab_main(); tab_varied(); tab_stress(); tab_cost(); tab_realdata(); tab_realdata_cmp()
    tab_baselines(); tab_fixed_shape(); tab_acq_time(); tab_motion(); tab_motion_poserr(); tab_realdata_visible(); tab_headline(); tab_realdata_cv_cmp(); tab_multicar(); tab_multicar_scene()
    rev_assets.build(R, wtab, headline_min_m)
    fig_loss_vs_beams(); fig_required_accuracy(); fig_position_cdf(); fig_varied_offset(); fig_stress(); fig_focus_value(); fig_nearfield(); fig_motion()
    json.dump(dict(constants=sorted(CONST), items=R.items, skipped=R.skipped), open(os.path.join(OUT, "trace_manifest.json"), "w"), indent=1)
    print("items", len(R.items), "skipped", R.skipped)


if __name__ == "__main__":
    main()
