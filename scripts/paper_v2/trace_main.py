"""Phase 5: check that the manuscript text contains no hand-typed result.

    python scripts/paper_v2/trace_main.py paper/main_rev.tex      # exit 1 on failure

1. Every macro used in the text must be defined in canonical_macros_v2.tex (checked against the
   banked JSONs by trace_check.py) or be a LaTeX command, and the macro file and the tables the
   manuscript inputs must be the generated ones (tables: identical after the font/placement rewrite of build_rev.sh).
2. Every numeric literal left in the text, outside comments, equations, graphics and references, must be a
   condition label or definition on the list below. Anything else fails.
"""
import glob, json, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); OUT = os.path.join(ROOT, "paper_assets_v2")
NUM = re.compile(r"(?<![A-Za-z\d.])\d+(?:\.\d+)?")
# (regular expression removed from the text, what it is)
LABELS = [(r"\b60\s*(?:and|/)\s*140~?\s*GHz", "carriers"), (r"\b(?:60|140)(?:~| )?GHz", "carrier"), (r"\$?(?:\\geq)?\$?\s?3~dB", "3 dB criterion"), (r"(?:about|than|of|within) 1~dB", "1 dB requirement"),
          (r"95\\%|95th|90th", "confidence level or percentile"), (r"\b(?:5|10|20)~m/s|0, 10, and 20~m/s|10 and 20~m/s", "tested speeds"), (r"\b(?:1--2|2--3|3--4|5--6)~m", "distance bins of the figure"),
          (r"\b2~m\b", "2 m subset"), (r"DeepSense~6G|\(6G\)|5G|6G", "name"), (r"top-[13]|1-NN", "name"), (r"p<0\.001", "reported threshold of a p-value"), (r"0 to \\KoMax", "empty road"), (r"\+7=", "seven finite rings"),
          (r"4\+?~?lanes", "")]


def main(path):
    s = open(path, encoding="utf8").read(); d = os.path.dirname(os.path.abspath(path)); fails = []
    defs = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}", open(os.path.join(OUT, "canonical_macros_v2.tex"), encoding="utf8").read()))
    same = lambda a, b: open(a, encoding="utf8").read() == open(b, encoding="utf8").read()
    if not same(os.path.join(d, "rev", "canonical_macros_v2.tex"), os.path.join(OUT, "canonical_macros_v2.tex")): fails.append("macro file differs from the generated one")
    strip = lambda x: re.sub(r"\\(?:small|footnotesize)\\begin\{tabular\}", r"\\begin{tabular}", x).replace("[!t]", "[t]")
    tabs = re.findall(r"\\input\{rev/tables/([a-z_]+)\.tex\}", s)
    for t in tabs:
        if strip(open(os.path.join(d, "rev", "tables", t + ".tex"), encoding="utf8").read()) != strip(open(os.path.join(OUT, "tables", t + ".tex"), encoding="utf8").read()): fails.append(f"{t}.tex differs from the generated table")
    rep = json.load(open(os.path.join(OUT, "trace_report.json")))
    if rep["verdict"] != "PASS": fails.append("trace_check.py did not pass")
    b = s[s.index("\\begin{abstract}"):s.index("\\section*{Reproducibility}")]
    b = re.sub(r"(?<!\\)%.*", "", b)
    for env in ("equation", "tikzpicture"): b = re.sub(r"\\begin\{%s\}.*?\\end\{%s\}" % (env, env), " ", b, flags=re.S)
    used = {m for m in re.findall(r"\\([A-Za-z]+)", b) if m in defs}
    b = re.sub(r"\\(?:label|ref|eqref|cite|includegraphics|input)(?:\[[^\]]*\])?\{[^}]*\}", " ", b)
    n = {}
    for rx, why in LABELS:
        b, k = re.subn(rx, " ", b); n[why] = n.get(why, 0) + k
    # inline mathematics of definitions: sub- and superscripts, 1/r, $z=0$, sums over indices
    b = re.sub(r"[_^]\{?-?[\w,]+\}?", " ", b); b = b.replace("$z=0$", " ").replace("1/r", " ").replace("$(0,0,", " ").replace("0.62\\sqrt", " ").replace("D=(N-1)", " ").replace("=(0,0,", " ").replace("(N-1)", " ").replace("/2$", "$").replace("$3\\sigma", "$\\sigma")
    for m in NUM.finditer(b): fails.append(f"hand-typed number '{m.group(0)}' in: ...{' '.join(b[max(0, m.start() - 60):m.end() + 30].split())}...")
    out = dict(file=os.path.basename(path), macros_used=len(used), tables_checked=len(tabs), condition_labels=n, failures=fails, verdict="PASS" if not fails else "FAIL")
    json.dump(out, open(os.path.join(OUT, "trace_main_report.json"), "w"), indent=1); print(json.dumps(out, indent=1)); sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main(sys.argv[1])
