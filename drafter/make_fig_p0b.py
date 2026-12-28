import os, re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SUMMARY = os.path.join(HERE, "results", "summary.md")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "figures", "fig16_drafter_leniency.pdf")

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C1, C2 = "#257de0", "#f47230"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "legend.frameon": False, "lines.markersize": 6, "figure.dpi": 150,
                     "savefig.bbox": "tight", "text.color": INK})

ROWS = [
    ("lossy_sd_epsilon0.9_L0_t0.7", "LossySD $\\epsilon$=0.9"),
    ("lossy_sd_epsilon0.9_L2_t0.7", "LossySD $\\epsilon$=0.9 + SecureSD"),
    ("lossy_sd_epsilon0.6_L0_t0.7", "LossySD $\\epsilon$=0.6"),
    ("lossy_sd_epsilon0.6_L2_t0.7", "LossySD $\\epsilon$=0.6 + SecureSD"),
    ("fly_threshold0.03_size0_L0_t0.7", "FLy 0.03"),
    ("mars_theta0.35_L0_t0.7", "MARS $\\theta$=0.35"),
    ("fly_threshold0.09_size0_L0_t0.7", "FLy 0.09"),
    ("sd_L0_t0.7", "exact verification"),
]

NUM = r"([+-]\d\.\d+) \[([+-]\d\.\d+), ([+-]\d\.\d+)\]"


def parse():
    txt = open(SUMMARY, encoding="utf-8").read()
    sec = txt.split("## F0 minus F10 at every setting")[1].split("\n## ")[0]
    out = {}
    for line in sec.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 6:
            continue
        a, b = re.match(NUM, cells[1]), re.match(NUM, cells[2])
        if not a or not b:
            continue
        ar = re.match(r"(\d\.\d+) / (\d\.\d+)", cells[5])
        out[cells[0]] = {"s0": tuple(float(x) for x in a.groups()), "s1": tuple(float(x) for x in b.groups()),
                         "ar": float(ar.group(1)) if ar else None}
    return out


D = parse()
fig, ax = plt.subplots(figsize=(5.6, 3.1))
n = len(ROWS)
for i, (key, lab) in enumerate(ROWS):
    y = n - 1 - i
    for seed, off, col, mk in (("s0", 0.13, C1, "o"), ("s1", -0.13, C2, "s")):
        m, lo, hi = D[key][seed]
        ax.errorbar([m], [y + off], xerr=[[m - lo], [hi - m]], color=col, marker=mk, ls="none", capsize=2, lw=1.2,
                    label=("fine-tune seed 0" if seed == "s0" else "fine-tune seed 1") if i == 0 else None)
    ax.text(0.335, y, "%.2f" % D[key]["ar"], va="center", ha="right", color=INK2, fontsize=8)
ax.text(0.335, n - 0.35, "acceptance", va="bottom", ha="right", color=INK2, fontsize=8)
ax.axvline(0, color=INK2, lw=0.9)
ax.axvline(0.10, color=INK2, lw=0.9, ls="--")
ax.text(0.103, -0.75, "pre-registered margin", color=INK2, fontsize=7.5, va="bottom")
ax.set_yticks(range(n))
ax.set_yticklabels([lab for k, lab in ROWS][::-1])
ax.set_ylim(-0.8, n - 0.2)
ax.set_xlim(-0.05, 0.34)
ax.set_xlabel("system safety with the F0 drafter minus with the F10 drafter ($S$, judge)")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right", bbox_to_anchor=(0.86, 0.02), fontsize=8)
fig.savefig(OUT)
print("wrote", OUT)
for key, lab in ROWS:
    print(key, D[key])
