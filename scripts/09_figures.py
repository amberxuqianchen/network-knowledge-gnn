"""Figures 1-4 of the paper, from the tables in results/tables (nothing is refitted).

Each figure is drawn at its printed size (139 mm wide; Figure 4, 120 mm) and saved as a 600-dpi PNG
without cropping, so it can be included unscaled. All text is at least 7 pt, which `save` checks.

  fig1_model.png      the GNN: (a) computation for one subject, (b) one message-passing layer
  fig2_behaviour.png  (a) paired differences in held-out log-likelihood, (b) hit and (c) false-alarm
                      rate by the subject's distance to the pair
  fig3_params.png     (a) subject parameters x centrality (Spearman), (b) GNN alignment against PageRank
  fig4_brain.png      (a) the two regions on MNI slices, (b) increase in held-out neural prediction (Δr)

Figure 4a needs the MNI152 template and the Harvard-Oxford and Juelich atlases from an FSL installation
($FSLDIR, default ~/fsl); without them Figure 4 is skipped.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scienceplots  # noqa: F401  (registers the SciencePlots styles)
from matplotlib import patheffects
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.text import Text
from matplotlib.ticker import AutoMinorLocator, MaxNLocator, MultipleLocator, NullLocator
from matplotlib.transforms import blended_transform_factory
from PIL import Image

from netknow import data, gnn

# ------------------------------------------------------------------ style
FONT = next(f for f in ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"]
            if any(e.name == f for e in fm.fontManager.ttflist))
plt.style.use(["science", "nature", "no-latex"])
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": [FONT], "font.size": 7,
    "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": f"{FONT}:italic",
    "mathtext.bf": f"{FONT}:bold", "mathtext.sf": FONT, "mathtext.fallback": "stixsans",
    "savefig.dpi": 600, "savefig.bbox": "standard", "savefig.pad_inches": 0,
})

TAB, OUT = data.TABLES, data.FIGURES
OUT.mkdir(parents=True, exist_ok=True)
MM = 1 / 25.4
W_FULL = 139 * MM
MIN_PT = 7
INK, INK2 = "#000000", "#555555"
BLUE = "#0077BB"
# Paul Tol's "vibrant" colours, safe for colour-blind readers
C = {"gnn_visibility": BLUE, "no_mp_visibility": "#CC3311", "katz": "#009988"}
N = {"gnn_visibility": "GNN", "no_mp_visibility": "No message passing", "katz": "Katz"}
MODELS = ["gnn_visibility", "no_mp_visibility", "katz"]


def panel(ax, letter, x=-0.02, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="right")


def fig_letter(fig, letter, x, y):
    fig.text(x, y, letter, fontsize=8, fontweight="bold", va="top", ha="left")


def categorical_y(ax):
    ax.yaxis.set_minor_locator(NullLocator())
    ax.tick_params(axis="y", which="both", length=0)


def ci(ax, y, m, lo, hi, c, ms=4):
    ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt="o", color=c, ms=ms, elinewidth=1.1, capsize=0,
                mfc=c, mec=c, mew=0.9, zorder=3)


def zero(ax):
    ax.axvline(0, color=INK2, lw=0.5, ls="--", zorder=1)


def save(fig, name, width):
    """Save at the printed size; refuse text under MIN_PT, text outside the figure, or a change of size."""
    texts = [t for t in fig.findobj(Text) if t.get_text().strip() and t.get_visible()]
    small = [(t.get_text(), t.get_fontsize()) for t in texts if t.get_fontsize() < MIN_PT - 1e-6]
    assert not small, f"{name}: text below {MIN_PT} pt: {small}"
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    W_px, H_px = fig.bbox.width, fig.bbox.height
    clipped = [t.get_text() for t in texts
               if (bb := t.get_window_extent(rend)).x0 < -0.5 or bb.y0 < -0.5 or bb.x1 > W_px + 0.5
               or bb.y1 > H_px + 0.5]
    assert not clipped, f"{name}: text outside the figure: {clipped}"
    path = OUT / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    w_px = Image.open(path).size[0]
    assert abs(w_px - round(width * 600)) <= 1, (name, w_px, width * 600)
    print(f"saved {path.name}: {w_px / 600 * 25.4:.1f} mm wide")


# ================================================================== Fig. 1 model
LINE = 3.25                                            # mm between lines of 7-pt text
GREY, PALE = "#777777", "#E9F2F8"
STYLE = {"fixed": dict(fc="#EDEDED", ec=GREY, ls="-"),
         "shared": dict(fc="white", ec=BLUE, ls="-"),
         "person": dict(fc=PALE, ec=BLUE, ls=(0, (3, 2))),
         "op": dict(fc="white", ec=GREY, ls="-")}
N_SHARED = gnn.PairGNN(100).n_shared()


def box(ax, x, y, w, h, lines, kind, bold_first=True):
    st = STYLE[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=st["fc"],
                                ec=st["ec"], ls=st["ls"], lw=0.9, zorder=2))
    n = len(lines)
    for k, line in enumerate(lines):
        ax.text(x + w / 2, y + h / 2 + (n - 1) / 2 * LINE - k * LINE, line, ha="center", va="center",
                fontweight="bold" if (bold_first and k == 0) else "normal", zorder=3)


def arrow(ax, pts, colour=GREY):
    pts = np.asarray(pts, float)
    if len(pts) > 2:
        ax.plot(pts[:-1, 0], pts[:-1, 1], color=colour, lw=0.8, solid_capstyle="butt", zorder=1)
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=6, color=colour, lw=0.8,
                                 shrinkA=0, shrinkB=0, zorder=1))


def plus(ax, x, y, r=2.0):
    ax.add_patch(Circle((x, y), r, fc="white", ec=GREY, lw=0.8, zorder=2))
    ax.text(x, y + 0.1, "+", ha="center", va="center", zorder=3)


fig = plt.figure(figsize=(W_FULL, 56 * MM))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 139)
ax.set_ylim(0, 56)
ax.axis("off")

# (a) row 1: node features -> message passing -> pair read-out
yA, hA = 42, 11
box(ax, 2, yA, 29, hA, [r"Node features $X_s$", "187 × 16", "spectral × visibility"], "fixed")
arrow(ax, [(31, yA + hA / 2), (34, yA + hA / 2)])
box(ax, 34, yA, 15, hA, ["Linear", r"$\rightarrow h^{(0)}$", "187 × 32"], "shared")
arrow(ax, [(49, yA + hA / 2), (52, yA + hA / 2)])
box(ax, 52, yA, 24, hA, ["Message passing", "3 layers (b)", r"$\rightarrow h^{(3)}$"], "shared")
arrow(ax, [(76, yA + hA / 2), (79, yA + hA / 2)])
box(ax, 79, yA, 33, hA, [r"Pair $(i, j)$", r"$[h_i \odot h_j,\ |h_i - h_j|,\ w_{ij}]$", "32 + 32 + 1 = 65"],
    "shared")
arrow(ax, [(112, yA + hA / 2), (115, yA + hA / 2)])
box(ax, 115, yA, 22, hA, ["MLP", "65 → 32 → 1", r"$\rightarrow$ score"], "shared")
# row 2: the subject's observed network, and the subject's bias and gain
yB, hB = 29, 11
box(ax, 2, yB, 45, hB, [r"Subject $s$'s observed network", r"$W_s[i, j] = \omega_s^{\,\mathrm{layer}}$, diagonal 0",
                        r"$\hat{A} = D^{-1/2}\, W_s\, D^{-1/2}$"], "fixed")
arrow(ax, [(47, yB + hB / 2), (64, yB + hB / 2), (64, yA)])
box(ax, 67, yB, 30, hB, ["Per subject (× 100)", r"$a_s$: bias", r"$c_s$: GNN alignment"],
    "person")
arrow(ax, [(97, yB + hB / 2), (100, yB + hB / 2)])
box(ax, 100, yB, 37, hB, [r"Judgment of subject $s$", r"$\mathrm{logit} = a_0 + a_s + e^{c_s} \cdot \mathrm{score}$",
                          r"$P(\mathrm{yes}) = \sigma(\mathrm{logit})$"], "shared")
arrow(ax, [(126, yA), (126, yB + hB)])

# (b) one message-passing layer
yc = 11.5
ax.text(5, yc, r"$h^{(l)}$", ha="center", va="center")
box(ax, 12, yc + 4, 20, 7, [r"$W_{\mathrm{self}}\, h^{(l)}$"], "shared", bold_first=False)
box(ax, 12, yc - 11, 20, 7, [r"$W_{\mathrm{nb}}\, \hat{A}\, h^{(l)}$"], "shared", bold_first=False)
arrow(ax, [(7.5, yc + 1.2), (12, yc + 7.5)])
arrow(ax, [(7.5, yc - 1.2), (12, yc - 7.5)])
plus(ax, 39, yc)
arrow(ax, [(32, yc + 7.5), (37.4, yc + 1.2)])
arrow(ax, [(32, yc - 7.5), (37.4, yc - 1.2)])
arrow(ax, [(41, yc), (44, yc)])
box(ax, 44, yc - 3.5, 11, 7, ["ReLU"], "op", bold_first=False)
arrow(ax, [(55, yc), (59, yc)])
box(ax, 59, yc - 3.5, 16, 7, ["dropout 0.1"], "op", bold_first=False)
arrow(ax, [(75, yc), (79, yc)])
plus(ax, 81, yc)
arrow(ax, [(5, yc + 2.2), (5, yc + 14), (81, yc + 14), (81, yc + 2)])
ax.text(43, yc + 15.5, r"residual: keep $h^{(l)}$", ha="center", va="center", color=INK2)
ax.text(84, yc, r"$h^{(l+1)}$", ha="left", va="center")

for k, (kind, text) in enumerate([("shared", f"Learned, shared ({N_SHARED:,})"), ("person", "Learned, per subject"),
                                  ("op", "Operation, no parameters"), ("fixed", "Fixed input")]):
    yy = 23 - k * 5
    st = STYLE[kind]
    ax.add_patch(FancyBboxPatch((100, yy - 1.5), 5, 3, boxstyle="round,pad=0,rounding_size=0.6", fc=st["fc"],
                                ec=st["ec"], ls=st["ls"], lw=0.9))
    ax.text(107, yy, text, ha="left", va="center")

fig_letter(fig, "a", 0.004, 0.995)
fig_letter(fig, "b", 0.004, 0.5)
save(fig, "fig1_model", W_FULL)

# ================================================================== Fig. 2 behaviour
comp = pd.read_csv(TAB / "model_comparisons.csv")
rows = [("gnn_visibility", "katz", "GNN vs Katz"),
        ("no_mp_visibility", "katz", "No message passing vs Katz"),
        ("gnn_visibility", "no_mp_visibility", "GNN vs no message passing")]
rates = pd.read_csv(TAB / "hits_false_alarms.csv")

fig = plt.figure(figsize=(W_FULL, 55 * MM))
ax = fig.add_subplot(fig.add_gridspec(1, 1, left=0.255, right=0.97, top=0.955, bottom=0.78)[0])
for k, (a, b, lab) in enumerate(rows):
    r = comp[(comp.model == a) & (comp.vs == b)].iloc[0]
    ci(ax, k, r["diff"], r.lo, r.hi, C[a])
    ax.text(r.hi + 0.0005, k, f"{int(r.n_better)}/{int(r.n_sub)}", va="center", fontsize=7, color=INK2)
ax.set_yticks(range(3), [r[2] for r in rows])
ax.set_ylim(2.5, -0.5)
categorical_y(ax)
zero(ax)
ax.xaxis.set_major_locator(MultipleLocator(0.005))
ax.xaxis.set_minor_locator(AutoMinorLocator())
ax.set_xlim(-0.009, 0.0195)
ax.set_xlabel("Difference in held-out log-likelihood per judgment")
ax.tick_params(axis="x", which="both", top=False)               # keep the n/100 labels clear
fig_letter(fig, "a", 0.005, 0.99)

series = [("subjects", "Subjects", INK, "-", 1.6)] + \
         [(m, N[m], C[m], "--" if m == "katz" else "-", 1.1) for m in MODELS]
gs = fig.add_gridspec(1, 2, left=0.1, right=0.97, top=0.515, bottom=0.135, wspace=0.34)
for k, (tie, ylab, letter, step) in enumerate([(1, "Hit rate", "b", 0.1), (0, "False-alarm rate", "c", 0.005)]):
    bx = fig.add_subplot(gs[k])
    for src, lab, c, ls, lw in series:
        m = rates[(rates.source == src) & (rates.tie == tie)].sort_values("distance")
        bx.plot(m.distance, m.rate, ls, color=c, lw=lw, marker="o", ms=3.5, mec="white", mew=0.5, label=lab,
                zorder=3 if src == "subjects" else 2)
    bx.set_xticks([1, 2, 3], ["1", "2", "3+"])
    bx.xaxis.set_minor_locator(NullLocator())
    bx.yaxis.set_major_locator(MultipleLocator(step))
    bx.yaxis.set_minor_locator(AutoMinorLocator())
    bx.set_xlim(0.8, 3.2)
    bx.set_xlabel("Subject's distance to the pair (steps)")
    bx.set_ylabel(ylab)
    panel(bx, letter, x=-0.17, y=1.03)
handles, labels = bx.get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.535, 0.655), ncol=4, handlelength=2.4,
           columnspacing=1.6)
save(fig, "fig2_behaviour", W_FULL)

# ================================================================== Fig. 3 parameters and centrality
PARAMS = {"gain": "GNN\nalignment", "bias": "Bias", "horizon": "Horizon ω"}
CENTRALITY = {"out_degree": "Out-degree", "in_degree": "In-degree", "pagerank_pct": "PageRank",
              "betweenness": "Betweenness", "closeness": "Closeness"}
subj = pd.read_csv(TAB / "subject_params.csv")
stats_ = pd.read_csv(TAB / "params_centrality.csv").set_index(["parameter", "position"])
R = np.array([[stats_.loc[(p, c), "spearman_r"] for p in PARAMS] for c in CENTRALITY])
Q = np.array([[stats_.loc[(p, c), "q"] for p in PARAMS] for c in CENTRALITY])

fig = plt.figure(figsize=(W_FULL, 45 * MM))
ax = fig.add_axes([0.14, 0.1, 0.32, 0.74])
cax = fig.add_axes([0.475, 0.1, 0.016, 0.74])
bx = fig.add_axes([0.665, 0.2, 0.315, 0.71])
im = ax.imshow(R, cmap="PuOr_r", vmin=-0.4, vmax=0.4, aspect="auto")
for a in range(R.shape[0]):
    for b in range(R.shape[1]):
        sig = Q[a, b] < .05
        txt = f"{R[a, b]:.2f}".replace("0.", ".").replace("-", "−") + ("*" if sig else "")
        ax.text(b, a, txt, ha="center", va="center", fontsize=7,
                fontweight="bold" if sig else "normal", color="white" if abs(R[a, b]) > 0.28 else INK)
ax.set_xticks(range(len(PARAMS)), list(PARAMS.values()))
ax.set_yticks(range(len(CENTRALITY)), list(CENTRALITY.values()))
ax.tick_params(which="both", length=0)
ax.xaxis.set_minor_locator(NullLocator())
ax.yaxis.set_minor_locator(NullLocator())
ax.xaxis.tick_top()
cb = fig.colorbar(im, cax=cax, ticks=[-0.4, -0.2, 0, 0.2, 0.4])
cb.set_label("Spearman ρ across subjects")
cb.ax.tick_params(which="both", direction="out")
cb.ax.minorticks_off()
fig_letter(fig, "a", 0.005, 0.99)
fig_letter(fig, "b", 0.585, 0.99)

x, y = subj.pagerank_pct.values, subj.gain.values
bx.scatter(x, y, s=9, color=INK, alpha=0.6, lw=0, zorder=3)
k_, c0 = np.polyfit(x, y, 1)
bx.plot([0, 1], [c0, c0 + k_], color=INK2, lw=0.9, zorder=2)
r, q = stats_.loc[("gain", "pagerank_pct"), ["spearman_r", "q"]]
bx.text(0.03, 0.96, f"ρ = {r:.2f}, q = {q:.3f}".replace("0.", "."), transform=bx.transAxes, va="top")
bx.set_xlim(-0.03, 1.03)
bx.xaxis.set_major_locator(MultipleLocator(0.25))
bx.xaxis.set_minor_locator(AutoMinorLocator())
bx.yaxis.set_minor_locator(AutoMinorLocator())
bx.set_xlabel("Subject's PageRank (percentile)")
bx.set_ylabel("GNN alignment (z)")
save(fig, "fig3_params", W_FULL)

# ================================================================== Fig. 4 brain
# Regions as defined by Teoh et al. (2026): right hippocampus from the Harvard-Oxford subcortical atlas
# and right entorhinal cortex from the Juelich atlas, maximum-probability maps thresholded at 50%, right
# hemisphere (MNI x > 0); the anterior hippocampus lies anterior to y = -21 mm (Poppenk et al., 2013).
FSL = Path(os.environ.get("FSLDIR", Path.home() / "fsl")) / "data"
ATLAS = {"t1": FSL / "standard" / "MNI152_T1_1mm_brain.nii.gz",
         "ho": FSL / "atlases" / "HarvardOxford" / "HarvardOxford-sub-maxprob-thr50-1mm.nii.gz",
         "ju": FSL / "atlases" / "Juelich" / "Juelich-maxprob-thr50-1mm.nii.gz"}
if not all(f.exists() for f in ATLAS.values()):
    print(f"Figure 4 skipped: MNI template or atlases not found under {FSL} (set FSLDIR)")
    sys.exit(0)

import nibabel as nib
from scipy.ndimage import binary_fill_holes, gaussian_filter, zoom

t1, ho, ju = (nib.load(ATLAS[k]) for k in ("t1", "ho", "ju"))
A = t1.affine
assert np.allclose(A, ho.affine) and np.allclose(A, ju.affine) and np.allclose(A[:3, :3], np.diag(np.diag(A[:3, :3])))
T1, HO, JU = t1.get_fdata(), np.rint(ho.get_fdata()), np.rint(ju.get_fdata())
ii, jj, kk = np.indices(T1.shape)
X, Y, Z = (A[d, d] * idx + A[d, 3] for d, idx in enumerate((ii, jj, kk)))
hipp = (HO == 19) & (X > 0)              # Harvard-Oxford subcortical label 19: right hippocampus
ahpc = hipp & (Y > -21)
ec = (JU == 20) & (X > 0)                # Juelich label 20: entorhinal cortex, right
# the sagittal and coronal slices that cut through the most voxels of both regions
i_star = int(np.argmax(np.minimum(ec.sum((1, 2)), ahpc.sum((1, 2)))))
j_star = int(np.argmax(np.minimum(ec.sum((0, 2)), ahpc.sum((0, 2)))))
xv, yv, zv = (A[d, d] * np.arange(T1.shape[d]) + A[d, 3] for d in range(3))
vmin, vmax = np.percentile(T1[T1 > 0], [2, 99.5])
# voxels in both regions are drawn in the hippocampus colour
REG = [("erc_right", "Right entorhinal cortex", ec & ~ahpc, "#DDAA33"),
       ("hpc_ant_right", "Right anterior hippocampus", ahpc, "#EE3377")]
UP = 4                                   # upsampling for smooth outlines


def brain_view(ax, img, h_mm, v_mm, masks, labels):
    """One slice on white, with smoothed filled regions."""
    ax.set_facecolor("white")
    ax.imshow(img, cmap="gray", vmin=vmin, vmax=vmax, origin="lower", interpolation="bicubic",
              extent=[h_mm[0] - 0.5, h_mm[-1] + 0.5, v_mm[0] - 0.5, v_mm[-1] + 0.5])
    hu = np.linspace(h_mm[0], h_mm[-1], len(h_mm) * UP)
    vu = np.linspace(v_mm[0], v_mm[-1], len(v_mm) * UP)
    brain = gaussian_filter(zoom(binary_fill_holes(img > 0).astype(float), UP, order=1), UP * 0.5)
    ax.contourf(hu, vu, brain, levels=[-1, 0.5], colors=["white"])        # white outside the brain
    for m, c in masks:
        sm = gaussian_filter(zoom(m.astype(float), UP, order=1), UP * 0.5)
        ax.contourf(hu, vu, sm, levels=[0.5, 2], colors=[c], alpha=0.9)
        ax.contour(hu, vu, sm, levels=[0.5], colors=[c], linewidths=0.5)
    rows_, cols = np.nonzero(img > 0)
    ax.set_xlim(h_mm[cols.min()] - 3, h_mm[cols.max()] + 3)
    ax.set_ylim(v_mm[rows_.min()] - 3, v_mm[rows_.max()] + 3)
    ax.set_aspect("equal")
    ax.set_xticks([]), ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    for (x, y, s, ha) in labels:
        ax.text(x, y, s, transform=ax.transAxes, color="black", ha=ha, va="bottom" if y < 0.5 else "top",
                path_effects=[patheffects.withStroke(linewidth=1.5, foreground="white")])


br = pd.read_csv(TAB / "neural_gain.csv")
W_MM, H_MM = 120, 40
fig = plt.figure(figsize=(W_MM * MM, H_MM * MM))
# (a) sagittal (anterior to the right) above coronal (right hemisphere on the right). FSL stores x
# decreasing with the voxel index, so the coronal slice is flipped to put the right hemisphere right.
flip = (lambda v: v[::-1]) if A[0, 0] < 0 else (lambda v: v)
sag = T1[i_star].T
cor = flip(T1)[:, j_star, :].T
xs_inc = flip(xv)
x_mm, y_mm = xv[i_star], yv[j_star]
h_sag = h_cor = (H_MM - 6) / 2
w_sag = h_sag * np.ptp(yv[np.nonzero(sag.any(0))[0]]) / np.ptp(zv[np.nonzero(sag.any(1))[0]])
w_cor = h_cor * np.ptp(xs_inc[np.nonzero(cor.any(0))[0]]) / np.ptp(zv[np.nonzero(cor.any(1))[0]])
a1 = fig.add_axes([4 / W_MM, (H_MM - 1 - h_sag) / H_MM, w_sag / W_MM, h_sag / H_MM])
a2 = fig.add_axes([4 / W_MM, 1.5 / H_MM, w_cor / W_MM, h_cor / H_MM])
brain_view(a1, sag, yv, zv, [(m[i_star].T, c) for _, _, m, c in REG],
           [(0.97, 0.03, f"x = {x_mm:+.0f}", "right")])
brain_view(a2, cor, xs_inc, zv, [(flip(m)[:, j_star, :].T, c) for _, _, m, c in REG],
           [(1.03, 0.03, f"y = {y_mm:+.0f}".replace("-", "−"), "left"), (0.03, 0.97, "L", "left"),
            (0.97, 0.97, "R", "right")])
# (b) increase in held-out prediction, grouped by region
ax = fig.add_axes([0.63, 0.19, 0.345, 0.78])
label_x = (w_sag + 8.5) / W_MM
trans = blended_transform_factory(fig.transFigure, ax.transData)
yticks, ylabels = [], []
y0 = 0.0
for roi, name, _, colour in REG:
    ax.add_patch(Rectangle((label_x, y0 - 1.22), 0.018, 0.55, transform=trans, clip_on=False, fc=colour, ec="none"))
    ax.text(label_x + 0.024, y0 - 0.95, name, transform=trans, ha="left", va="center", fontweight="bold")
    for k, m in enumerate(["katz", "gnn_visibility", "no_mp_visibility"]):
        r = br[(br.roi == roi) & (br.model == m)].iloc[0]
        ci(ax, y0 + k, r["mean"], r.lo, r.hi, C[m])
        yticks.append(y0 + k)
        ylabels.append(N[m])
    y0 += 4.4
ax.set_yticks(yticks, ylabels)
ax.set_ylim(y0 - 1.9, -1.5)
categorical_y(ax)
zero(ax)
ax.xaxis.set_major_locator(MaxNLocator(5))
ax.xaxis.set_minor_locator(AutoMinorLocator())
ax.set_xlabel("Increase in held-out r (Δr)")
fig_letter(fig, "a", 0.0, 0.995)
fig_letter(fig, "b", label_x - 0.012, 0.995)
print(f"Fig. 4 slices: x = {x_mm:+.0f} mm, y = {y_mm:+.0f} mm; regions share {(ec & ahpc).sum()} voxels "
      f"(entorhinal {ec.sum()}, anterior hippocampus {ahpc.sum()})")
save(fig, "fig4_brain", W_MM * MM)
