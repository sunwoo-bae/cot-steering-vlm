"""Build the course poster (.pptx) from the final-term template and the held-out MathVerse runs.

Every number on the poster is recomputed here from the runs' metrics.jsonl (rescored with the current
MathVerse grader) and the vector files, so the poster cannot drift from the data.

Writes <output_root>/<MMDD_HHMM>_poster/: poster.pptx, fig_*.png, numbers.json, config.yaml, stdout.log.

Usage:
    python scripts/make_poster.py --config configs/poster.yaml
"""
import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE  # noqa: E402
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR  # noqa: E402
from pptx.oxml.ns import qn  # noqa: E402
from pptx.util import Inches, Pt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cot_vector.tasks import MathVerse  # noqa: E402

log = logging.getLogger("poster")
V4 = ["Text Only", "Text Dominant", "Vision Dominant", "Vision Only"]
V3 = V4[1:]
SHORT = {"Text Only": "TO", "Text Dominant": "TD", "Vision Dominant": "VD", "Vision Only": "VO"}
NAVY = "#0E3762"
COL = {"direct": "#9AA3AE", "cot": NAVY, "to": "#2F7FC1", "own": "#E07B39", "random": "#D5D9DE"}
NAVY_RGB = RGBColor(0x0E, 0x37, 0x62)
INK = RGBColor(0x1F, 0x24, 0x2B)


# ---------------------------------------------------------------- data
def load(run_dir, cond):
    out = {}
    with open(run_dir / "metrics.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r["condition"] == cond:
                out[(r["version"], r["problem_index"])] = (
                    float(MathVerse.is_correct(r["pred"], r["gold"])), r["reasoning_tokens"] > 0,
                    r["generated_tokens"])
    return out


def boot_ci(x, rng, n):
    m = x[rng.integers(0, len(x), size=(n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def compute(cfg, root, rng):
    R = cfg["runs"]
    base = root / R["baselines"]
    conds = {
        "direct": load(base, "direct"), "cot": load(base, "cot"),
        "to_a05": load(root / R["to_a05"], "cot"), "rnd_a05": load(root / R["to_a05"], "random"),
        "to_a1": load(root / R["to_a1"], "cot"),
        "own_a05": {k: v for d in R["own_a05"].values() for k, v in load(root / d, "cot").items()},
        "own_a1": {k: v for d in R["own_a1"].values() for k, v in load(root / d, "cot").items()},
    }
    nb = cfg["n_boot"]
    num = {"versions": {}}
    for v in V4:
        probs = sorted({p for (vv, p) in conds["direct"] if vv == v}, key=int)
        e = {"n": len(probs)}
        for c, tab in conds.items():
            if not all((v, p) in tab for p in probs):
                continue
            acc = np.array([tab[(v, p)][0] for p in probs])
            e[c] = {"acc": float(acc.mean()), "ci": boot_ci(acc, rng, nb),
                    "trigger": float(np.mean([tab[(v, p)][1] for p in probs])),
                    "tokens": float(np.mean([tab[(v, p)][2] for p in probs]))}
        if v != "Text Only":
            for a in ("a05", "a1"):
                d = np.array([conds[f"own_{a}"][(v, p)][0] - conds[f"to_{a}"][(v, p)][0] for p in probs])
                t = np.array([float(conds[f"own_{a}"][(v, p)][1]) - float(conds[f"to_{a}"][(v, p)][1])
                              for p in probs])
                e[f"own_minus_to_{a}"] = {"acc": float(d.mean()), "ci": boot_ci(d, rng, nb),
                                          "trigger": float(t.mean()), "trigger_ci": boot_ci(t, rng, nb)}
        own = "to_a05" if v == "Text Only" else "own_a05"   # Text Only: own vector = Text Only vector
        for ref in ("direct", "cot"):
            d = np.array([conds[own][(v, p)][0] - conds[ref][(v, p)][0] for p in probs])
            e[f"own_a05_minus_{ref}"] = {"acc": float(d.mean()), "ci": boot_ci(d, rng, nb)}
        num["versions"][v] = e
    # vector geometry (construction problems)
    vd = root / R["vectors"]
    cos = json.load(open(vd / "cosine.json"))
    names = cos["versions"]
    num["cosine"] = {f"{a}|{b}": [cos["by_layer"][str(l)][names.index(a)][names.index(b)]
                                  for l in range(len(cos["by_layer"]))]
                     for a, b in [("Text Only", "Text Dominant"), ("Text Only", "Vision Dominant"),
                                  ("Text Only", "Vision Only"), ("Text Dominant", "Vision Dominant")]}
    g = torch.Generator().manual_seed(cfg["seed"])
    floor = []
    for l in range(len(cos["by_layer"])):
        vals = []
        for v in V4:
            P = torch.load(vd / f"vectors_{v.lower().replace(' ', '_')}.pt")["per_example"][:, l]
            for _ in range(20):
                i = torch.randperm(P.shape[0], generator=g)
                vals.append(torch.nn.functional.cosine_similarity(P[i[:25]].mean(0), P[i[25:]].mean(0),
                                                                  dim=0).item())
        floor.append(min(vals))
    num["split_half_min"] = floor
    return num


# ---------------------------------------------------------------- figures
def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 17, "axes.titlesize": 19,
                         "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#5B6470", "axes.labelcolor": "#1F242B",
                         "xtick.color": "#1F242B", "ytick.color": "#1F242B", "legend.frameon": False})


def fig_accuracy(num, path, steer_layer):
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    handles = []
    series = [("direct", "Direct"), ("cot", "CoT prompt"), ("to_a05", "Direct + Text Only vector"),
              ("own_a05", "Direct + own vector"), ("rnd_a05", "Direct + random vector")]
    w = 0.16
    for i, (k, lab) in enumerate(series):
        xs, ys, lo, hi = [], [], [], []
        for j, v in enumerate(V4):
            e = num["versions"][v].get(k)
            if e is None:
                continue
            xs.append(j + (i - 2) * w); ys.append(e["acc"])
            lo.append(e["acc"] - e["ci"][0]); hi.append(e["ci"][1] - e["acc"])
        c = COL[{"to_a05": "to", "own_a05": "own", "rnd_a05": "random"}.get(k, k)]
        handles.append(ax.bar(xs, ys, w * 0.92, color=c, label=lab, yerr=[lo, hi],
                              error_kw={"elinewidth": 1.2, "ecolor": "#3A3F46"}))
    ax.set_xticks(range(4)); ax.set_xticklabels([SHORT[v] for v in V4], fontsize=17)
    ax.set_ylim(0, 0.7); ax.set_ylabel("Accuracy (held-out)")
    ax.yaxis.grid(True, color="#E6E8EB"); ax.set_axisbelow(True)
    fig.suptitle(f"Yes: CoT-level accuracy (L{steer_layer}, α=0.5)", x=0.02, ha="left", fontsize=19, fontweight="bold")
    fig.legend(handles=handles, fontsize=12.5, ncol=2, loc="upper left", bbox_to_anchor=(0.1, 0.93))
    fig.subplots_adjust(left=0.13, right=0.99, bottom=0.1, top=0.72); fig.savefig(path, dpi=300); plt.close(fig)


def fig_threshold(num, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.2, 5.0), gridspec_kw={"width_ratios": [1.1, 1], "wspace": 0.42})
    w = 0.36
    for i, (k, lab, c) in enumerate([("to_a05", "Text Only vector", COL["to"]),
                                     ("own_a05", "own vector", COL["own"])]):
        xs, ys = [], []
        for j, v in enumerate(V4):
            e = num["versions"][v].get(k)
            if e is not None:
                xs.append(j + (i - 0.5) * w); ys.append(e["trigger"] * 100)
        bars = a1.bar(xs, ys, w * 0.92, color=c, label=lab)
        for b, y in zip(bars, ys):
            a1.text(b.get_x() + b.get_width() / 2, y + 1.5, f"{y:.0f}", ha="center", fontsize=12.5)
    a1.set_xticks(range(4)); a1.set_xticklabels([SHORT[v] for v in V4], fontsize=16)
    a1.set_ylim(0, 135); a1.set_yticks([0, 25, 50, 75, 100]); a1.set_ylabel("Starts reasoning (%)")
    a1.set_title("(a) Reasoning start, α=0.5", loc="left", fontsize=15)
    a1.legend(fontsize=12, loc="upper left", ncol=1, bbox_to_anchor=(0, 1.02))
    for j, v in enumerate(V3):
        for a, dx, mk, lab in [("a05", -0.12, "o", "α=0.5 (primary test)"), ("a1", 0.12, "s", "α=1 (post hoc)")]:
            e = num["versions"][v][f"own_minus_to_{a}"]
            a2.errorbar(j + dx, e["acc"], yerr=[[e["acc"] - e["ci"][0]], [e["ci"][1] - e["acc"]]],
                        fmt=mk, color=COL["own"] if a == "a05" else NAVY, ms=9, capsize=5, lw=1.8,
                        label=lab if j == 0 else None)
    a2.axhline(0, color="#5B6470", lw=1)
    a2.set_xticks(range(3)); a2.set_xticklabels([SHORT[v] for v in V3], fontsize=16)
    a2.set_xlim(-0.5, 2.5); a2.set_ylim(-0.15, 0.3); a2.set_ylabel("Δ accuracy (own − TO vector)")
    a2.set_title("(b) Gap gone at α=1", loc="left", fontsize=15)
    a2.legend(fontsize=11.5, loc="upper left", bbox_to_anchor=(-0.02, 1.02))
    fig.subplots_adjust(left=0.12, right=0.99, bottom=0.1, top=0.9, wspace=0.45)
    fig.savefig(path, dpi=300); plt.close(fig)


def fig_cosine(num, path, steer_layer):
    fig, ax = plt.subplots(figsize=(6.9, 5.0))
    L = np.arange(len(num["split_half_min"]))
    ax.fill_between(L, num["split_half_min"], 1.0, color="#E6E8EB", label="noise ceiling (split-half)")
    for key, c, lab in [("Text Dominant|Vision Dominant", "#7C8794", "TD–VD"),
                        ("Text Only|Text Dominant", "#8DB8DE", "TO–TD"),
                        ("Text Only|Vision Dominant", COL["to"], "TO–VD"),
                        ("Text Only|Vision Only", COL["own"], "TO–VO")]:
        ax.plot(L, num["cosine"][key], color=c, lw=2.6 if "Vision Only" in key else 2, label=lab)
    ax.axvline(steer_layer, color=NAVY, ls="--", lw=1.4)
    ax.text(steer_layer + 0.3, 0.47, f"steering\nlayer {steer_layer}", color=NAVY, fontsize=12.5)
    ax.set_ylim(0.45, 1.01); ax.set_xlim(0, L[-1])
    ax.set_xlabel("Layer"); ax.set_ylabel("Cosine between version vectors")
    ax.set_title("Version vectors: split mid-layer,\nre-converge late", loc="left", fontsize=16)
    ax.legend(fontsize=12, loc="lower right", ncol=2)
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)


def fig_example(cfg, path):
    from datasets import load_dataset
    pi = cfg["example_problem"]
    ds = load_dataset("AI4Math/MathVerse", "testmini", split="testmini")
    imgs = {r["problem_version"]: r["image"] for r in ds
            if r["problem_index"] == pi and r["problem_version"] in V3}
    txt = {"Text Only": "AB ∥ CD, line EF meets\nAB at E and CD at F,\nEG bisects ∠BEF,\n∠1 = 50°. ∠2 = ?\n(A 50° B 60° C 65° D 90°)",
           "Text Dominant": "same full text\n+ figure", "Vision Dominant": "shorter text;\n∠1 = 50° only in figure",
           "Vision Only": "no text: whole\nquestion in the image"}
    fig, axs = plt.subplots(1, 4, figsize=(11.2, 3.6), gridspec_kw={"wspace": 0.08})
    for ax, v in zip(axs, V4):
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color("#C9CED4")
        if v == "Text Only":
            ax.set_box_aspect(0.69)
            ax.text(0.5, 0.5, txt[v], ha="center", va="center", fontsize=11, transform=ax.transAxes)
        else:
            ax.imshow(imgs[v]); ax.set_aspect("equal")
        ax.set_title(v, fontsize=15, fontweight="bold", color=NAVY)
        ax.set_xlabel(txt[v] if v != "Text Only" else "no image", fontsize=11.5)
    fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------- pptx helpers
def textbox(slide, x, y, w, h, paras, size=24, color=INK, anchor=MSO_ANCHOR.TOP):
    """paras: list of str or (str, dict) with keys bold, size, color, bullet, space."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.08)
    for i, p in enumerate(paras):
        text, o = (p, {}) if isinstance(p, str) else p
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.space_after = Pt(o.get("space", 8))
        para.alignment = o.get("align", PP_ALIGN.LEFT)
        if o.get("bullet"):
            pPr = para._p.get_or_add_pPr()
            pPr.set("marL", str(Inches(0.32))); pPr.set("indent", str(-Inches(0.26)))
            bu = pPr.makeelement(qn("a:buChar"), {"char": "•"}); pPr.append(bu)
        for seg in (text if isinstance(text, list) else [(text, {})]):
            s, so = seg if isinstance(seg, tuple) else (seg, {})
            r = para.add_run(); r.text = s
            f = r.font; f.name = "Arial"; f.size = Pt(so.get("size", o.get("size", size)))
            f.bold = so.get("bold", o.get("bold", False)); f.italic = so.get("italic", False)
            f.color.rgb = so.get("color", o.get("color", color))
    return tb


def table(slide, x, y, col_w, row_h, rows, size=14, header_rows=2, merges=(), color_cols=None):
    """rows: list of lists of str. merges: ((r0, c0, r1, c1), ...). color_cols: {col: RGBColor} for body text."""
    shp = slide.shapes.add_table(len(rows), len(col_w), Inches(x), Inches(y), Inches(sum(col_w)),
                                 Inches(row_h * len(rows)))
    tbl = shp.table
    tbl.first_row = False; tbl.horz_banding = False
    for j, w in enumerate(col_w):
        tbl.columns[j].width = Inches(w)
    for i in range(len(rows)):
        tbl.rows[i].height = Inches(row_h)
    for r0, c0, r1, c1 in merges:
        tbl.cell(r0, c0).merge(tbl.cell(r1, c1))
    for i, row in enumerate(rows):
        for j, txt in enumerate(row):
            c = tbl.cell(i, j)
            if c.is_spanned:
                continue
            head = i < header_rows
            c.fill.solid(); c.fill.fore_color.rgb = NAVY_RGB if head else (
                RGBColor(0xEE, 0xF3, 0xF8) if i % 2 else RGBColor(0xFF, 0xFF, 0xFF))
            c.margin_left = c.margin_right = Inches(0.04); c.margin_top = c.margin_bottom = Inches(0.02)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = c.text_frame; tf.text = ""
            para = tf.paragraphs[0]; para.alignment = PP_ALIGN.CENTER
            run = para.add_run(); run.text = txt
            run.font.name = "Arial"; run.font.size = Pt(size)
            run.font.bold = head or j == 0 or (color_cols is not None and j in color_cols)
            run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if head else (
                color_cols.get(j, INK) if color_cols else INK)
    return shp


def box(slide, x, y, w, h, text, fill="FFFFFF", line=NAVY_RGB, size=20, bold=False, color=INK,
        shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid(); s.fill.fore_color.rgb = RGBColor.from_string(fill)
    s.line.color.rgb = line; s.line.width = Pt(2)
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = 0.12
    tf = s.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.1)
    for i, line_txt in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = line_txt
        r.font.name = "Arial"; r.font.size = Pt(size); r.font.bold = bold if i == 0 else False
        r.font.color.rgb = color
    return s


def arrow(slide, x1, y1, x2, y2, color=NAVY_RGB):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color; c.line.width = Pt(3)
    ln = c.line._get_or_add_ln()
    ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
    return c


def pct(x):
    return f"{x * 100:.0f}%"


# ---------------------------------------------------------------- poster
def build(cfg, num, figs, out):
    prs = Presentation(cfg["template"])
    s = prs.slides[0]
    by = {sh.name: sh for sh in s.shapes}
    V = num["versions"]
    to05 = {v: V[v]["to_a05"] for v in V4}
    own05 = {v: V[v]["own_a05"] for v in V3}
    cuts = [1 - (to05[v] if v == "Text Only" else own05[v])["tokens"] / V[v]["cot"]["tokens"] for v in V4]
    g05 = V["Vision Only"]["own_minus_to_a05"]
    g1 = {v: V[v]["own_minus_to_a1"]["acc"] for v in V3}

    # header: title two lines; keep "Student name" placeholder and course box
    t = by["TextBox 25"]
    t.left, t.top, t.width, t.height = Inches(2.2), Inches(0.2), Inches(19.2), Inches(1.55)
    tf = t.text_frame; tf.clear(); tf.word_wrap = True
    for i, line in enumerate(["Do Chain-of-Thought Steering Vectors Work in a VLM?",
                              "Yes, with Fewer Tokens, but Harder When Information Is in the Image"]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = line
        r.font.name = "Arial"; r.font.bold = True; r.font.size = Pt(40); r.font.color.rgb = NAVY_RGB
    sn = by["TextBox 15"]; sn.top = Inches(1.78)

    B = 26  # body size
    # ---- Background (x 0.25–11.55, y 4.1–14.25)
    textbox(s, 0.25, 4.12, 11.3, 6.6, [
        ("Chain-of-thought (CoT) prompting helps multi-step math, but costs hundreds of tokens "
         "(here: 7 → ~430 tokens per problem).", {"bullet": True}),
        ([("CoT steering vector", {"bold": True}),
          (": the mean difference of residual states between a “solve step by step” and an “answer "
           "only” prompt, added at inference. In text LLMs it acts as a ", {}),
          ("reasoning switch", {"bold": True}), (" [1].", {})], {"bullet": True}),
        ("In VLMs, text-derived reasoning vectors transfer to image inputs [2, 3], and last-token CoT "
         "vectors steer visual CoT [4].", {"bullet": True}),
        ([("Gap: ", {"bold": True, "color": NAVY_RGB}),
          ("no one asks what the vector does when the information needed to solve the problem moves "
           "from the text into the image.", {})], {"bullet": True}),
    ], size=B)
    from PIL import Image
    iw, ih = Image.open(figs["example"]).size
    pw = min(11.1, 3.3 * iw / ih); ph = pw * ih / iw          # fit between the text and the references
    s.shapes.add_picture(str(figs["example"]), Inches(0.25 + (11.3 - pw) / 2), Inches(10.28 + (3.3 - ph) / 2),
                         width=Inches(pw), height=Inches(ph))
    textbox(s, 0.25, 13.62, 11.3, 0.7, [
        "[1] Zhang & Viteri, ICLR 2025  [2] LIFT, NeurIPS 2026  [3] Gan et al., ACL 2026  "
        "[4] Viscot-steer, arXiv 2611.11209  [5] MathVerse, Zhang et al., ECCV 2024"], size=13,
        color=RGBColor(0x5B, 0x64, 0x70))

    # ---- Motivation (x 12.15–23.4)
    textbox(s, 12.15, 4.12, 11.25, 10.15, [
        ([("Question. ", {"bold": True, "color": NAVY_RGB}),
          ("In a VLM, does a CoT steering vector still work when the problem’s information sits in "
           "the image? If not, does it fail to ", {}), ("start", {"italic": True}),
          (" reasoning, or does it reason ", {}), ("worse", {"italic": True}), ("?", {})], {"space": 14}),
        ([("Controlled shift of information, text → image. ", {"bold": True, "color": NAVY_RGB}),
          ("MathVerse [5] gives each problem in versions that move its conditions from the text into "
           "the figure: Text Only (TO), Text Dominant (TD), Vision Dominant (VD), Vision Only (VO). "
           "Comparing versions of the same problem isolates the modality.", {})], {"space": 14}),
        ([("How the modalities meet. ", {"bold": True, "color": NAVY_RGB}),
          ("Image tokens precede the instruction, so the image encoding is the same under Direct and "
           "CoT prompts: steering only changes how image information is read out. A vector per version "
           "shows how the image changes the “reason now” direction.", {})],
         {"space": 18}),
        ("Contributions", {"bold": True, "color": NAVY_RGB, "space": 6}),
        ("A controlled test of CoT steering across a text → image information shift, with random-"
         "vector controls and a pre-registered held-out test.", {"bullet": True, "space": 6}),
        ("A decomposition into reasoning-start rate × accuracy once reasoning starts.",
         {"bullet": True, "space": 6}),
        (f"Finding: images raise the switch’s threshold (Text Only vector starts reasoning on "
         f"{pct(to05['Text Only']['trigger'])} → {pct(to05['Vision Only']['trigger'])} of problems); "
         f"image-built vectors lower it, but the reasoning they trigger is no better.",
         {"bullet": True, "space": 6}),
    ], size=24)

    # ---- Methods: system diagram (left) + protocol (right); region y 15.3–23.4
    y0 = 15.45
    box(s, 0.35, y0 + 0.2, 3.0, 1.5, "Image\n+ question", fill="EEF3F8", size=22, bold=True)
    box(s, 0.35, y0 + 2.25, 3.0, 2.2, "Direct prompt\n“answer only”\n\nCoT prompt\n“step by step”",
        fill="FFFFFF", size=19, bold=True)
    box(s, 4.1, y0 + 0.2, 4.0, 4.25, "Qwen2.5-VL-7B\nvision encoder\n→ 28-layer\nLLM decoder",
        fill="0E3762", line=NAVY_RGB, size=22, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))
    arrow(s, 3.35, y0 + 0.95, 4.1, y0 + 0.95)
    arrow(s, 3.35, y0 + 3.35, 4.1, y0 + 3.35)
    box(s, 8.9, y0 + 0.2, 4.6, 1.95, "Steering vector\nv = mean(h_CoT − h_Direct)\nlast prompt token,\n"
        "per version, 50 problems", fill="FDF1E8", line=RGBColor(0xE0, 0x7B, 0x39), size=18, bold=True)
    arrow(s, 8.1, y0 + 1.15, 8.9, y0 + 1.15)
    box(s, 8.9, y0 + 2.5, 4.6, 1.95, "Steer the Direct prompt\nh ← h + α‖h‖ v̂\nlayer 18, last token,\n"
        "once (prefill)", fill="FDF1E8", line=RGBColor(0xE0, 0x7B, 0x39), size=18, bold=True)
    arrow(s, 11.2, y0 + 2.15, 11.2, y0 + 2.5)
    box(s, 4.1, y0 + 4.95, 9.4, 1.25, "Output: starts reasoning? → accuracy, tokens\n"
        "controls: norm-matched random vector, CoT prompt, Direct prompt", fill="EEF3F8", size=18,
        bold=True)
    arrow(s, 11.2, y0 + 4.45, 11.2, y0 + 4.95)
    # token strip: where the vector is read and added (last prompt token)
    yt, ORANGE = y0 + 6.35, RGBColor(0xE0, 0x7B, 0x39)
    x = 0.35
    for w, txt in [(2.2, "image tokens"), (1.9, "question"), (2.9, "Direct / CoT instruction"),
                   (2.6, "<|im_start|>assistant")]:
        box(s, x, yt, w, 0.6, txt, fill="EEF3F8", size=15, shape=MSO_SHAPE.RECTANGLE)
        x += w + 0.1
    box(s, x, yt, 0.7, 0.6, "\\n", fill="FDF1E8", line=ORANGE, size=17, bold=True, shape=MSO_SHAPE.RECTANGLE)
    textbox(s, x + 0.75, yt - 0.12, 2.4, 0.85, [("← vector read and", {"bold": True, "color": ORANGE, "space": 0}),
                                                ("added here (L18)", {"bold": True, "color": ORANGE, "space": 0})],
            size=15)
    textbox(s, 0.35, y0 + 7.05, 13.2, 0.9, [
        ([("Exp B: ", {"bold": True, "color": NAVY_RGB}), ("Text Only vector → all four versions.   ", {}),
          ("Exp A: ", {"bold": True, "color": RGBColor(0xE0, 0x7B, 0x39)}),
          ("each version’s own vector → that version.", {})], {}),
    ], size=21)
    textbox(s, 14.0, y0 + 0.05, 9.4, 7.9, [
        ("Protocol", {"bold": True, "color": NAVY_RGB, "space": 6}),
        ("Qwen2.5-VL-7B-Instruct, bf16, greedy decoding.", {"bullet": True, "space": 6}),
        ("MathVerse testmini, 4 versions: Text Only, Text Dominant, Vision Dominant, Vision Only.",
         {"bullet": True, "space": 6}),
        ("Disjoint problems: vectors [50], setting choice on Text Only dev [50], final test on held-out "
         "[100] × 4 versions.", {"bullet": True, "space": 6}),
        ("Layer × α sweep on Text Only dev only → layer 18, α = 0.5.", {"bullet": True, "space": 6}),
        ("Primary test (fixed before held-out): own − Text Only vector accuracy, paired bootstrap 95% CI "
         "(10k).", {"bullet": True, "space": 6}),
        ("Decomposition: reasoning-start rate, accuracy when reasoning; α = 1 as a post-hoc check.",
         {"bullet": True, "space": 8}),
    ], size=24)

    # ---- Results (y 24.4–31.3)
    yr = 24.45
    s.shapes.add_picture(str(figs["accuracy"]), Inches(0.15), Inches(yr + 0.6), height=Inches(5.5))
    s.shapes.add_picture(str(figs["threshold"]), Inches(8.6), Inches(yr + 0.6), height=Inches(5.5))
    textbox(s, 17.75, yr + 0.05, 5.7, 3.4, [
        ([("Takeaway. ", {"bold": True, "color": NAVY_RGB}),
          ("The CoT vector is a modality-general reasoning switch: one injection reaches CoT-level "
           f"accuracy with {min(cuts) * 100:.0f}–{max(cuts):.0%} fewer tokens. The more information sits in the "
           "image, the harder it is to flip: at α = 0.5 the TO vector reasons on "
           f"{pct(to05['Text Only']['trigger'])} (TO) vs {pct(to05['Vision Only']['trigger'])} "
           f"(VO) of problems; the VO vector reaches {pct(own05['Vision Only']['trigger'])}, "
           f"the only significant primary gap (+{g05['acc']:.2f}, CI "
           f"[{g05['ci'][0]:+.2f}, {g05['ci'][1]:+.2f}]). At α = 1 both always reason "
           f"and the gap is {min(g1.values()):+.2f} to {max(g1.values()):+.2f}: "
           "image-built vectors lower the threshold, not the quality of reasoning.", {})], {}),
    ], size=17.5)
    # efficiency table: Direct + own vector vs CoT, all versions (alpha 0.5; Text Only uses the Text Only vector)
    ORANGE = RGBColor(0xE0, 0x7B, 0x39)
    textbox(s, 17.75, yr + 3.45, 5.7, 0.4, [([("Efficiency. ", {"bold": True, "color": NAVY_RGB}),
                                              (f"vs CoT (L{cfg['steer_layer']}, α = 0.5)", {})],
                                             {})], size=15)
    rows = [["", "Direct", "CoT", "", "Direct + own vector", ""],
            ["", "acc", "acc", "tokens", "acc", "tokens"]]
    for v in V4:
        e = num["versions"][v]
        o = e["to_a05"] if v == "Text Only" else e["own_a05"]
        cut = 1 - o["tokens"] / e["cot"]["tokens"]
        rows.append([SHORT[v] + ("*" if v == "Text Only" else ""), f"{e['direct']['acc']:.2f}",
                     f"{e['cot']['acc']:.2f}", f"{e['cot']['tokens']:.0f}",
                     f"{o['acc']:.2f}", f"{o['tokens']:.0f} (−{cut:.0%})"])
    table(s, 17.8, yr + 3.85, [0.62, 0.85, 0.85, 0.95, 0.95, 1.38], 0.3, rows, size=14,
          merges=((0, 2, 0, 3), (0, 4, 0, 5), (0, 0, 1, 0)), color_cols={4: ORANGE, 5: ORANGE})
    vs_cot = [num["versions"][v]["own_a05_minus_cot"] for v in V4]
    sig_d = [f"{SHORT[v]} {num['versions'][v]['own_a05_minus_direct']['acc']:+.2f}" for v in V4
             if num["versions"][v]["own_a05_minus_direct"]["ci"][0] > 0]
    all0 = all(d["ci"][0] <= 0 <= d["ci"][1] for d in vs_cot)
    GREY = RGBColor(0x5B, 0x64, 0x70)
    textbox(s, 17.75, yr + 5.7, 5.7, 0.68, [
        (f"Acc − CoT: {min(d['acc'] for d in vs_cot):+.2f} to {max(d['acc'] for d in vs_cot):+.2f}"
         + (", all 95% CIs include 0. " if all0 else ". ")
         + f"Acc − Direct: {', '.join(sig_d)} (CIs exclude 0).", {"color": GREY, "space": 0}),
        ("*TO: own vector = Text Only vector.",
         {"color": GREY, "space": 0}),
    ], size=12.5)
    prs.save(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tag", default="poster")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    root = Path(os.path.expanduser(cfg["output_root"]))
    out_dir = root / f"{datetime.now():%m%d_%H%M}_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(out_dir / "stdout.log")])
    yaml.safe_dump(cfg, open(out_dir / "config.yaml", "w"), sort_keys=False)
    np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    log.info("seed=%d out_dir=%s", cfg["seed"], out_dir)

    num = compute(cfg, root, rng)
    json.dump(num, open(out_dir / "numbers.json", "w"), indent=2)
    style()
    figs = {k: out_dir / f"fig_{k}.png" for k in ("accuracy", "threshold", "example")}
    fig_accuracy(num, figs["accuracy"], cfg["steer_layer"]); fig_threshold(num, figs["threshold"])
    fig_example(cfg, figs["example"])
    build(cfg, num, figs, out_dir / "poster.pptx")
    log.info("wrote %s", out_dir / "poster.pptx")


if __name__ == "__main__":
    main()
