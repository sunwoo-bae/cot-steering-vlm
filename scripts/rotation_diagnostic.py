"""Is h_Direct -> h_CoT better described as a translation or a rotation?

Difference-in-means steering assumes the map between the two states is a shared
TRANSLATION: h_C ~= h_D + v. A rotation-based view (cf. RoPE replacing additive absolute
position with rotation) assumes a shared TRANSFORMATION applied to the current state.
This script fits several geometric models on a train split of paired states and scores
them on a held-out split, per layer. CPU only; uses the pairs saved by build_vector.py.

Models (fit on train, scored on test):
  identity         h' = h_D                                   (reference, rel. residual = 1)
  translation      h' = h_D + v,  v = mean(h_C - h_D)          <- difference-in-means (current)
  scale            h' = s h_D
  scale+trans      h' = s h_D + v
  geodesic         rotate h_D toward a shared direction u by a shared angle theta,
                   norm kept at ||h_D||                          (state-relative, d+1 params)
  geodesic+scale   same, then rescale by shared s
  procrustes_k     fixed orthogonal R fit in the top-k PCA subspace of the pairs
                   (identity outside it); a true linear operator with k(k-1)/2 params
  procrustes_full  fixed orthogonal R in R^d (d=3584, n~30: shown to expose overfitting)

Score: relative residual ||h_C - h'|| / ||h_C - h_D|| on TEST pairs (lower is better),
and cos(h', h_C). Fitting on train only matters: with d >> n every rich model fits train.

Usage:
    python scripts/rotation_diagnostic.py --vectors ~/scratch/cot_vector/<run>/vectors.pt
"""
import argparse
import json
import logging
import math
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

log = logging.getLogger("rotdiag")


def unit(x, dim=-1):
    return x / x.norm(dim=dim, keepdim=True).clamp_min(1e-8)


def fit_translation(HD, HC):
    return (HC - HD).mean(0)


def fit_scale(HD, HC):
    return (HC * HD).sum() / (HD * HD).sum()


def fit_geodesic(HD, HC):
    """Shared angle and shared target direction for rotating h_D toward h_C.

    For each pair, the in-plane rotation from h_D to h_C is: angle theta_i between them,
    and the unit component u_i of h_C orthogonal to h_D. We average theta and u.
    """
    hd, hc = unit(HD), unit(HC)
    cos = (hd * hc).sum(-1).clamp(-1, 1)
    theta = torch.acos(cos)
    u = unit(hc - cos[:, None] * hd)
    return theta.mean(), unit(u.mean(0)), theta, u


def apply_geodesic(HD, theta, u):
    hd = unit(HD)
    # orthogonalize the shared u against each h_D, then rotate in that plane
    u_perp = unit(u[None, :] - (hd * u[None, :]).sum(-1, keepdim=True) * hd)
    out = math.cos(theta) * hd + math.sin(theta) * u_perp
    return out * HD.norm(dim=-1, keepdim=True)


def fit_procrustes(HD, HC):
    """R = argmin ||R HD^T - HC^T||_F over orthogonal R (Schonemann 1966)."""
    M = HC.T @ HD                            # [d, d]
    U, _, Vt = torch.linalg.svd(M, full_matrices=False)
    return U @ Vt


def fit_procrustes_subspace(HD, HC, k):
    """Procrustes inside the top-k principal subspace of the stacked pairs; identity outside."""
    X = torch.cat([HD, HC], 0)
    mu = X.mean(0)
    _, _, Vt = torch.linalg.svd(X - mu, full_matrices=False)
    B = Vt[:k].T                             # [d, k] orthonormal basis
    R_k = fit_procrustes(HD @ B, HC @ B)     # [k, k]
    return B, R_k


def apply_procrustes_subspace(HD, B, R_k):
    coef = HD @ B                            # [n, k]
    return HD + (coef @ R_k.T - coef) @ B.T  # replace in-subspace part by its rotation


def score(pred, HC, HD):
    rel = ((HC - pred).norm(dim=-1) / (HC - HD).norm(dim=-1)).mean().item()
    cos = (unit(pred) * unit(HC)).sum(-1).mean().item()
    return rel, cos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vectors", required=True)
    ap.add_argument("--config", default="configs/baseline_gsm8k.yaml")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--train-frac", type=float, default=0.75)
    ap.add_argument("--k", type=int, nargs="+", default=[4, 16])
    ap.add_argument("--full-procrustes-layers", type=int, nargs="+", default=[6, 14, 22])
    ap.add_argument("--tag", default="rotation_diag")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    out_dir = Path(os.path.expanduser(cfg["output_root"])) / f"{datetime.now():%m%d_%H%M}_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(out_dir / "stdout.log")])
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump({**cfg, "rotation_diag": vars(args)}, f, sort_keys=False)
    seed = cfg["seed"]
    torch.manual_seed(seed); np.random.seed(seed)

    blob = torch.load(os.path.expanduser(args.vectors))
    HC_all, HD_all = blob["h_cot"].float(), blob["h_direct"].float()   # [N, L, d]
    N, L, d = HC_all.shape
    n_train = int(round(N * args.train_frac))
    log.info("N=%d layers=%d d=%d  train=%d test=%d folds=%d", N, L, d, n_train, N - n_train, args.folds)

    models = ["identity", "translation", "scale", "scale+trans", "geodesic", "geodesic+scale"] \
        + [f"procrustes_k{k}" for k in args.k] + ["procrustes_full"]
    results = {m: {"rel": np.full((L, args.folds), np.nan), "cos": np.full((L, args.folds), np.nan)}
               for m in models}
    angle_stats = []

    g = torch.Generator().manual_seed(seed)
    splits = [torch.randperm(N, generator=g) for _ in range(args.folds)]

    for l in range(L):
        HC_l, HD_l = HC_all[:, l], HD_all[:, l]
        # angle structure across ALL pairs (no fitting involved)
        th_mean, u_mean, th, u = fit_geodesic(HD_l, HC_l)
        angle_stats.append({"layer": l, "theta_mean_deg": math.degrees(th_mean.item()),
                            "theta_std_deg": math.degrees(th.std().item()),
                            "u_consistency": u.mean(0).norm().item(),
                            "norm_ratio_C_over_D": (HC_l.norm(dim=-1) / HD_l.norm(dim=-1)).mean().item()})

        for f_i, perm in enumerate(splits):
            tr, te = perm[:n_train], perm[n_train:]
            HDtr, HCtr, HDte, HCte = HD_l[tr], HC_l[tr], HD_l[te], HC_l[te]

            def rec(name, pred):
                rel, cos = score(pred, HCte, HDte)
                results[name]["rel"][l, f_i] = rel; results[name]["cos"][l, f_i] = cos

            rec("identity", HDte)
            v = fit_translation(HDtr, HCtr);                 rec("translation", HDte + v)
            s = fit_scale(HDtr, HCtr);                       rec("scale", s * HDte)
            v2 = fit_translation(s * HDtr, HCtr);            rec("scale+trans", s * HDte + v2)
            th_, u_, _, _ = fit_geodesic(HDtr, HCtr)
            geo = apply_geodesic(HDte, th_.item(), u_);      rec("geodesic", geo)
            s_g = fit_scale(apply_geodesic(HDtr, th_.item(), u_), HCtr)
            rec("geodesic+scale", s_g * geo)
            for k in args.k:
                B, Rk = fit_procrustes_subspace(HDtr, HCtr, k)
                rec(f"procrustes_k{k}", apply_procrustes_subspace(HDte, B, Rk))
            if l in args.full_procrustes_layers:
                R = fit_procrustes(HDtr, HCtr);              rec("procrustes_full", HDte @ R.T)

        if l % 4 == 0 or l == L - 1:
            log.info("layer %2d done  theta=%.1f+-%.1f deg  u_consistency=%.3f",
                     l, angle_stats[-1]["theta_mean_deg"], angle_stats[-1]["theta_std_deg"],
                     angle_stats[-1]["u_consistency"])

    # ---- report ----
    log.info("")
    log.info("TEST relative residual ||h_C - h'|| / ||h_C - h_D||  (mean over folds; lower is better)")
    hdr = "  model            " + "".join(f"  L{l:<5}" for l in [0, 6, 10, 14, 18, 22, 26, 27])
    log.info(hdr)
    for m in models:
        row = f"  {m:<16} "
        for l in [0, 6, 10, 14, 18, 22, 26, 27]:
            val = np.nanmean(results[m]["rel"][l])
            row += f"  {val:6.3f}" if not np.isnan(val) else "     - "
        log.info(row)
    log.info("")
    log.info("TEST cos(h', h_C)")
    log.info(hdr)
    for m in models:
        row = f"  {m:<16} "
        for l in [0, 6, 10, 14, 18, 22, 26, 27]:
            val = np.nanmean(results[m]["cos"][l])
            row += f"  {val:6.3f}" if not np.isnan(val) else "     - "
        log.info(row)
    log.info("")
    log.info("angle structure of the h_D -> h_C map (all pairs):")
    for a in angle_stats:
        if a["layer"] in (0, 6, 10, 14, 18, 22, 26, 27):
            log.info("  L%-2d theta=%5.1f+-%4.1f deg   u_consistency=%.3f   ||h_C||/||h_D||=%.3f",
                     a["layer"], a["theta_mean_deg"], a["theta_std_deg"], a["u_consistency"],
                     a["norm_ratio_C_over_D"])

    # winner per layer (translation vs geodesic is the headline comparison)
    tr_rel = np.nanmean(results["translation"]["rel"], 1)
    ge_rel = np.nanmean(results["geodesic"]["rel"], 1)
    log.info("")
    log.info("headline: layers where geodesic rotation beats translation on test: %d / %d",
             int((ge_rel < tr_rel).sum()), L)
    log.info("mean over layers  translation=%.3f  geodesic=%.3f  scale+trans=%.3f  geodesic+scale=%.3f",
             tr_rel.mean(), ge_rel.mean(), np.nanmean(results["scale+trans"]["rel"]),
             np.nanmean(results["geodesic+scale"]["rel"]))

    summary = {"N": N, "d": d, "n_train": n_train, "folds": args.folds, "angle_stats": angle_stats,
               "test_rel_residual_mean": {m: np.nanmean(results[m]["rel"], 1).tolist() for m in models},
               "test_cos_mean": {m: np.nanmean(results[m]["cos"], 1).tolist() for m in models}}
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    log.info("wrote %s", out_dir / "summary.json")


if __name__ == "__main__":
    main()
