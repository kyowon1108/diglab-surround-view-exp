"""Test 1: Dynamic Ray-Triangulation 3D Memory Candidate (`C_tri`) vs official `B`, `F`, `C`
on the EXACT same frozen Dec-9 Solv3R `ideal.csv` inputs across S03, S04, S05 (flat) + S06 (8% slope).

Strictly causal, zero ground-truth access inside `TriMemoryState`. Evaluated with Professor D.Kim's
exact `clearance` / `error_cm` / `gap_p95_cm` / `within10` definitions from `experiments.py`.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

WORK = Path(sys.argv[1]).resolve()
KIT_E3 = WORK / "kit_e3"
sys.path.insert(0, str(KIT_E3))
sys.path.insert(0, str(KIT_E3 / "kit"))

from experiments import (  # noqa: E402
    COLUMNS, EPS, HORIZONS, OBSKEY, SEEN, TRUTH,
    config, group, indexed, kind, priority, visible_events,
)
from nearview.evaluate import clearance, distance_band  # noqa: E402
from nearview.fusion import State, angle, candidates, dedup, independent, residuals  # noqa: E402
from nearview.tools import num, q, read, vec, xyz  # noqa: E402


def triangulate_rays(rays: list, huber_sigma: float = 2.0) -> tuple[np.ndarray | None, float]:
    """Weighted 3D ray intersection with 2-step Huber IRLS in pixel-sigma units.
    Returns (p_tri, rms_sigma_err) or (None, inf) if ill-conditioned or behind any anchor/latest camera.
    """
    if len(rays) < 2:
        return None, float("inf")
    I3 = np.eye(3, dtype=np.float64)
    weights = np.array([max(m.quality, 1e-3) for m in rays], dtype=np.float64)
    p = None
    for _ in range(3):
        A = np.zeros((3, 3), dtype=np.float64)
        b = np.zeros(3, dtype=np.float64)
        for w, m in zip(weights, rays):
            d = m.d
            P = I3 - np.outer(d, d)
            A += w * P
            b += w * (P @ m.c)
        eigs = np.linalg.eigvalsh(A)
        if eigs[0] < 1e-4 * max(eigs[-1], 1e-9):
            return None, float("inf")
        p = np.linalg.solve(A, b)
        errs = []
        for m in rays:
            res = residuals([p], m)
            if res is None:
                errs.append(1e3)
            else:
                errs.append(float(np.linalg.norm(res[0])))
        errs_arr = np.array(errs, dtype=np.float64)
        weights = np.array([max(m.quality, 1e-3) for m in rays]) * np.minimum(1.0, huber_sigma / np.maximum(errs_arr, 1e-6))

    # Chirality check on anchor and latest ray + majority of rays
    d_first = float(np.dot(p - rays[0].c, rays[0].d))
    d_last = float(np.dot(p - rays[-1].c, rays[-1].d))
    if not (0.10 < d_first < 30.0 and 0.10 < d_last < 30.0):
        return None, float("inf")
    errs_final = []
    for m in rays:
        res = residuals([p], m)
        if res is None:
            return None, float("inf")
        errs_final.append(float(np.linalg.norm(res[0])))
    rms = float(np.sqrt(np.mean(np.square(errs_final))))
    if rms > 3.0:
        return None, rms
    return p, rms


class TriMemoryState:
    """Direction A: Lightweight Ray-Memory + Dynamic Multi-View Triangulation 3-Candidate Selector (`C_tri`).
    Candidates:
      0: p_seed  (initial Solv3R depth point)
      1: p_floor (ray-floor intersection, when downward & within 15 m)
      2: p_tri   (continuously updated multi-view triangulated 3D position from ray memory)
    """

    def __init__(self, m, cfg):
        self.cfg = cfg
        self.first = self.last = m
        base_cands = candidates(m, cfg)
        self.p_seed = base_cands[0].copy()
        self.p_floor = base_cands[1].copy() if len(base_cands) > 1 else None
        self.p_tri = None
        self.p_out = self.p_seed.copy()
        self.status = "pending"
        self.rays = [m]          # keyframe ray memory
        self.latest_obs = None   # latest displaced observation even between keyframes
        self.votes = 0

    def _active_rays(self) -> list:
        rs = list(self.rays)
        if self.latest_obs is not None and self.latest_obs is not rs[-1]:
            rs.append(self.latest_obs)
        return rs

    def _max_parallax(self, rs: list) -> tuple[float, float]:
        max_b, max_a = 0.0, 0.0
        m0 = rs[0]
        for mk in rs[1:]:
            max_b = max(max_b, float(np.linalg.norm(mk.c - m0.c)))
            max_a = max(max_a, angle(mk.d, m0.d))
        return max_b, max_a

    def _rms_err(self, pt: np.ndarray, obs_list: list) -> float:
        sq = []
        for mk in obs_list:
            r = residuals([pt], mk)
            if r is None:
                return float("inf")
            sq.append(min(float(np.linalg.norm(r[0])), 6.0) ** 2)
        return float(np.sqrt(np.mean(sq))) if sq else float("inf")

    def step(self, m):
        self.last = m
        # Require genuine displacement & parallax from anchor before doing anything
        if np.linalg.norm(m.c - self.first.c) >= self.cfg["baseline_m"] and angle(m.d, self.first.d) >= self.cfg["angle_deg"]:
            self.latest_obs = m
        # Add to keyframe ray memory whenever displaced from last keyframe (max 12 keyframes)
        if independent(self.rays[-1], m, self.cfg):
            self.rays.append(m)
            if len(self.rays) > 12:
                # Keep anchor ray[0] and most recent 11 keyframes for widest baseline
                self.rays = [self.rays[0], *self.rays[-11:]]
            self.votes += 1

        rs = self._active_rays()
        if len(rs) < 2:
            return
        max_b, max_a = self._max_parallax(rs)
        if max_b < self.cfg["baseline_m"] or max_a < self.cfg["angle_deg"]:
            return

        post_obs = rs[1:]
        e_seed = self._rms_err(self.p_seed, post_obs)
        e_floor = self._rms_err(self.p_floor, post_obs) if self.p_floor is not None else float("inf")
        p_tri, e_tri = triangulate_rays(rs)
        self.p_tri = p_tri

        # 1) Check flat-floor candidate first: only accept floor if it genuinely fits pixel observations (<= 1.2 sigma)
        #    AND beats seed (and isn't clearly contradicted by 3D triangulation on a slope/curb!).
        if self.p_floor is not None and e_floor <= 1.2 and (e_floor + 0.4 <= e_seed):
            if p_tri is None or abs(p_tri[2] - self.first.floor) <= 0.08 or e_floor <= e_tri + 0.35:
                self.p_out = self.p_floor.copy()
                self.status = "floor"
                return

        # 2) Otherwise check dynamic 3D triangulation candidate `p_tri`:
        #    Switch from initial Solv3R `p_seed` to `p_tri` whenever `p_seed` disagrees with displaced rays!
        if p_tri is not None and e_tri <= 2.5 and e_seed > max(0.8, e_tri + 0.35):
            self.p_out = p_tri.copy()
            # If triangulated height is right on the floor plane, snap status label cleanly
            self.status = "tri_floor" if (self.p_floor is not None and abs(p_tri[2] - self.first.floor) <= 0.04) else "tri_3d"
            return

        # 3) If seed itself already fits all displaced rays closely (<= 1.0 sigma), confirm seed!
        if self.votes >= 2 and e_seed <= 1.0:
            self.p_out = self.p_seed.copy()
            self.status = "range"

    def output(self, m):
        # Provide closest non-seed candidate in alt_ so retrospective diagnostic works cleanly too
        alt = self.p_tri if self.p_tri is not None else self.p_floor
        n_cands = 1 + int(self.p_floor is not None) + int(self.p_tri is not None)
        return dict(
            scene=m.scene, t=m.t, track=m.track, method="C_tri",
            **xyz("p", self.p_out), status=self.status,
            separation_sigma=None, votes=self.votes, candidates=n_cands,
            alt_pt=alt,
        )


def solve_with_ctri(measures, cfg):
    results = []
    by_id = defaultdict(list)
    for m in measures:
        by_id[m.scene, m.track, m.t].append(m)
    for scope in ("first_cam", "all_cam"):
        states = {}
        for (scene, ident, t), ms in sorted(by_id.items()):
            key = scene, ident
            if key not in states:
                states[key] = (min(ms, key=priority).cam, {})
            first_cam, pool = states[key]
            valid = ms if scope == "all_cam" else [m for m in ms if m.cam == first_cam]
            if not valid:
                continue
            m = min(valid, key=priority)
            for name in ("B", "C", "C_tri"):
                s = pool.get(name)
                if s is None or t - s.last.t > cfg["max_age_s"]:
                    s = pool[name] = (TriMemoryState(m, cfg) if name == "C_tri" else State(m, name, cfg))
                else:
                    s.step(m)
                row = s.output(m)
                alt_p = row.pop("alt_pt", None) if name == "C_tri" else (s.pts[1] if len(s.pts) == 2 else None)
                results.append(dict(
                    **row, cam=m.cam, scope=scope, seed_t=s.first.t, seed_cam=s.first.cam,
                    **xyz("seed_", s.first.point),
                    **xyz("alt_", alt_p if alt_p is not None else np.full(3, np.nan)),
                ))
    return results


def eval_scene(tag: str):
    src = WORK / "e3_inputs" / tag
    cfg = config(src)
    seen = read(src / "seen.csv", SEEN)
    truth = read(src / "truth.csv", TRUTH)
    refs = indexed(truth, "scene t track")
    by_ref = group(truth, "scene track")
    vis = group(seen, "scene track")
    perfect = dedup(read(src / "ideal.csv", COLUMNS))
    outputs = solve_with_ctri(perfect, cfg)
    hist = group(outputs, "scene track scope method")

    records = []
    for (sc, ref), rs in vis.items():
        start, orig, possible = visible_events(rs, cfg)
        finish = num(rs[0]["end_s"])
        if finish - start + EPS < 2.0:
            continue
        first = refs[sc, start, ref]
        fixed = vec(first, "g")
        band = distance_band(clearance(fixed, first, cfg))
        knd = kind(ref)
        until = start + 2.0 + EPS
        pose = [r for r in sorted(by_ref[sc, ref], key=lambda r: num(r["t"])) if start <= num(r["t"]) <= until][-1]
        for scope in ("first_cam", "all_cam"):
            for mname in ("B", "C", "C_tri"):
                run = [r for r in hist.get((sc, ref, scope, mname), []) if start <= r["t"] <= until]
                snap = run[-1] if run and until - run[-1]["t"] <= cfg["max_age_s"] + EPS else None
                if snap is None:
                    records.append(dict(tag=tag, ref=ref, kind=knd, band=band, scope=scope, method=mname, miss=1))
                    continue
                pt = vec(snap, "p")
                err_cm = 100.0 * float(np.linalg.norm(pt - fixed))
                init_cm = 100.0 * float(np.linalg.norm(vec(run[0], "p") - fixed))
                gap_err = 100.0 * abs(clearance(pt, pose, cfg) - clearance(fixed, pose, cfg))
                records.append(dict(
                    tag=tag, ref=ref, kind=knd, band=band, scope=scope, method=mname,
                    miss=0, err_cm=err_cm, init_cm=init_cm, gap_cm=gap_err,
                    improved=int(err_cm + 1e-6 < init_cm), within10=int(err_cm <= 10.0),
                    status=snap["status"],
                ))
    return records


def main():
    all_recs = []
    for tag in ("S03", "S04", "S05", "S06"):
        all_recs.extend(eval_scene(tag))

    flat_recs = [r for r in all_recs if r["tag"] in ("S03", "S04", "S05") and r["scope"] == "all_cam"]
    print("=== FLAT 3 SCENES POOLED (S03+S04+S05) BY OBJECT KIND (ideal, all_cam, h=2.0s) ===")
    for knd in ("floor", "low", "upper"):
        print(f"\n  [{knd.upper()}]")
        for m in ("B", "C", "C_tri"):
            rs = [r for r in flat_recs if r["kind"] == knd and r["method"] == m]
            ms = [r for r in rs if not r["miss"]]
            pt95 = q([r["err_cm"] for r in ms], 95) if ms else None
            pt50 = q([r["err_cm"] for r in ms], 50) if ms else None
            gp95 = q([r["gap_cm"] for r in ms], 95) if ms else None
            w10 = sum(r["within10"] for r in ms)
            imp = sum(r["improved"] for r in ms)
            print(f"    {m:6s}: meas={len(ms):2d}/{len(rs):2d} | within10={w10:2d}/{len(ms):2d} | improved={imp:2d} | pt_med={pt50:6.2f}cm | pt_p95={pt95:6.1f}cm | gap_p95={gp95:6.1f}cm")

    print("\n=== NEAR-RANGE (0-2 m) BY SCENE (ideal, all_cam, h=2.0s) — PRELIMINARY >=20% TARGET CHECK ===")
    for tag in ("S03", "S04", "S05", "S06"):
        print(f"  [{tag}]")
        base_b = None
        for m in ("B", "C", "C_tri"):
            ms = [r for r in all_recs if r["tag"] == tag and r["scope"] == "all_cam" and r["band"] == "0-2" and r["method"] == m and not r["miss"]]
            gp95 = q([r["gap_cm"] for r in ms], 95)
            pt95 = q([r["err_cm"] for r in ms], 95)
            w10 = sum(r["within10"] for r in ms)
            if m == "B":
                base_b = gp95
            gain = 100.0 * (base_b - gp95) / base_b if (base_b and gp95 is not None) else 0.0
            print(f"    {m:6s} (n={len(ms):2d}): gap_p95={gp95:6.2f}cm (vs B: {gain:+6.1f}%) | pt_p95={pt95:6.2f}cm | within10={w10:2d}/{len(ms):2d}")

    print("\n=== S06 (8% SLOPE, ALL BANDS, ideal, all_cam, h=2.0s) ===")
    for m in ("B", "C", "C_tri"):
        ms = [r for r in all_recs if r["tag"] == "S06" and r["scope"] == "all_cam" and r["method"] == m and not r["miss"]]
        print(f"    {m:6s} (n={len(ms):2d}): within10={sum(r['within10'] for r in ms):2d}/{len(ms):2d} | pt_med={q([r['err_cm'] for r in ms], 50):6.2f}cm | pt_p95={q([r['err_cm'] for r in ms], 95):6.1f}cm | gap_p95={q([r['gap_cm'] for r in ms], 95):6.1f}cm")

    print("\n=== CAMERA SWITCHING EFFECT ON C_tri (first_cam vs all_cam, flat 0-2m + 2-5m) ===")
    for sc in ("first_cam", "all_cam"):
        ms = [r for r in all_recs if r["tag"] in ("S03", "S04", "S05") and r["scope"] == sc and r["band"] in ("0-2", "2-5") and r["method"] == "C_tri" and not r["miss"]]
        print(f"    {sc:9s} (n={len(ms):2d}): within10={sum(r['within10'] for r in ms):2d}/{len(ms):2d} | pt_p95={q([r['err_cm'] for r in ms], 95):6.2f}cm | gap_p95={q([r['gap_cm'] for r in ms], 95):6.2f}cm")


if __name__ == "__main__":
    main()
