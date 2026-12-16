"""Independent CPU verification of all paper tables, statistical tests, and audits.

Recomputes every summary statistic directly from the per-project, per-seed,
per-repeat, and per-class records under results_data/ and exits with non-zero
status if any check fails.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results_data"
DATA = ROOT / "datasets"

METRICS = ["auc", "ap", "mcc_05", "f1_05", "gmean_05", "recall_05"]


def bh_adjust(pvals: list[float]) -> list[float]:
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = np.asarray(pvals, dtype=float)[order]
    adj = np.empty(n, dtype=float)
    running = 1.0
    for i in range(n - 1, -1, -1):
        val = ranked[i] * n / (i + 1)
        running = min(running, val)
        adj[i] = min(1.0, running)
    out = np.empty(n, dtype=float)
    out[order] = adj
    return out.tolist()


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x) * len(y)))


def verify_splits_and_cohort() -> None:
    inv = pd.read_csv(DATA / "dataset_inventory.csv")
    splits = json.loads((DATA / "fold_splits_15_3_1.json").read_text(encoding="utf-8"))
    folds = splits["folds"]
    assert len(inv) == 19, f"Expected 19 projects, got {len(inv)}"
    assert int(inv["num_classes"].sum()) == 15033
    assert int(inv["num_defective"].sum()) == 2875
    assert len(folds) == 19, f"Expected 19 folds, got {len(folds)}"
    inv_set = set(inv["project_id"])
    assert set(folds.keys()) == inv_set, "Fold keys do not match dataset_inventory.csv"
    for target, f in folds.items():
        tr, va = f["train_projects"], f["val_projects"]
        assert len(tr) == 15 and len(va) == 3
        assert target not in tr and target not in va
        assert len(set(tr) & set(va)) == 0
        assert set(tr) | set(va) | {target} == inv_set
        assert f["n_train"] + f["n_val"] + f["n_test"] == 15033
    print("[PASS] 19-project cohort (15,033 classes) and 15/3/1 LOPO folds")


def verify_rq1() -> pd.DataFrame:
    raw = pd.read_csv(RES / "rq1" / "rq1_9methods_19projects_all.csv")
    assert len(raw) == 171, f"Expected 171 rows (9x19), got {len(raw)}"

    # Table III: 54 macro-average scores
    saved_t3 = pd.read_csv(RES / "rq1" / "rq1_9methods_overall_summary.csv").set_index("method")
    recomp_t3 = raw.groupby("method")[METRICS].mean()
    max_t3_err = 0.0
    for m in saved_t3.index:
        for col in METRICS:
            err = abs(float(recomp_t3.loc[m, col]) - float(saved_t3.loc[m, col]))
            max_t3_err = max(max_t3_err, err)
            assert err < 1e-4, f"Table III mismatch for {m}/{col}: {err}"
    print(f"[PASS] Table III: 54 macro-average scores verified (max diff {max_t3_err:.2e})")

    # Table IV: 162 ecosystem-level scores (9 methods x 3 ecosystems x 6 metrics)
    saved_t4 = pd.read_csv(RES / "rq1" / "rq1_9methods_by_ecosystem.csv")
    eco_col = "ecosystem"
    recomp_t4 = raw.groupby([eco_col, "method"])[METRICS].mean().reset_index()
    merged_t4 = saved_t4.merge(recomp_t4, on=[eco_col, "method"], suffixes=("_saved", "_recomp"))
    assert len(merged_t4) == 27, f"Expected 27 (3x9) rows, got {len(merged_t4)}"
    max_t4_err = 0.0
    for col in METRICS:
        err = float((merged_t4[f"{col}_saved"] - merged_t4[f"{col}_recomp"]).abs().max())
        max_t4_err = max(max_t4_err, err)
        assert err < 1e-4, f"Table IV mismatch for {col}: {err}"
    print(f"[PASS] Table IV: 162 ecosystem-level scores verified (max diff {max_t4_err:.2e})")

    # Friedman 6 omnibus tests + BH
    saved_fr = json.loads((RES / "rq1" / "rq1_9methods_friedman.json").read_text(encoding="utf-8"))
    methods = sorted(raw["method"].unique())
    fr_pvals = []
    for col in METRICS:
        piv = raw.pivot(index="target", columns="method", values=col)[methods]
        stat, p = friedmanchisquare(*[piv[m].values for m in methods])
        assert abs(stat - saved_fr[col]["chi2"]) < 0.1, f"Friedman stat mismatch on {col}: {stat} vs {saved_fr[col]['chi2']}"
        fr_pvals.append(float(p))
    fr_q = bh_adjust(fr_pvals)
    assert all(q < 1e-11 for q in fr_q), f"Unexpected Friedman q_BH: {fr_q}"
    print("[PASS] Friedman: 6 omnibus tests + BH adjustment verified (all q_BH < 1e-11)")

    # RQ1: 48 paired Wilcoxon + BH + Cliff's delta tests
    saved_w = pd.read_csv(RES / "rq1" / "rq1_9methods_wilcoxon_bh.csv")
    assert len(saved_w) == 48
    baselines = [m for m in methods if m != "PARC"]
    sig_flips = 0
    for col in METRICS:
        piv = raw.pivot(index="target", columns="method", values=col)
        parc_v = piv["PARC"].values
        pvals, deltas = [], []
        for b in baselines:
            bv = piv[b].values
            _, p = wilcoxon(parc_v, bv, alternative="two-sided", zero_method="wilcox")
            pvals.append(float(p))
            deltas.append(cliffs_delta(parc_v, bv))
        qvals = bh_adjust(pvals)
        sub = saved_w[saved_w["metric"] == col].set_index("baseline")
        for b, q, d in zip(baselines, qvals, deltas):
            sq = float(sub.loc[b, "bh_q"])
            sd = float(sub.loc[b, "cliffs_delta"])
            assert abs(d - sd) < 1e-4, f"Cliff's delta mismatch for {col}/{b}"
            if (q < 0.05) != (sq < 0.05):
                sig_flips += 1
    assert sig_flips == 0, f"Detected {sig_flips} significance flips in RQ1"
    print("[PASS] RQ1: 48 paired Wilcoxon/BH + Cliff's delta tests verified (0 significance flips)")
    return raw


def verify_rq2_rq3(rq1_raw: pd.DataFrame) -> None:
    per_seed = pd.read_csv(RES / "rq2_rq3" / "per_project_metrics.csv")
    saved_t5 = pd.read_csv(RES / "rq2_rq3" / "six_metric_ablation_overall.csv")
    saved_30 = pd.read_csv(RES / "rq2_rq3" / "rq23_full_vs_ablations_30_tests.csv")
    assert len(saved_30) == 30

    # Map variant names in per_project_metrics.csv -> display labels
    vmap = {
        "flat": "Flat",
        "misaligned": "Role-Misaligned",
        "unmatched": "Unmatched-Peer",
        "abs_only": "Abs-Only",
        "rel_only": "Rel-Only",
    }
    # Average seeds per project first, then average over 19 projects
    proj_means = per_seed.groupby(["variant", "target"])[METRICS].mean().reset_index()
    parc_proj = rq1_raw[rq1_raw["method"] == "PARC"].set_index("target")[METRICS]

    # Table V check (36 scores: PARC + 5 ablations x 6 metrics, stored in % in saved_t5)
    t5_idx = saved_t5.set_index("label")
    max_t5_err = 0.0
    for col in METRICS:
        err = abs(float(parc_proj[col].mean()) * 100.0 - float(t5_idx.loc["PARC (Full)", col]))
        max_t5_err = max(max_t5_err, err)
        assert err < 1e-2, f"Table V PARC mismatch on {col}: {err}"
    for vkey, label in vmap.items():
        sub = proj_means[proj_means["variant"] == vkey]
        assert len(sub) == 19
        for col in METRICS:
            err = abs(float(sub[col].mean()) * 100.0 - float(t5_idx.loc[label, col]))
            max_t5_err = max(max_t5_err, err)
            assert err < 1e-2, f"Table V mismatch for {label}/{col}: {err}"
    print(f"[PASS] Table V: 36 ablation scores verified (max diff {max_t5_err:.2e} pp)")

    # 30 paired Wilcoxon + BH tests (5 variants per metric family)
    sig_flips = 0
    for col in METRICS:
        pvals = []
        vkeys = list(vmap.keys())
        for vkey in vkeys:
            sub = proj_means[proj_means["variant"] == vkey].set_index("target").loc[parc_proj.index]
            _, p = wilcoxon(parc_proj[col].values, sub[col].values, alternative="two-sided", zero_method="wilcox")
            pvals.append(float(p))
        qvals = bh_adjust(pvals)
        s_sub = saved_30[saved_30["metric"] == col]
        for vkey, q in zip(vkeys, qvals):
            label = vmap[vkey]
            row = s_sub[s_sub["variant"].isin([vkey, label])]
            assert len(row) == 1, f"Could not uniquely match {col}/{vkey}"
            sq = float(row.iloc[0]["q_bh"])
            if (q < 0.05) != (sq < 0.05):
                sig_flips += 1
    assert sig_flips == 0, f"Detected {sig_flips} significance flips in RQ2/RQ3"
    print("[PASS] RQ2/RQ3: 30 paired Wilcoxon/BH ablation tests verified (0 significance flips)")


def verify_rq4_and_fallback() -> None:
    reps = pd.read_csv(RES / "rq4" / "runtime_repeats.csv")
    assert len(reps) == 95, f"Expected 95 timing repeats (19x5), got {len(reps)}"
    tcol = [c for c in reps.columns if "sec" in c.lower() or "time" in c.lower() or "elapsed" in c.lower()][0]
    pcol = "target" if "target" in reps.columns else "project"
    meds = reps.groupby(pcol)[tcol].median()
    assert len(meds) == 19
    assert abs(float(meds.median()) - 0.311281) < 1e-3
    print(
        f"[PASS] RQ4: 95 runtime measurements verified "
        f"(median={meds.median():.3f}s, range={meds.min():.3f}-{meds.max():.3f}s)"
    )

    cls = pd.read_csv(RES / "rq4" / "reference_conditions_by_class.csv")
    assert len(cls) == 15033
    unref = cls[cls["has_valid_comparison"] == 0]
    cov = cls[cls["has_valid_comparison"] == 1]
    assert len(cov) == 11065 and len(unref) == 3968
    max_unref_res = float(unref["delta_logit_rel"].abs().max())
    assert max_unref_res == 0.0, f"Expected strictly zero residual for unreferenced classes, got {max_unref_res}"
    max_add_err = float((cls["logit_full"] - (cls["logit_abs"] + cls["delta_logit_rel"])).abs().max())
    assert max_add_err < 1e-5, f"Additive logit check failed: {max_add_err}"
    print(
        f"[PASS] Reference coverage & exact fallback: 15,033 classes "
        f"(11,065 covered, 3,968 unreferenced, max unref residual={max_unref_res:.1f}, "
        f"max additive err={max_add_err:.2e})"
    )


def main() -> None:
    verify_splits_and_cohort()
    rq1_raw = verify_rq1()
    verify_rq2_rq3(rq1_raw)
    verify_rq4_and_fallback()
    print("\nALL INDEPENDENT CHECKS PASSED.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        sys.exit(1)
