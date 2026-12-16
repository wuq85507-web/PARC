"""Project-paired Full-versus-ablation tests, with five-test BH families."""
import argparse
from pathlib import Path
import hashlib
import json
import platform

import numpy as np
import pandas as pd
import scipy
from scipy.stats import rankdata, wilcoxon, PermutationMethod

ROOT = Path(__file__).resolve().parents[1]
MAIN_SOURCE = ROOT / "results_data" / "rq1" / "rq1_9methods_19projects_all.csv"
ABLATION_SOURCE = ROOT / "results_data" / "rq2_rq3" / "per_project_metrics.csv"
DEFAULT_OUT = ROOT / "analysis" / "recomputed_paired_tests"
METRICS = ["auc", "ap", "mcc_05", "f1_05", "gmean_05", "recall_05"]
VARIANTS = ["flat", "misaligned", "unmatched", "abs_only", "rel_only"]
LABELS = ["Flat", "Role-Misaligned", "Unmatched-Peer", "Abs-Only", "Rel-Only"]


def bh_adjust(p_values):
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted = p_values[order] * len(p_values) / np.arange(1, len(p_values) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result = np.empty_like(adjusted)
    result[order] = np.minimum(adjusted, 1.0)
    return result


def exact_signed_rank(differences):
    """Exact sign-randomization distribution, including tied absolute ranks.

    Twice the midranks are integers. Dynamic programming enumerates the count
    of all 2**n sign assignments by their positive-rank sum. Exact zeros are
    discarded, matching Wilcox's zero convention.
    """
    nonzero = differences[differences != 0]
    if len(nonzero) == 0:
        return 0.0, 1.0
    ranks2 = np.rint(2 * rankdata(np.abs(nonzero))).astype(int)
    total2 = int(ranks2.sum())
    positive2 = int(ranks2[nonzero > 0].sum())
    smaller2 = min(positive2, total2 - positive2)
    counts = np.zeros(total2 + 1, dtype=np.int64)
    counts[0] = 1
    for rank in ranks2:
        updated = counts.copy()
        updated[rank:] += counts[:-rank]
        counts = updated
    p_value = min(1.0, 2 * int(counts[:smaller2 + 1].sum()) / (2 ** len(nonzero)))
    return smaller2 / 2, p_value


def cliff_delta(full, variant):
    comparisons = full[:, None] - variant[None, :]
    return float((np.count_nonzero(comparisons > 0) - np.count_nonzero(comparisons < 0)) / comparisons.size)


def effect_label(delta):
    value = abs(delta)
    if value < 0.147:
        return "N"
    if value < 0.33:
        return "S"
    if value < 0.474:
        return "M"
    return "L"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output directory for recomputed tables.")
    args = parser.parse_args()
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    all_methods = pd.read_csv(MAIN_SOURCE)
    full = all_methods.loc[all_methods["method"] == "PARC"].copy()
    runs = pd.read_csv(ABLATION_SOURCE)
    assert len(full) == 19 and not full.target.duplicated().any()
    assert not runs.duplicated(["variant", "target", "seed"]).any()
    targets = full.target.tolist()
    assert len(targets) == len(set(targets))
    assert np.isfinite(full[METRICS].to_numpy()).all()
    full = full.set_index("target")
    rows = []
    pairs = []
    validation = {}
    for variant, label in zip(VARIANTS, LABELS):
        subset = runs.loc[runs.variant.eq(variant)]
        assert set(subset.target) == set(targets), variant
        expected = {0} if variant == "abs_only" else {42, 43, 44, 45, 46}
        for target, group in subset.groupby("target"):
            assert set(group.seed) == expected, (variant, target)
        assert np.isfinite(subset[METRICS].to_numpy()).all()
        means = subset.groupby("target")[METRICS].mean().loc[targets]
        validation[variant] = {"rows": len(subset), "projects": len(means), "seeds": sorted(expected)}
        for metric in METRICS:
            x = full.loc[targets, metric].to_numpy(dtype=float)
            y = means[metric].to_numpy(dtype=float)
            # Stabilize arithmetic ties at a precision far below stored scores.
            diff = np.round(x - y, 12)
            w_exact, p_exact = exact_signed_rank(diff)
            if np.any(diff):
                auto = wilcoxon(diff, zero_method="wilcox", alternative="two-sided", method="auto")
                w_auto, p_auto = float(auto.statistic), float(auto.pvalue)
            else:
                w_auto, p_auto = 0.0, 1.0
            assert np.isclose(w_auto, w_exact)
            delta = cliff_delta(x, y)
            rows.append({
                "rq": "RQ2" if variant in ["flat", "misaligned"] else "RQ3",
                "variant": variant, "label": label, "metric": metric, "n_projects": 19,
                "full_mean_pct": float(x.mean() * 100), "variant_mean_pct": float(y.mean() * 100),
                "mean_delta_pp": float((x - y).mean() * 100),
                "median_paired_delta_pp": float(np.median(x - y) * 100),
                "wins": int((diff >= 1e-4).sum()), "ties": int((np.abs(diff) < 1e-4).sum()),
                "losses": int((diff <= -1e-4).sum()), "wilcoxon_W": w_auto,
                "strict_positive_pairs": int((diff > 0).sum()),
                "strict_zero_pairs": int((diff == 0).sum()),
                "strict_negative_pairs": int((diff < 0).sum()),
                "p_auto": p_auto, "p_exact_sign": p_exact,
                "nonzero_pairs": int(np.count_nonzero(diff)),
                "cliffs_delta": delta, "effect_magnitude": effect_label(delta),
            })
            for target, a, b, d in zip(targets, x, y, diff):
                pairs.append({"target": target, "variant": variant, "metric": metric,
                              "full": a, "ablation_seed_mean": b, "difference": d})

    results = pd.DataFrame(rows)
    for metric in METRICS:
        selected = results.metric.eq(metric)
        results.loc[selected, "q_bh"] = bh_adjust(results.loc[selected, "p_auto"])
        results.loc[selected, "q_bh_exact_sign"] = bh_adjust(results.loc[selected, "p_exact_sign"])
    results["sig_005"] = results.q_bh.lt(0.05)
    results["sig_001"] = results.q_bh.lt(0.01)
    results["exact_sign_sig_005"] = results.q_bh_exact_sign.lt(0.05)
    assert len(results) == 30
    assert (results.wins + results.ties + results.losses).eq(19).all()

    # Independently check tied/zero handling against SciPy exhaustive sign flips.
    for differences in [np.array([1., 2., -3., 4.]), np.array([0., 1., 1., -2., 2.])]:
        _, expected = exact_signed_rank(differences)
        actual = wilcoxon(differences, method=PermutationMethod(n_resamples=np.inf)).pvalue
        assert np.isclose(expected, actual), (expected, actual)

    results.to_csv(out_dir / "rq23_full_vs_ablations_30_tests.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(pairs).to_csv(out_dir / "project_pairs_570.csv", index=False, encoding="utf-8-sig")
    q_table = results.pivot(index="label", columns="metric", values="q_bh").reindex(LABELS)[METRICS]
    q_table.to_csv(out_dir / "q_bh_matrix.csv", encoding="utf-8-sig")
    protocol = {
        "main_file": str(MAIN_SOURCE.relative_to(ROOT)),
        "main_sha256": hashlib.sha256(MAIN_SOURCE.read_bytes()).hexdigest(),
        "ablations_file": str(ABLATION_SOURCE.relative_to(ROOT)),
        "ablations_sha256": hashlib.sha256(ABLATION_SOURCE.read_bytes()).hexdigest(),
        "projects": targets, "variant_audit": validation,
        "test": "scipy.stats.wilcoxon, two-sided, zero_method=wilcox, method=auto",
        "difference_precision": "round differences to 12 decimal places for stable floating-point ranks",
        "bh_family": "Five Full-versus-ablation comparisons within each metric, across RQ2 and RQ3",
        "w_t_l_tolerance": "tie if absolute raw-score difference < 1e-4; sign counts otherwise",
        "effect_size": "Standard marginal Cliff delta, same definition as RQ1; not paired rank-biserial",
        "precision_note": "Full PARC rows are five-seed project means (seeds 42-46) filtered from rq1_9methods_19projects_all.csv.",
        "sensitivity": "Exact conditional sign enumeration on signed ranks, including ties/zeros, independently validated against SciPy exhaustive permutation on small examples",
        "sensitivity_changes_005": int((results.sig_005 != results.exact_sign_sig_005).sum()),
        "scipy": scipy.__version__, "python": platform.python_version(),
    }
    (out_dir / "protocol_and_input_audit.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    print(q_table.to_string(float_format=lambda value: f"{value:.6g}"))
    print("\nSignificant at BH q<0.05:", int(results.sig_005.sum()), "/ 30")
    print("Exact-sign sensitivity changes:", protocol["sensitivity_changes_005"])
    print("\nNon-significant rows:")
    print(results.loc[~results.sig_005, ["label", "metric", "mean_delta_pp", "wins", "ties", "losses", "q_bh", "cliffs_delta"]].to_string(index=False))


if __name__ == "__main__":
    main()
