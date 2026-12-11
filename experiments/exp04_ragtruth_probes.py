"""Experiment 4: train and compare probes on the RAGTruth features (CPU, seconds).

    python experiments/exp04_ragtruth_probes.py                       # uses Qwen2.5-3B features
    python experiments/exp04_ragtruth_probes.py --tag Qwen2.5-0.5B-Instruct

Protocol
  * RAGTruth train split -> train; test split -> final numbers only.
  * Inside train, a validation split grouped by source document picks the best
    layer and the threshold (never the test set).
  * Controls: sentence length alone, task alone. A real signal must beat them.
Outputs: a results table, a layer-sweep plot, a cross-task grid, and
outputs/probe_<tag>.joblib for the guardrail demo (exp05).
"""

import argparse
import json

import joblib
import numpy as np

import _common
from hds.plots import plot_layer_sweep
from hds.probes import (fit_eval, grouped_split, layer_sweep, make_probe, operating_point,
                        pick_threshold, scores)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="Qwen2.5-3B-Instruct", help="model name used in exp03 file names")
    ap.add_argument("--C", type=float, default=0.05)
    ap.add_argument("--target-recall", type=float, default=0.8)
    args = ap.parse_args()

    d = np.load(_common.OUT / f"ragtruth_{args.tag}.npz")
    meta = json.loads((_common.OUT / f"ragtruth_{args.tag}_meta.json").read_text())
    y, split, task, groups = d["y"], d["split"], d["task"], d["source_id"]
    layers = [int(L) for L in d["layers"]]
    H = {L: d[f"hidden_{L}"].astype(np.float32) for L in layers}
    has_lb = "lookback" in d.files

    TR, TE = np.where(split == "train")[0], np.where(split == "test")[0]
    vtr, vva = grouped_split(groups[TR], test_size=0.25)
    vtr, vva = TR[vtr], TR[vva]
    print(f"train {len(TR)} (fit {len(vtr)} / val {len(vva)}), test {len(TE)} sentences; "
          f"hallucinated: train {y[TR].mean():.1%}, test {y[TE].mean():.1%}")

    # ---- pick the best layer on validation
    sweep = layer_sweep(H, y, vtr, vva, args.C)
    print("\nE2 layer sweep (validation):")
    _common.print_table(sweep, ["layer", "auroc", "auprc"])
    best = max(sweep, key=lambda r: r["auroc"])["layer"]
    plot_layer_sweep(sweep, _common.RESULTS / f"exp04_layers_{args.tag}.png",
                     f"RAGTruth hidden-state probe by layer - {args.tag}")

    # ---- feature sets
    tasks = sorted(set(task))
    one_hot = np.stack([(task == t).astype(np.float32) for t in tasks], 1)
    feats = {
        "control: length only": d["unc"][:, [4]],
        "control: task only": one_hot,
        "A uncertainty": d["unc"],
        f"B hidden (layer {best})": H[best],
    }
    if has_lb:
        feats["C lookback"] = d["lookback"]
    fused_parts = [d["unc"], H[best]] + ([d["lookback"]] if has_lb else [])
    feats["A+B+C fused" if has_lb else "A+B fused"] = np.hstack(fused_parts)

    # ---- final numbers: fit on all of train, score on test
    print("\nTest-set results (fit on train split):")
    table = []
    for name, X in feats.items():
        _, _, s = fit_eval(X[TR], y[TR], X[TE], y[TE], args.C)
        table.append({"features": name, **s})
        print(f"  {name:24s} AUROC {s['auroc']:.3f}  AUPRC {s['auprc']:.3f}  (chance AUPRC {s['base_rate']:.3f})")

    # ---- E5: does the hidden-state probe transfer across tasks?
    print(f"\nE5 cross-task AUROC (rows = trained on, cols = tested on), layer {best}:")
    grid = {}
    print(" " * 10 + "".join(f"{t:>10}" for t in tasks))
    for a in tasks:
        line = f"{a:>10}"
        for b in tasks:
            tr, te = TR[task[TR] == a], TE[task[TE] == b]
            ok = len(set(y[tr])) == 2 and len(set(y[te])) == 2
            v = fit_eval(H[best][tr], y[tr], H[best][te], y[te], args.C)[2]["auroc"] if ok else float("nan")
            grid[f"{a}->{b}"] = v
            line += f"{v:>10.3f}"
        print(line)

    # ---- threshold on validation for the fused probe, then save it for the demo
    X = feats[list(feats)[-1]]
    clf_val, p_val, _ = fit_eval(X[vtr], y[vtr], X[vva], y[vva], args.C)
    t = pick_threshold(y[vva], p_val, args.target_recall)
    clf = make_probe(args.C).fit(X[TR], y[TR])
    p_te = clf.predict_proba(X[TE])[:, 1]
    op = operating_point(y[TE], p_te, t)
    print(f"\nThreshold {t:.3f} (chosen on validation for recall {args.target_recall:.0%}) on test: "
          f"recall {op['recall']:.1%}, precision {op['precision']:.1%}, flag rate {op['flag_rate']:.1%}")

    bundle = {"clf": clf, "layer": best, "threshold": t, "model": meta["model"],
              "pooling": meta["pooling"], "use_lookback": has_lb,
              "test_scores": scores(y[TE], p_te)}
    joblib.dump(bundle, _common.OUT / f"probe_{args.tag}.joblib")
    _common.RESULTS.mkdir(exist_ok=True)
    (_common.RESULTS / f"exp04_results_{args.tag}.json").write_text(json.dumps(
        {"sweep_val": sweep, "test": table, "cross_task": grid, "operating_point": op}, indent=2))
    print("saved probe and results")


if __name__ == "__main__":
    main()
