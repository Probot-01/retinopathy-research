"""The only script allowed to read test splits.

Every call is appended to results/final_eval_log.txt with a timestamp, so the
paper can state exactly how many times the test sets were looked at.

    python eval/final_eval.py --gate1 "first Gate 1 read"

Gate 1 order (PREREG_gate1.md): for every fold, fit temperature and the three
rules on source `cal`; check the sanity condition on source `test`; only if every
fold passes is any target number computed. Results go to results/ and GATE1_result.md.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["NETRASETU_FINAL_EVAL"] = "1"

from netra.guard import load_split, man_paths  # noqa: E402


RESULTS = ROOT / "results"


def log_access(note: str) -> None:
    log = RESULTS / "final_eval_log.txt"
    log.parent.mkdir(exist_ok=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"{dt.datetime.now(dt.timezone.utc).isoformat()}  {note}\n")


def fit_rules(cal_logits, cal_y, g1):
    from netra import calib
    t = calib.fit_temperature(cal_logits, cal_y)
    p = calib.softmax(cal_logits / t)
    fits = {
        "V1": calib.fit_v1(p, cal_y, tuple(g1["v1_alpha_per_stratum"]), float(g1["v1_referable_target_miss"])),
        "V2": calib.fit_v2(p, cal_y, float(g1["v2_alpha"])),
        "V3": calib.fit_v3(p, cal_y, float(g1["v3_target_sens"])),
    }
    return t, fits


def evaluate(logits, y, t, fits):
    from netra import calib
    p = calib.softmax(logits / t)
    return {r: calib.rule_metrics(p, y, calib.RULES[r][1](p, fits[r])) for r in fits}


def gate1(cfg: dict) -> None:
    import numpy as np
    import pandas as pd
    import torch
    from netra import calib
    from netra.train import build_model, predict_logits

    tc, g1 = cfg["train"], cfg["gate1"]
    runs = Path(g1["runs_dir"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    image_root = Path(cfg["work_dir"])
    everything = load_split("train", "cal", "test", **man_paths(cfg))
    everything = everything[~everything["domain"].isin(g1.get("exclude_domains") or [])]
    domains = sorted(everything["domain"].unique())
    missing = [d for d in domains if not (runs / d / "model.pt").exists()]
    if missing:
        raise SystemExit(f"folds not trained yet: {missing}")

    def logits_for(fold: str, name: str, df: pd.DataFrame):
        f = runs / fold / f"{name}_logits.npz"
        if f.exists():
            z = np.load(f, allow_pickle=True)
            assert list(z["image_id"]) == list(df["image_id"]), f"{f} is stale"
            return z["logits"]
        model = build_model(tc["model"], float(tc["drop_rate"]), pretrained=False).to(device)
        model.load_state_dict(torch.load(runs / fold / "model.pt", map_location=device))
        z = predict_logits(model, df, image_root, int(tc["img_size"]), 64, int(tc["workers"]), device)
        np.savez(f, logits=z, grade=df["grade"].to_numpy(), image_id=df["image_id"].to_numpy())
        return z

    # 1. fit on source cal, sanity on source test (no target data touched)
    fitted, sanity_rows = {}, []
    for tgt in domains:
        cal = np.load(runs / tgt / "cal_logits.npz", allow_pickle=True)
        t, fits = fit_rules(cal["logits"], cal["grade"].astype(int), g1)
        fitted[tgt] = (t, fits)
        src_test = everything[(everything["split"] == "test") & (everything["domain"] != tgt)]
        m = evaluate(logits_for(tgt, "srctest", src_test), src_test["grade"].to_numpy(), t, fits)
        for r, v in m.items():
            ok = v["fac"] <= g1["fac_limit"] and v["auto_clear"] >= g1["sanity_min_auto_clear"]
            sanity_rows.append({"fold": tgt, "rule": r, "temperature": t, "pass": ok, **v})
    sanity = pd.DataFrame(sanity_rows)
    sanity_rules = list(g1.get("sanity_rules") or ["V1", "V2"])  # Amendment 2: V3 is reported only
    sanity["gates"] = sanity["rule"].isin(sanity_rules)
    sanity.to_csv(RESULTS / "gate1_sanity.csv", index=False)
    (RESULTS / "gate1_fits.json").write_text(json.dumps(
        {k: {"temperature": v[0], **v[1]} for k, v in fitted.items()}, indent=2, default=float))
    print(sanity[["fold", "rule", "fac", "auto_clear", "pass", "gates"]].to_string(index=False))
    if not sanity.loc[sanity["gates"], "pass"].all():
        log_access("gate1: sanity FAILED, target not evaluated")
        raise SystemExit(f"Sanity condition failed on source test for {', '.join(sanity_rules)}. "
                         "Fix calibration before reading targets "
                         "(see gate1_sanity.csv in the results folder). No target number was computed.")

    # 2. target evaluation, whole target dataset, once
    rows = []
    for tgt in domains:
        t, fits = fitted[tgt]
        tdf = everything[everything["domain"] == tgt]
        m = evaluate(logits_for(tgt, "target", tdf), tdf["grade"].to_numpy(), t, fits)
        rows += [{"target": tgt, "rule": r, **v} for r, v in m.items()]
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "gate1_targets.csv", index=False)
    decisions = {r: calib.decide({row.target: {"fac": row.fac, "fac_lo": row.fac_lo}
                                  for row in res[res["rule"] == r].itertuples()}) for r in ("V1", "V2", "V3")}
    overall = "GO" if "GO" in (decisions["V1"], decisions["V2"]) else (
        "WAIT" if "WAIT" in (decisions["V1"], decisions["V2"]) else "NO-GO")
    fmt = res.assign(FAC=[f"{f:.1%} [{lo:.1%}, {hi:.1%}] ({k}/{n})" for f, lo, hi, k, n in
                          zip(res.fac, res.fac_lo, res.fac_hi, res.fac_k, res.n_referable)])
    table = fmt.pivot(index="target", columns="rule", values="FAC")
    extra = res.pivot(index="target", columns="rule", values="auto_clear").add_prefix("auto_clear_")
    auc = res[res.rule == "V1"].set_index("target")["auc"].rename("AUC")
    md = ["# Gate 1 result", "", f"Evaluated {dt.date.today().isoformat()} by eval/final_eval.py.", "",
          f"**Decision (V1 or V2, per PREREG_gate1.md): {overall}**", "",
          "Per rule: " + ", ".join(f"{k} {v}" for k, v in decisions.items()), "",
          "## False auto-clear on each unseen target (95% Clopper-Pearson)", "",
          table.join(extra.map(lambda x: f"{x:.0%}")).join(auc.map(lambda x: f"{x:.3f}")).to_markdown(), "",
          "## Sanity (source test)", "",
          f"The condition (FAC <= {g1['fac_limit']:.0%}, auto-clear >= {g1['sanity_min_auto_clear']:.0%}) "
          f"gates {', '.join(sanity_rules)} and passed on every fold. Other rules are shown for reference "
          "(Amendment 2 in PREREG_gate1.md). Full table: gate1_sanity.csv in the results folder.", "",
          sanity.assign(FAC=sanity.fac.map(lambda x: f"{x:.1%}"),
                        auto_clear=sanity.auto_clear.map(lambda x: f"{x:.0%}"))
          .pivot(index="fold", columns="rule", values=["FAC", "auto_clear"])
          .pipe(lambda d: d.set_axis([f"{a} {b}" for a, b in d.columns], axis=1)).to_markdown()]
    (RESULTS / "GATE1_result.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    log_access(f"gate1: targets evaluated, decision {overall}")
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate1", action="store_true")
    ap.add_argument("--config", default=None)
    ap.add_argument("note", nargs="*")
    args = ap.parse_args()
    from netra.config import load_config
    cfg = load_config(args.config)
    global RESULTS
    RESULTS = Path(cfg.get("results_dir") or ROOT / "results")
    RESULTS.mkdir(parents=True, exist_ok=True)
    log_access(" ".join(args.note) or "no note given")
    if args.gate1:
        gate1(cfg)
    else:
        test = load_split("test", **man_paths(cfg))
        print(f"test rows available: {len(test)} across {test['domain'].nunique()} datasets")


if __name__ == "__main__":
    main()
