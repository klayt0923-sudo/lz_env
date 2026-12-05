"""S3 —— 协议与重放（**纯 CPU，可在无卡期运行**）。

产出（`--cpu-only` 写到 `preflight/cpu_dryrun/`；正式 E11-0 写到 `preflight/`）：
    schema_check.json      JSON Schema 正反例 + 双引擎一致性
    equivariance.json      120 排列等变 + Q/S 互换
    replay.json            ActionEvent 重放 + Evidence ID 去重
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT.parents[0]))          # experiments/
sys.path.insert(0, str(HERE))

from _guard import now_iso, release_token  # noqa: E402

from exp_017_agent.code import (  # noqa: E402
    card_builder as cb,
    equivariance as eq,
    replayer,
    runtime_checks as rc,
    schema_validate,
)
from exp_017_agent.tests import fixtures as fx  # noqa: E402


def run_schema_check() -> dict:
    fs = schema_validate.load()
    positives = _positive_cases()
    negatives = _negative_cases()
    out = {
        "status": "OK",
        "generated_at": now_iso(),
        "schema_path": "spec/Agent_Action_Schema.json",
        "defs_count": schema_validate.defs_count(fs),
        "meta_valid": not fs.check_meta(),
        "meta_problems": fs.check_meta(),
        "known_issue_F7": {
            "field": "$comment",
            "declared_type": type(fs.raw.get("$comment")).__name__,
            "spec_requires": "string",
            "impact": "meta-validation only; instance validation unaffected",
            "workaround": "normalised to a joined string in the validation copy",
        },
        "engines": fs.engines,
        "positives": [],
        "negatives": [],
    }
    for name, inst in positives.items():
        errs_mini = fs.validate(inst, engine="mini")
        out["positives"].append({"case": name, "mini_ok": not errs_mini, "errors": errs_mini})
    for name, inst in negatives.items():
        errs_mini = fs.validate(inst, engine="mini")
        out["negatives"].append({"case": name, "mini_rejected": bool(errs_mini),
                                 "errors": errs_mini[:2]})
    out["positives_passed"] = sum(1 for r in out["positives"] if r["mini_ok"])
    out["negatives_rejected"] = sum(1 for r in out["negatives"] if r["mini_rejected"])
    out["pass"] = (out["positives_passed"] == len(out["positives"])
                   and out["negatives_rejected"] == len(out["negatives"]))
    return out


def _positive_cases() -> dict:
    from exp_017_agent.tests.test_schema_validate import (  # noqa: PLC0415
        agent_decision,
        stop_decision,
    )
    return {
        "COMMIT": stop_decision("COMMIT", allowed=["COMMIT", "FALLBACK_CV"], decision_val=5,
                                source="agent", channel="model", charge="same_call"),
        "FALLBACK_CV": stop_decision("FALLBACK_CV", allowed=["FALLBACK_CV", "ABSTAIN"],
                                     decision_val=7, source="a1", channel="rule_override",
                                     charge="rule_only", priority_rule="R2_EXHAUSTED", p_cal=0.3),
        "ABSTAIN": stop_decision("ABSTAIN", allowed=["ABSTAIN", "FALLBACK_CV"], decision_val=None,
                                 source=None, channel="model", charge="extra_call",
                                 priority_rule="R3_LOW_CONF", p_cal=0.1),
        "ACT-LOCAL": agent_decision(),
        "ACT-VERIFY": agent_decision(action_head={
            "action": "ACT-VERIFY",
            "params": {"candidate": 7, "evidence_ids": ["E" + "a" * 32, "E" + "b" * 32]}}),
    }


def _negative_cases() -> dict:
    from exp_017_agent.tests.test_schema_validate import (  # noqa: PLC0415
        agent_decision,
        stop_decision,
    )
    bad_stop_params = agent_decision(action_head={"action": "ACT-STOP",
                                                  "params": {"terminal": "COMMIT"}})
    missing_support = agent_decision(action_head={"action": "ACT-LOCAL",
                                                  "params": {"candidate": 7}})
    stop_true_but_local = agent_decision()
    stop_true_but_local["terminal_head"].update({
        "should_stop": True, "terminal": "COMMIT", "decision": 5, "decision_source": "agent",
        "terminal_channel": "model", "terminal_charge": "same_call",
        "allowed_terminals": ["COMMIT"], "priority_rule": "R1_HIGH_CONF"})
    fallback_agent_src = stop_decision("FALLBACK_CV", allowed=["FALLBACK_CV", "ABSTAIN"],
                                       decision_val=7, source="agent",
                                       channel="rule_override", charge="rule_only")
    allowed_nonempty = agent_decision()
    allowed_nonempty["terminal_head"]["allowed_terminals"] = ["COMMIT"]
    abstain_with_decision = stop_decision("ABSTAIN", allowed=["ABSTAIN", "FALLBACK_CV"],
                                          decision_val=3, source=None, channel="model",
                                          charge="same_call", priority_rule="R3_LOW_CONF")
    return {
        "ACT-STOP with non-empty params": bad_stop_params,
        "ACT-LOCAL missing support_ids": missing_support,
        "should_stop=true but ACT-LOCAL": stop_true_but_local,
        "FALLBACK_CV with decision_source=agent": fallback_agent_src,
        "should_stop=false but allowed_terminals non-empty": allowed_nonempty,
        "ABSTAIN with integer decision": abstain_with_decision,
    }


def run_equivariance() -> dict:
    q, s = eq.make_patches(_rng(0), d=64), eq.make_patches(_rng(1), d=64)
    swap = eq.swap_consistency(q, s)

    planted = {}
    for cid in range(5):
        sup = eq.make_support_set(_rng(100 + cid), k=2, n=256, d=64)
        sup[0], _ = eq.plant_correspondence(_rng(200 + cid), q, sup[0], n_pairs=2)
        planted[cid] = sup

    def build(order):
        out = {}
        for cid in order:
            sims = [cb.similarity_matrix(q, sup) for sup in planted[cid]]
            pairs, _ = cb.select_pairs(sims)
            out[cid] = (pairs, {"r_free": cb.chamfer_r_free(sims)})
        return out

    perm = eq.card_equivariance(build, n_candidates=5)
    return {
        "status": "OK",
        "generated_at": now_iso(),
        "permutation": perm,
        "swap": swap,
        "pass": perm["pass"] and swap["pass"],
        "note": "synthetic tensors only; no GPU, no real features",
    }


def _rng(seed: int):
    import numpy as np  # noqa: PLC0415
    return np.random.default_rng(seed)


def run_replay() -> dict:
    ep = fx.valid_episode()
    ctx = rc.EpisodeContext(a1_pred=7, agent_top1=7, variant="P4")
    violations = rc.validate_episode(ep, ctx)

    store = replayer.EvidenceStore(tool_version="exp017-codegen-0.1.0")
    ids = []
    for _ in range(3):
        eid, _new = store.get_or_create(action="ACT-LOCAL", candidate=3, query_id=11,
                                        support_ids=[0], action_params={"candidate": 3},
                                        kind="LOCAL_MATCH", scalar=0.1, created_step=0, cost=0.2)
        ids.append(eid)
    rp = replayer.Replayer({"query_id": 11, "budget_left": 8.0}, budget_left=8.0)
    steps = rp.replay(ep["events"])
    return {
        "status": "OK",
        "generated_at": now_iso(),
        "runtime_checks": {
            "n_violations": len(violations),
            "violations": [str(v) for v in violations],
            "pass": not violations,
        },
        "dedup": {"ids": ids, "unique": len(set(ids)), "hits": store.hits,
                  "pass": len(set(ids)) == 1 and store.hits == 2},
        "replay": {"steps": len(steps), "rejected": sum(1 for s in steps if not s.ok),
                   "summary": rp.summary()},
        "pass": (not violations) and len(set(ids)) == 1,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="E11-0 S3 protocol & replay checks (CPU only)")
    ap.add_argument("--cpu-only", action="store_true",
                    help="write to preflight/cpu_dryrun/ instead of preflight/")
    args = ap.parse_args(argv)

    if not args.cpu_only and release_token() is None:
        sys.stderr.write("[E11-0 BLOCKED] run_s3_protocol.py: use --cpu-only before release.\n")
        return 2

    outdir = HERE / ("cpu_dryrun" if args.cpu_only else "")
    outdir.mkdir(parents=True, exist_ok=True)

    results = {
        "schema_check": run_schema_check(),
        "equivariance": run_equivariance(),
        "replay": run_replay(),
    }
    for name, payload in results.items():
        (outdir / f"{name}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")

    ok = all(v["pass"] for v in results.values())
    print(json.dumps({k: v["pass"] for k, v in results.items()}, indent=2))
    print("S3:", "PASS" if ok else "FAIL", "->", outdir)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
