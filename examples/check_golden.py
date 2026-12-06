"""Check this installation against examples/golden.json.

    python examples/check_golden.py path/to/master

Every case runs one example screen through one shipped model and compares with the recorded output: the same
action, probs of the same length and order as obs["legal"] (each >= 0, sum 1) and within 0.001 of the recorded ones,
score quantiles within 1 %.  Exit code 0 when every case passes.
"""
import json
import math
import sys
from pathlib import Path

from gkms_uinet import Policy

ROOT = Path(__file__).resolve().parents[1]


def main(master):
    cases = json.loads((ROOT / "examples" / "golden.json").read_text(encoding="utf-8"))
    policies, failed = {}, 0
    for case in cases:
        policy = policies.get(case["model"])
        if policy is None:
            policy = policies[case["model"]] = Policy(str(ROOT / case["model"]), master)
        obs = json.loads((ROOT / case["obs"]).read_text(encoding="utf-8"))
        out = policy.decide(obs)
        probs = out["probs"]
        problems = []
        if out["action"] != case["action"]:
            problems.append(f"action {out['action']} != {case['action']}")
        if out["action"] not in [list(a) for a in obs["legal"]]:
            problems.append("action not in legal")
        if len(probs) != len(obs["legal"]):
            problems.append(f"{len(probs)} probs for {len(obs['legal'])} legal actions")
        elif not all(math.isfinite(p) and p >= 0 for p in probs) or abs(sum(probs) - 1) > 1e-5:
            problems.append("probs are not a distribution")
        elif max(abs(p - q) for p, q in zip(probs, case["probs"])) > 1e-3:
            problems.append("probs differ by more than 0.001")
        for k, v in case["score_quantiles"].items():
            if abs(out["score_quantiles"][k] - v) > 0.01 * max(v, 1):
                problems.append(f"score quantile {k} {out['score_quantiles'][k]} != {v}")
        failed += bool(problems)
        print(("FAIL " if problems else "ok   ") + f"{case['model']}  {case['obs']}" +
              (": " + "; ".join(problems) if problems else ""))
    print(f"{len(cases) - failed}/{len(cases)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
