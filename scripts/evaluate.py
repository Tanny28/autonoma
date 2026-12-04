"""Run the evaluation arms on a labelled scenario set and write the comparison (#32).

    PYTHONPATH=src python scripts/evaluate.py results/scenarios/elec2_scenarios.jsonl

If `<scenarios>.thresholds.json` exists (written by build_scenario_set.py), the
drift thresholds of arms 1-3 are set from it, as in the preliminary experiment's
calibrated setup. Without it the off-the-shelf defaults are used.

Arms 1-3 always run. Arms 5-6 (LLM agent, with and without memory) run when
GROQ_API_KEY is set; their replies are cached under results/llm_cache, so a
rerun costs nothing. Arm 4 (classifier, #31) is added here once it exists.

Episodes are fed in file order, which matters for arm 6: memory only holds
episodes that came earlier.
"""

import json
import os
import sys
from pathlib import Path

from autonoma.agent import arms as arms_mod
from autonoma.agent import rules as rules_mod
from autonoma.agent.arms import alert_only, always_retrain
from autonoma.agent.llm import GroqComplete, LLMAgent
from autonoma.agent.memory import IncidentMemory
from autonoma.agent.rules import RuleArm
from autonoma.core.bundle import read_jsonl
from autonoma.evaluation.metrics import evaluate

OUT = Path("results/evaluation")


def calibrate(thresholds: Path) -> dict[str, float] | None:
    """Set the arms' drift thresholds from the calibration file, if there is one."""
    if not thresholds.exists():
        return None
    t = json.loads(thresholds.read_text())
    arms_mod.PSI_DRIFT = t["psi"]
    arms_mod.KS_PVALUE_DRIFT = 0.0  # calibrated setup: PSI and accuracy only
    # rules.py imports ACCURACY_DROP by value, so it is set in both modules.
    arms_mod.ACCURACY_DROP = rules_mod.ACCURACY_DROP = t["accuracy_drop"]
    return t


def main(scenarios: Path) -> None:
    rows = read_jsonl(scenarios)
    thresholds = calibrate(scenarios.with_suffix(".thresholds.json"))
    arms = {
        "1 alert-only": lambda: alert_only,
        "2 always-retrain": lambda: always_retrain,
        "3 threshold rules": RuleArm,
    }
    llm = None
    if os.getenv("GROQ_API_KEY"):
        llm = GroqComplete()
        OUT.mkdir(parents=True, exist_ok=True)
        memory_db = OUT / "incident_memory.db"
        memory_db.unlink(missing_ok=True)  # each run starts with an empty memory
        arms["5 llm agent"] = lambda: LLMAgent(llm)
        # ponytail: the faithfulness replay reuses this memory as it stands at the end of
        # the run, slightly more than the agent knew at decision time.
        memory = IncidentMemory(f"sqlite:///{memory_db}")
        arms["6 llm agent + memory"] = lambda: LLMAgent(llm, memory)

    report = evaluate(arms, rows)
    report["thresholds"] = thresholds or "off-the-shelf defaults"
    if llm:
        report["llm_usage"] = {
            "model": llm.model,
            "api_calls": llm.api_calls,
            "cache_hits": llm.cache_hits,
            "prompt_tokens": llm.prompt_tokens,
            "completion_tokens": llm.completion_tokens,
        }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
