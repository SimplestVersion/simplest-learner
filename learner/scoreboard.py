"""The scoreboard: one plain-text table of every experiment, read from results/*.json.

`run_all.py` prints it and saves it as results/summary.txt; the notebook shows it too.
Numbers are "median [min-max]" over seeds. "never" means the target wasn't reached
within the budget.
"""

import json
import math
from pathlib import Path

import numpy as np


def tries_text(values: list[int | None]) -> str:
    """Median [min-max] of tries to target, where None means never."""
    numbers = sorted(math.inf if v is None else v for v in values)
    median = float(np.median(numbers)) if numbers else math.nan

    def show(x: float) -> str:
        return "never" if math.isinf(x) else f"{x:,.0f}"

    if len(numbers) == 1:
        return show(numbers[0])
    return f"{show(median)} [{show(numbers[0])}-{show(numbers[-1])}]"


def spread_text(values: list[float], scale: float = 1.0, digits: int = 1) -> str:
    """Median [min-max] of plain numbers (e.g. accuracy, scale=100 for percent)."""
    numbers = [v * scale for v in values if v is not None]
    if not numbers:
        return "-"
    if len(numbers) == 1:
        return f"{numbers[0]:.{digits}f}"
    return f"{np.median(numbers):.{digits}f} [{min(numbers):.{digits}f}-{max(numbers):.{digits}f}]"


def reached_text(values: list[int | None]) -> str:
    return f"{sum(v is not None for v in values)}/{len(values)}"


def by_learner(runs: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for run in runs:
        groups.setdefault(run["learner"], []).append(run)
    return groups


def line_section(e1: dict) -> list[str]:
    s = e1["meta"]["settings"]
    lines = [
        f"E1  The line (2 knobs). Target: score within {round((s['LINE_TARGET_RATIO'] - 1) * 100)}% of the best line "
        f"({e1['best_score']:.4f}). Budget {s['LINE_BUDGET']:,} tries, {len(s['LINE_SEEDS'])} seeds.",
        f"    {'learner':<11}{'tries to target':<26}{'reached':<10}{'seconds':<10}",
    ]
    for learner, runs in by_learner(e1["runs"]).items():
        tries = [r["reached_target_at"] for r in runs]
        lines.append(
            f"    {learner:<11}{tries_text(tries):<26}{reached_text(tries):<10}{spread_text([r['seconds'] for r in runs], digits=3):<10}"
        )
    lines.append("    Compass step-size sweep from (0, 0), score after " + f"{s['LINE_SWEEP_STEPS']} steps:")
    for step, sweep in e1["step_size_sweep"].items():
        final = sweep["scores"][-1]
        lines.append(f"      step {step:<5} -> {'not finite' if final is None else f'{final:.4g}'}")
    return lines


def paint_section(e2: dict) -> list[str]:
    s = e2["meta"]["settings"]
    lines = [
        f"E2  Paint the cat (knobs = pixels). Target: score at {s['PAINT_TARGET_FRACTION']:.0%} of the start. "
        f"Budget {s['PAINT_BUDGET']:,} tries, {len(s['SEEDS'])} seeds.",
        f"    {'canvas':<8}{'knobs':<7}{'learner':<11}{'setting':<14}{'tries to target':<30}{'reached':<9}{'kept':<15}{'seconds':<10}",
    ]
    for canvas in e2["canvases"]:
        side = canvas["side"]
        for learner, runs in by_learner(canvas["runs"]).items():
            tries = [r["reached_target_at"] for r in runs]
            setting = ", ".join(f"{v:g}" for v in runs[0]["settings"].values()) or "-"
            kept = (
                spread_text([r["acceptance"]["overall"] for r in runs], 100, 0) + "%"
                if "acceptance" in runs[0]
                else "-"
            )
            lines.append(
                f"    {f'{side}x{side}':<8}{side * side:<7}{learner:<11}{setting:<14}{tries_text(tries):<30}"
                f"{reached_text(tries):<9}{kept:<15}{spread_text([r['seconds'] for r in runs], digits=2):<10}"
            )
    return lines


def doodle_section(e3: dict) -> list[str]:
    s = e3["meta"]["settings"]
    lines = [
        f"E3  Doodle classifiers. {s['DOODLE_BUDGET']:,} tries each, {len(s['SEEDS'])} seeds, "
        "settings picked on validation accuracy (seed 0). Test accuracy in %.",
        f"    {'problem':<13}{'knobs':<9}{'chance':<8}{'learner':<11}{'setting':<9}{'test accuracy':<22}"
        f"{'kept':<15}{'seconds (learning)':<20}",
    ]
    for problem in e3["problems"]:
        for learner, runs in by_learner(problem["final_runs"]).items():
            setting = ", ".join(f"{v:g}" for v in runs[0]["settings"].values()) or "-"
            kept = (
                spread_text([r["acceptance"]["overall"] for r in runs], 100, 0) + "%"
                if "acceptance" in runs[0]
                else "-"
            )
            lines.append(
                f"    {problem['name']:<13}{problem['knobs']:<9,}{problem['chance_accuracy']:<8.0%}{learner:<11}{setting:<9}"
                f"{spread_text([r['test_accuracy'] for r in runs], 100):<22}{kept:<15}"
                f"{spread_text([r['seconds_learning'] for r in runs], digits=1):<20}"
            )
    return lines


def breaks_section(e4: dict) -> list[str]:
    lines = [
        f"E4  The compass breaks: {e4['problem']}, {e4['steps']:,} steps, seed 0.",
        f"    {'step':<7}{'final score':<14}{'validation accuracy':<21}{'dead hidden units':<18}",
    ]
    for run in e4["runs"]:
        score = run["final_score"]
        lines.append(
            f"    {run['step_size']:<7g}{'not finite' if score is None else f'{score:.4f}':<14}"
            f"{run['final_validation_accuracy'] * 100:<21.1f}{run['diagnosis']['dead_hidden_units']:<18}"
        )
    return lines


def real_section(e5: dict) -> list[str]:
    verdict = "PASS" if e5["passed"] else "FAIL"
    return [
        f"E5  The real thing: our compass vs torch.optim.SGD on {e5['problem']}, {e5['steps']} steps: {verdict}. "
        f"Max relative difference {e5['max_relative_difference']:.2e} (threshold {e5['tolerance']:g}), torch {e5['torch_version']}."
    ]


def cost_section(e6: dict) -> list[str]:
    lines = [
        "E6  What one call costs (median of "
        f"{e6['repeats']} calls, 1 thread). A compass step = one score() + one direction().",
        f"    {'problem':<13}{'knobs':<9}{'score() ms':<12}{'direction() ms':<16}{'compass step in tries':<22}",
    ]
    for row in e6["problems"]:
        lines.append(
            f"    {row['problem']:<13}{row['knobs']:<9,}{row['score_ms']:<12.3f}{row['direction_ms']:<16.3f}"
            f"{row['compass_step_in_tries']:<22.1f}"
        )
    return lines


def build(folder: Path, timings: dict[str, float] | None = None) -> str:
    """The whole scoreboard as text, from whichever results files exist in `folder`."""

    def load(name: str) -> dict | None:
        path = folder / f"{name}.json"
        return json.loads(path.read_text()) if path.exists() else None

    sections = [
        ("e1_line", line_section),
        ("e2_paint", paint_section),
        ("e3_doodles", doodle_section),
        ("e4_compass_breaks", breaks_section),
        ("e5_real_thing", real_section),
        ("e6_cost", cost_section),
    ]
    lines = [
        "DUMBEST LEARNER: THE SCOREBOARD",
        "median [min-max] over seeds; 'never' = target not reached in the budget",
        "",
    ]
    for name, section in sections:
        content = load(name)
        if content is not None:
            lines += section(content) + [""]
    if timings:
        lines.append("Wall time per step of run_all.py:")
        lines += [f"    {name:<8}{seconds / 60:6.1f} min" for name, seconds in timings.items()]
        lines.append(f"    {'total':<8}{sum(timings.values()) / 60:6.1f} min")
    return "\n".join(lines) + "\n"
