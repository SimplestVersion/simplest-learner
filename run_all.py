"""Run every experiment in the episode and write the results. Start here.

    uv run python run_all.py              # everything, the real numbers (about 20 minutes on a 16-core desktop)
    uv run python run_all.py --quick      # a 1-minute smoke test, written to results/quick/
    uv run python run_all.py --only E2    # just one experiment (data is always checked first)
    uv run python run_all.py --skip-torch # everything except E5 (no PyTorch needed)

A guided tour of the project, in the order it runs:

    data  Download (or check) the Quick, Draw! doodles: learner/data.py.
    E1    The line. 2 knobs. All three learners race to fit a line to dots, then
          the compass's step size is turned up until it breaks.
    E2    Paint the cat. The knobs are pixels, so we can choose how many there
          are (4 up to 784) and watch what more knobs do to each learner.
    E3    Doodle classifiers. Real (small) AI: models that tell cats from fish,
          up to 100,996 knobs. Each learner gets the same 3,000 tries.
    E4    The compass breaks on the doodle net: too big a step and it gets stuck.
    E5    The real thing: our compass against PyTorch's, step for step.
    E6    What a try costs: a compass step is more expensive than a guess. How much?

The learners themselves are tiny: learner/lottery.py, learner/hiker.py,
learner/compass.py. The problems they solve are in learner/problems.py.
Every setting is in config.py.
"""

import os

import config

# Pin numpy to one thread per process BEFORE numpy is imported, so every
# stopwatch reading is "one CPU core's worth of work" for every learner.
for variable in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[variable] = str(config.THREADS_PER_PROCESS)

import argparse  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from functools import partial  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402

from learner import compass, data, results, scoreboard  # noqa: E402
from learner.hiker import nudge_all_knobs  # noqa: E402
from learner.logbook import Logbook  # noqa: E402
from learner.models import relu, softmax, unpack_net  # noqa: E402
from learner.problems import make_doodle, make_line, make_paint  # noqa: E402
from learner.race import learner_dice, race, start_knobs  # noqa: E402

# `--quick` swaps in these smaller values: same code, tiny budgets, one seed.
QUICK = {
    "SEEDS": [0],
    "LINE_SEEDS": [0, 1, 2],
    "PAINT_SIDES": [2, 7, 28],
    "PAINT_BUDGET": 20_000,
    "PAINT_FILM_TRIES": 1_000,
    "DOODLE_BUDGET": 200,
    "BREAK_STEPS": 50,
    "REAL_STEPS": 10,
    "COST_REPEATS": 5,
}


def settings(quick: bool) -> SimpleNamespace:
    """Every UPPERCASE value from config.py (with the --quick swaps, if asked)."""
    values = {name: getattr(config, name) for name in dir(config) if name.isupper()}
    if quick:
        values.update(QUICK)
    return SimpleNamespace(**values)


def used(cfg: SimpleNamespace, *prefixes: str) -> dict:
    """The config values an experiment used (by name prefix), for its results header."""
    return {name: value for name, value in vars(cfg).items() if name.startswith(prefixes)}


def as_pixels(canvases: list[np.ndarray], side: int) -> np.ndarray:
    """Canvases (0..1) as a compact stack of 8-bit pictures (0..255), shape (count, side, side)."""
    return np.round(np.stack(canvases) * 255).astype(np.uint8).reshape(-1, side, side)


# ---------------------------------------------------------------------------
# data: get the doodles and prove they're the right files
# ---------------------------------------------------------------------------


def step_data(cfg: SimpleNamespace, out: Path) -> None:
    started = time.perf_counter()
    files = {name: data.download(name) for name in cfg.DOODLE_CLASSES}
    for name, info in files.items():
        print(
            f"  {name:<6} {info['doodles']:>7,} doodles  sha256 {info['sha256'][:16]}  matches episode: {info['matches_episode']}"
        )
    numbers = {
        "files": files,
        "piles_per_class": {
            "train": cfg.TRAIN_PER_CLASS,
            "validation": cfg.VALIDATION_PER_CLASS,
            "test": cfg.TEST_PER_CLASS,
        },
        "attribution": "Doodles: Quick, Draw! dataset by Google, CC BY 4.0, https://github.com/googlecreativelab/quickdraw-dataset",
    }
    results.save(
        out,
        "data",
        numbers,
        used(cfg, "DOODLE", "TRAIN", "VALIDATION", "TEST", "SPLIT", "REQUIRE"),
        time.perf_counter() - started,
    )


# ---------------------------------------------------------------------------
# E1. The line: 2 knobs
# ---------------------------------------------------------------------------


def e1_line(cfg: SimpleNamespace, out: Path) -> None:
    started = time.perf_counter()
    problem = make_line()
    target = cfg.LINE_TARGET_RATIO * problem.facts["best_score"]
    learners = {
        "lottery": {},
        "hiker_all": {"nudge_size": cfg.LINE_HIKER_NUDGE},
        "compass": {"step_size": cfg.LINE_COMPASS_STEP},
    }

    # The race: every learner, every seed, until it's within 10% of the best line.
    runs = []
    for learner, learner_settings in learners.items():
        for seed in cfg.LINE_SEEDS:
            first_seed = seed == cfg.LINE_SEEDS[0]
            log = Logbook(target=target, score_every=1 if first_seed else cfg.LINE_BUDGET)  # full curve for seed 0 only
            run, log, record = race(problem, learner, seed, cfg.LINE_BUDGET, log, **learner_settings)
            record["final_knobs"] = run.knobs
            runs.append(record)
        tries = [r["reached_target_at"] for r in runs if r["learner"] == learner]
        print(f"  {learner:<10} tries to target: {scoreboard.tries_text(tries)}")

    # The compass breaks: same start (0, 0), different step sizes, fixed number of steps.
    sweep = {}
    for step_size in cfg.LINE_STEP_SIZES:
        keep_path = step_size in cfg.LINE_TRAJECTORY_STEP_SIZES
        tries = cfg.LINE_SWEEP_STEPS + 1  # the score before step 1, then after each step
        log = Logbook(score_every=1, snapshot_at=range(1, tries + 1) if keep_path else ())
        start = np.array(cfg.LINE_SWEEP_START, dtype=float)
        compass.learn(problem, start, tries, learner_dice(0), log, step_size=step_size)
        sweep[str(step_size)] = {"scores": [score for _, score in log.scores]}
        if keep_path:
            sweep[str(step_size)]["knobs"] = [log.snapshots[t] for t in sorted(log.snapshots)]
        print(f"  compass step {step_size:<4}: score after {cfg.LINE_SWEEP_STEPS} steps = {log.last[1]:.4g}")

    numbers = {
        "points": {"x": problem.facts["x"], "y": problem.facts["y"]},
        "best_knobs": problem.facts["best_knobs"],
        "best_score": problem.facts["best_score"],
        "target_score": target,
        "runs": runs,
        "step_size_sweep": sweep,
    }
    results.save(out, "e1_line", numbers, used(cfg, "LINE"), time.perf_counter() - started)


# ---------------------------------------------------------------------------
# E2. Paint the cat: the knobs are the pixels
# ---------------------------------------------------------------------------


def paint_race(cfg, problem, learner, seed, learner_settings, snapshot_at=(), budget=None, with_target=True):
    """One painting run. Returns (record, logbook)."""
    target = cfg.PAINT_TARGET_FRACTION * problem.facts["start_score"] if with_target else None
    log = Logbook(target=target, score_every=1_000, snapshot_at=snapshot_at)
    run, log, record = race(problem, learner, seed, budget or cfg.PAINT_BUDGET, log, **learner_settings)
    return record, log


def e2_paint(cfg: SimpleNamespace, out: Path) -> None:
    started = time.perf_counter()
    save_paint_target(cfg, out)
    canvases_npz: dict[str, np.ndarray] = {}
    canvases = []
    chosen_all_pixel_nudge = {}

    for side in cfg.PAINT_SIDES:
        problem = make_paint(side)
        first_seed = cfg.SEEDS[0]
        snapshot_at = cfg.PAINT_SNAPSHOT_TRIES if side in cfg.PAINT_SNAPSHOT_SIDES else ()

        # Tune the all-pixel hiker's nudge on the first seed: fewest tries to target wins
        # (if none gets there, the lowest final score wins).
        tuning = [
            paint_race(cfg, problem, "hiker_all", first_seed, {"nudge_size": s})[0] for s in cfg.PAINT_ALL_PIXEL_NUDGES
        ]
        best = min(tuning, key=lambda r: (r["reached_target_at"] or np.inf, r["final_score"]))
        chosen_all_pixel_nudge[side] = best["settings"]["nudge_size"]

        learners = {
            "lottery": {},
            "hiker_one": {"nudge_size": cfg.PAINT_ONE_PIXEL_NUDGE},
            "hiker_all": {"nudge_size": chosen_all_pixel_nudge[side]},
            "compass": {"step_size": cfg.PAINT_COMPASS_STEP},
        }
        runs = []
        for learner, learner_settings in learners.items():
            for seed in cfg.SEEDS:
                snaps = snapshot_at if seed == first_seed else ()
                record, log = paint_race(cfg, problem, learner, seed, learner_settings, snaps)
                runs.append(record)
                if snaps:
                    shown = sorted(log.snapshots)
                    canvases_npz[f"snapshots_{side}_{learner}"] = as_pixels([log.snapshots[t] for t in shown], side)
                    canvases_npz[f"snapshots_{side}_{learner}_tries"] = np.array(shown)
            tries = [r["reached_target_at"] for r in runs if r["learner"] == learner]
            print(f"  {side:>2}x{side:<2} {learner:<10} tries to target: {scoreboard.tries_text(tries)}")

        canvases.append(
            {
                "side": side,
                "knobs": side * side,
                "start_score": problem.facts["start_score"],
                "target_score": cfg.PAINT_TARGET_FRACTION * problem.facts["start_score"],
                "hiker_all_tuning": tuning,
                "runs": runs,
            }
        )

    # The film: every learner at 28x28 for the first 10,000 tries (no stopping at the
    # target), a frame every 50 tries plus every try for the first 50.
    film_side = cfg.PAINT_FILM_SIDE
    problem = make_paint(film_side)
    film_at = sorted(
        set(range(1, cfg.PAINT_FILM_EVERY_TRY_UNTIL + 1))
        | set(range(cfg.PAINT_FILM_EVERY, cfg.PAINT_FILM_TRIES + 1, cfg.PAINT_FILM_EVERY))
    )
    film_learners = {
        "lottery": {},
        "hiker_one": {"nudge_size": cfg.PAINT_ONE_PIXEL_NUDGE},
        "hiker_all": {"nudge_size": chosen_all_pixel_nudge.get(film_side, cfg.PAINT_ALL_PIXEL_NUDGES[0])},
        "compass": {"step_size": cfg.PAINT_COMPASS_STEP},
    }
    canvases_npz["film_tries"] = np.array(film_at)
    for learner, learner_settings in film_learners.items():
        _, log = paint_race(
            cfg, problem, learner, cfg.SEEDS[0], learner_settings, film_at, cfg.PAINT_FILM_TRIES, with_target=False
        )
        canvases_npz[f"film_{learner}"] = as_pixels([log.snapshots[t] for t in film_at], film_side)
        if learner == "lottery":  # the lottery's kept canvas barely changes; its tickets are the static
            canvases_npz["film_lottery_tickets"] = as_pixels([log.tried_snapshots[t] for t in film_at], film_side)

    np.savez_compressed(out / "e2_paint_canvases.npz", **canvases_npz)
    numbers = {
        "target_index_in_cat_training_pile": cfg.PAINT_TARGET_INDEX,
        "score": "sum over pixels of (canvas - target)^2",
        "chosen_all_pixel_nudge": chosen_all_pixel_nudge,
        "canvases": canvases,
        "canvases_file": "e2_paint_canvases.npz",
    }
    results.save(out, "e2_paint", numbers, used(cfg, "PAINT", "SEEDS"), time.perf_counter() - started)


def save_paint_target(cfg: SimpleNamespace, out: Path) -> None:
    """results/paint_target.png: the cat we paint, at every canvas size."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sides = sorted(set(cfg.PAINT_SIDES) | {28}, reverse=True)
    figure, axes = plt.subplots(1, len(sides), figsize=(2.2 * len(sides), 2.4))
    for axis, side in zip(np.atleast_1d(axes), sides):
        axis.imshow(data.paint_target(side).reshape(side, side), cmap="gray_r", vmin=0, vmax=1)
        axis.set_title(f"{side}x{side}", fontsize=10)
        axis.axis("off")
    figure.suptitle(f"Paint target: cat #{cfg.PAINT_TARGET_INDEX} in the training pile", fontsize=10)
    figure.tight_layout()
    figure.savefig(out / "paint_target.png", dpi=100)
    plt.close(figure)


# ---------------------------------------------------------------------------
# E3 and E4 run many independent jobs, side by side, one process each.
# ---------------------------------------------------------------------------


def doodle_job(job: dict) -> dict:
    """One learner, one doodle problem, one seed. Runs in its own process."""
    problem = make_doodle(job["problem"])
    log = Logbook(
        score_every=job["score_every"],
        check=lambda knobs: problem.accuracy(knobs, "validation"),
        check_every=job["check_every"],
        snapshot_at=job.get("diagnose_at", ()),
    )
    run, log, record = race(problem, job["learner"], job["seed"], job["budget"], log, **job["settings"])
    record["train_accuracy"] = problem.accuracy(run.knobs, "train")
    record["validation_accuracy"] = problem.accuracy(run.knobs, "validation")
    if record["check_curve"][-1][0] != run.tries:  # make the validation curve end on the final try
        record["check_curve"].append((run.tries, record["validation_accuracy"]))
    if job.get("with_test"):
        record["test_accuracy"] = problem.accuracy(run.knobs, "test")
    if "diagnose_at" in job:  # E4: look inside the net along the way, and at the end
        record["diagnosis"] = diagnose_net(problem, run.knobs)
        record["diagnosis_along_the_way"] = {
            tries: diagnose_net(problem, knobs) for tries, knobs in sorted(log.snapshots.items())
        }
    return {"record": record, "knobs": None if job.get("with_test") else run.knobs}


def run_jobs(jobs: list[dict], processes: int) -> list[dict]:
    """Run jobs side by side. The biggest go first so the last one to finish isn't a giant."""
    jobs = sorted(jobs, key=lambda job: job["cost"], reverse=True)
    done = []
    with ProcessPoolExecutor(max_workers=processes) as pool:
        futures = [pool.submit(doodle_job, job) for job in jobs]
        for future in as_completed(futures):
            result = future.result()
            r = result["record"]
            print(
                f"  [{len(done) + 1:>3}/{len(jobs)}] {r['problem']:<12} {r['learner']:<10} {str(r['settings']):<24} "
                f"seed {r['seed']}  validation {r['validation_accuracy']:.3f}  {r['seconds']:6.1f} s",
                flush=True,
            )
            done.append(result)
    return done


def job_cost(problem: str, learner: str, budget: int) -> float:
    """A rough guess of how long a job takes, only used to start the big ones first."""
    spec = config.DOODLE_PROBLEMS[problem]
    size = spec["side"] ** 2 * (spec["hidden"] or len(spec["classes"]))
    return size * budget * (3 if learner == "compass" else 1)


# ---------------------------------------------------------------------------
# E3. Doodle classifiers
# ---------------------------------------------------------------------------


def e3_doodles(cfg: SimpleNamespace, out: Path) -> None:
    started = time.perf_counter()
    grid = {
        "lottery": [{}],  # nothing to tune
        "hiker_all": [{"nudge_size": s} for s in cfg.HIKER_NUDGES],
        "hiker_one": [{"nudge_size": cfg.HIKER_ONE_KNOB_MULTIPLIER * s} for s in cfg.HIKER_NUDGES],
        "compass": [{"step_size": s} for s in cfg.COMPASS_STEPS],
    }

    def job(problem, learner, seed, learner_settings, with_test):
        return {
            "problem": problem,
            "learner": learner,
            "seed": seed,
            "settings": learner_settings,
            "budget": cfg.DOODLE_BUDGET,
            "score_every": cfg.SCORE_EVERY,
            "check_every": cfg.VALIDATION_EVERY,
            "with_test": with_test,
            "cost": job_cost(problem, learner, cfg.DOODLE_BUDGET),
        }

    # Round 1 (tuning): every setting on the first seed. Test accuracy is NOT measured here.
    first = cfg.SEEDS[0]
    print(f"  round 1: tuning on seed {first}")
    tuning_jobs = [
        job(p, learner, first, s, False)
        for p in cfg.DOODLE_PROBLEMS
        for learner, options in grid.items()
        for s in options
    ]
    tuning = run_jobs(tuning_jobs, cfg.PARALLEL_PROCESSES)

    # Pick each learner's setting by validation accuracy only (ties: the earlier setting in the list).
    chosen = {}
    for p in cfg.DOODLE_PROBLEMS:
        for learner, options in grid.items():
            candidates = [t for t in tuning if t["record"]["problem"] == p and t["record"]["learner"] == learner]
            candidates.sort(key=lambda t: options.index(t["record"]["settings"]))
            chosen[p, learner] = max(candidates, key=lambda t: t["record"]["validation_accuracy"])

    # Round 2: the chosen setting on the other seeds, now with test accuracy.
    print(f"  round 2: chosen settings on seeds {cfg.SEEDS[1:]}")
    final_jobs = [
        job(p, learner, seed, chosen[p, learner]["record"]["settings"], True)
        for (p, learner) in chosen
        for seed in cfg.SEEDS[1:]
    ]
    finals = run_jobs(final_jobs, cfg.PARALLEL_PROCESSES)

    problems = []
    for p in cfg.DOODLE_PROBLEMS:
        problem = make_doodle(p)
        final_runs = []
        for learner in grid:
            # The tuning run on the first seed is that seed's final run: score its test accuracy now, once.
            seed_zero = chosen[p, learner]
            seed_zero["record"]["test_accuracy"] = problem.accuracy(seed_zero["knobs"], "test")
            others = [f["record"] for f in finals if f["record"]["problem"] == p and f["record"]["learner"] == learner]
            final_runs += [seed_zero["record"]] + sorted(others, key=lambda r: r["seed"])
        problems.append(
            {
                "name": p,
                "knobs": problem.knob_count,
                "classes": problem.facts["classes"],
                "side": problem.facts["side"],
                "hidden": problem.facts["hidden"],
                "chance_accuracy": problem.facts["chance_accuracy"],
                "chosen_settings": {learner: chosen[p, learner]["record"]["settings"] for learner in grid},
                "tuning_runs": sorted(
                    [
                        {k: v for k, v in t["record"].items() if k != "test_accuracy"}
                        for t in tuning
                        if t["record"]["problem"] == p
                    ],
                    key=lambda r: (list(grid).index(r["learner"]), grid[r["learner"]].index(r["settings"])),
                ),
                "final_runs": final_runs,
            }
        )
        for learner, runs in scoreboard.by_learner(final_runs).items():
            print(
                f"  {p:<12} {learner:<10} test accuracy {scoreboard.spread_text([r['test_accuracy'] for r in runs], 100)} %"
            )

    results.save(
        out,
        "e3_doodles",
        {"problems": problems},
        used(cfg, "DOODLE", "HIKER", "COMPASS", "SEEDS", "SCORE", "VALIDATION", "ACCEPT", "PARALLEL"),
        time.perf_counter() - started,
    )


# ---------------------------------------------------------------------------
# E4. The compass breaks on the doodle net
# ---------------------------------------------------------------------------


def diagnose_net(problem, knobs) -> dict:
    """Look inside a trained net to see WHY it scores what it scores (used for E4).

    - dead hidden units: units that output 0 for every training doodle. A dead
      unit passes no direction back, so the compass can never revive it.
    - the predicted classes: a stuck net often says the same class for everything.
    - how sure it is: the average top probability (0.25 = shrugging between 4 classes).
    """
    images, labels = problem.facts["piles"]["train"]
    hidden, n_classes = problem.facts["hidden"], problem.facts["n_classes"]
    if not np.all(np.isfinite(knobs)):
        return {"finite": False, "dead_hidden_units": None}
    weights1, biases1, weights2, biases2 = unpack_net(knobs, images.shape[1], hidden, n_classes)
    hidden_units = relu(images @ weights1 + biases1)
    class_scores = hidden_units @ weights2 + biases2
    probabilities = softmax(class_scores)
    predicted = class_scores.argmax(axis=1)
    return {
        "finite": True,
        "dead_hidden_units": int((hidden_units.max(axis=0) == 0).sum()),
        "hidden_units": hidden,
        "zero_outputs_fraction": float((hidden_units == 0).mean()),
        "predicted_class_counts": np.bincount(predicted, minlength=n_classes).tolist(),
        "mean_top_probability": float(probabilities.max(axis=1).mean()),
        "mean_probability_per_class": probabilities.mean(axis=0).tolist(),
        "output_biases": biases2.tolist(),
        "largest_knob": float(np.abs(knobs).max()),
    }


def e4_compass_breaks(cfg: SimpleNamespace, out: Path) -> None:
    started = time.perf_counter()
    steps = cfg.BREAK_STEPS
    jobs = [
        {
            "problem": cfg.BREAK_PROBLEM,
            "learner": "compass",
            "seed": cfg.SEEDS[0],
            "settings": {"step_size": step_size},
            "budget": steps + 1,  # the score before step 1, then after each step
            "score_every": 1,
            "check_every": cfg.BREAK_VALIDATION_EVERY,
            "diagnose_at": [t for t in (1, 2, 3, 6, 11, 51, 101, 501) if t <= steps]
            + [steps + 1],  # tries (try t = after t-1 steps)
            "cost": 1,
        }
        for step_size in cfg.BREAK_STEP_SIZES
    ]
    finished = sorted(
        (f["record"] for f in run_jobs(jobs, cfg.PARALLEL_PROCESSES)), key=lambda r: r["settings"]["step_size"]
    )
    runs = [
        {
            "step_size": r["settings"]["step_size"],
            "scores": [score for _, score in r["score_curve"]],
            "validation_accuracy": r["check_curve"],
            "final_score": r["final_score"],
            "final_validation_accuracy": r["validation_accuracy"],
            "steps_taken": r["direction_calls"],
            "seconds": r["seconds"],
            "diagnosis": r["diagnosis"],
            "diagnosis_along_the_way": r["diagnosis_along_the_way"],  # keyed by try (try t = after t-1 steps)
        }
        for r in finished
    ]
    numbers = {
        "problem": cfg.BREAK_PROBLEM,
        "steps": steps,
        "chance_accuracy": 0.25,
        "chance_score": float(np.log(4)),
        "runs": runs,
    }
    results.save(
        out, "e4_compass_breaks", numbers, used(cfg, "BREAK", "SEEDS", "PARALLEL"), time.perf_counter() - started
    )


# ---------------------------------------------------------------------------
# E5. The real thing: our compass against PyTorch's
# ---------------------------------------------------------------------------


def e5_real_thing(cfg: SimpleNamespace, out: Path) -> None:
    import torch  # only this experiment needs PyTorch

    started = time.perf_counter()
    torch.set_num_threads(cfg.THREADS_PER_PROCESS)
    problem = make_doodle(cfg.REAL_PROBLEM)
    start = start_knobs(problem, cfg.SEEDS[0])
    tries = cfg.REAL_STEPS + 1  # the score before step 1, then after each step

    # Ours.
    log = Logbook(score_every=1)
    ours_run = compass.learn(problem, start, tries, learner_dice(0), log, step_size=cfg.REAL_STEP_SIZE)
    ours = np.array([score for _, score in log.scores])

    # PyTorch's: the same net built from torch.nn layers, loaded with our exact starting knobs.
    # float64 on both sides, so any difference is a real difference, not rounding.
    images, labels = problem.facts["piles"]["train"]
    hidden, n_classes = problem.facts["hidden"], problem.facts["n_classes"]
    weights1, biases1, weights2, biases2 = unpack_net(start, images.shape[1], hidden, n_classes)
    model = torch.nn.Sequential(
        torch.nn.Linear(images.shape[1], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, n_classes)
    ).double()
    with torch.no_grad():  # torch stores weights as (outputs x inputs): ours transposed
        model[0].weight.copy_(torch.from_numpy(weights1.T))
        model[0].bias.copy_(torch.from_numpy(biases1))
        model[2].weight.copy_(torch.from_numpy(weights2.T))
        model[2].bias.copy_(torch.from_numpy(biases2))
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg.REAL_STEP_SIZE)
    loss_function = torch.nn.CrossEntropyLoss()
    x, y = torch.from_numpy(images), torch.from_numpy(labels)
    theirs = []
    for step in range(tries):
        optimizer.zero_grad()
        loss = loss_function(model(x), y)
        theirs.append(loss.item())
        if step == tries - 1:
            break
        loss.backward()
        optimizer.step()
    theirs = np.array(theirs)

    relative = np.abs(ours - theirs) / np.abs(theirs)
    torch_final = np.concatenate(
        [
            model[0].weight.detach().numpy().T.ravel(),
            model[0].bias.detach().numpy(),
            model[2].weight.detach().numpy().T.ravel(),
            model[2].bias.detach().numpy(),
        ]
    )
    passed = bool(np.all(relative <= cfg.REAL_TOLERANCE))
    print(f"  max relative difference {relative.max():.3e}  ->  {'PASS' if passed else 'FAIL'}")
    numbers = {
        "problem": cfg.REAL_PROBLEM,
        "steps": cfg.REAL_STEPS,
        "step_size": cfg.REAL_STEP_SIZE,
        "tolerance": cfg.REAL_TOLERANCE,
        "torch_version": torch.__version__,
        "dtype": "float64 on both sides",
        "ours": ours,
        "torch": theirs,
        "relative_difference": relative,
        "max_relative_difference": float(relative.max()),
        "max_final_knob_difference": float(np.abs(ours_run.knobs - torch_final).max()),
        "passed": passed,
    }
    results.save(out, "e5_real_thing", numbers, used(cfg, "REAL", "SEEDS", "THREADS"), time.perf_counter() - started)
    if not passed:
        raise SystemExit("E5 FAILED: our compass and PyTorch disagree. Stop and find out why.")


# ---------------------------------------------------------------------------
# E6. What one try costs
# ---------------------------------------------------------------------------


def median_milliseconds(function, argument, repeats: int) -> float:
    """How long one call of function(argument) takes, in milliseconds (the median of `repeats` calls)."""
    function(argument)  # warm up once (first calls can be slow for reasons that have nothing to do with the learner)
    times = []
    for _ in range(repeats):
        started = time.perf_counter()
        function(argument)
        times.append(time.perf_counter() - started)
    return float(np.median(times) * 1000)


def e6_cost(cfg: SimpleNamespace, out: Path) -> None:
    started = time.perf_counter()
    rows = []
    for name in cfg.DOODLE_PROBLEMS:
        problem = make_doodle(name)
        knobs = start_knobs(problem, cfg.SEEDS[0])
        rng = np.random.default_rng(0)
        score_ms = median_milliseconds(problem.score, knobs, cfg.COST_REPEATS)
        direction_ms = median_milliseconds(problem.direction, knobs, cfg.COST_REPEATS)
        ticket_ms = median_milliseconds(problem.random_knobs, rng, cfg.COST_REPEATS)  # one lottery ticket
        nudge_ms = median_milliseconds(partial(nudge_all_knobs, size=0.01, rng=rng), knobs, cfg.COST_REPEATS)
        rows.append(
            {
                "problem": name,
                "knobs": problem.knob_count,
                "score_ms": score_ms,
                "direction_ms": direction_ms,
                "direction_in_tries": direction_ms / score_ms,
                "compass_step_in_tries": (score_ms + direction_ms) / score_ms,
                "lottery_ticket_ms": ticket_ms,
                "all_knob_nudge_ms": nudge_ms,
            }
        )
        print(
            f"  {name:<12} score {score_ms:8.3f} ms   direction {direction_ms:8.3f} ms   compass step = {rows[-1]['compass_step_in_tries']:.1f} tries"
        )
    results.save(
        out,
        "e6_cost",
        {"repeats": cfg.COST_REPEATS, "threads": cfg.THREADS_PER_PROCESS, "problems": rows},
        used(cfg, "COST", "THREADS", "SEEDS"),
        time.perf_counter() - started,
    )


# ---------------------------------------------------------------------------
# Run it all
# ---------------------------------------------------------------------------

EXPERIMENTS = {
    "E1": e1_line,
    "E2": e2_paint,
    "E3": e3_doodles,
    "E4": e4_compass_breaks,
    "E5": e5_real_thing,
    "E6": e6_cost,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="tiny budgets, one seed; writes to results/quick/")
    parser.add_argument(
        "--only", nargs="+", choices=list(EXPERIMENTS), help="run only these experiments, e.g. --only E2 E4"
    )
    parser.add_argument("--skip-torch", action="store_true", help="skip E5 (the PyTorch check)")
    args = parser.parse_args()

    cfg = settings(args.quick)
    out = config.QUICK_RESULTS_DIR if args.quick else config.RESULTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    chosen = args.only or list(EXPERIMENTS)
    if args.skip_torch and "E5" in chosen:
        chosen.remove("E5")

    timings: dict[str, float] = {}
    for name, step in [("data", step_data)] + [(n, EXPERIMENTS[n]) for n in chosen]:
        print(f"\n=== {name} ===", flush=True)
        started = time.perf_counter()
        step(cfg, out)
        timings[name] = time.perf_counter() - started
        print(f"  ({timings[name]:.1f} s)", flush=True)

    # Keep the timings of earlier runs for the experiments we didn't re-run this time.
    timings_file = out / "timings.json"
    previous = results.load(out, "timings")["seconds"] if timings_file.exists() else {}
    all_timings = {
        name: timings.get(name, previous.get(name))
        for name in ["data", *EXPERIMENTS]
        if name in timings or name in previous
    }
    results.save(out, "timings", {"seconds": all_timings}, {"quick": args.quick, "only": chosen}, sum(timings.values()))

    board = scoreboard.build(out, all_timings)
    (out / "summary.txt").write_text(board)
    print("\n" + board)


if __name__ == "__main__":
    main()
