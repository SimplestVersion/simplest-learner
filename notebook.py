import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="How AI learns, starting from random guessing")

with app.setup:
    # Everything the notebook uses. The learners live in learner/, the knobs in config.py,
    # the recorded numbers in results/ (made by `uv run python run_all.py`).
    import json
    import time

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    import config
    from learner import scoreboard
    from learner.logbook import Logbook
    from learner.problems import make_doodle, make_line, make_paint
    from learner.race import LEARNERS, learner_dice, start_knobs

    LEARNER_COLORS = {"lottery": "#c0392b", "hiker_one": "#e67e22", "hiker_all": "#d4a017", "compass": "#2471a3"}


@app.function
def load_result(name: str) -> dict | None:
    """One results/<name>.json, or None if run_all.py hasn't made it yet."""
    path = config.RESULTS_DIR / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


@app.function
def missing(name: str) -> mo.Html:
    return mo.callout(mo.md(f"`results/{name}` not found. Run `uv run python run_all.py` first."), kind="warn")


@app.function
def canvas_image(canvas, side: int, caption: str | None = None, width: int = 120) -> mo.Html:
    """Draw a canvas of brightnesses (0 = blank, 1 = ink) as a dark-on-white picture."""
    picture = 1.0 - np.asarray(canvas, dtype=float).reshape(side, side)
    return mo.image(picture, vmin=0, vmax=1, width=width, caption=caption, style={"image-rendering": "pixelated"})


@app.function
def run_live(
    problem, learner: str, budget: int, *, target=None, draw=None, redraw_every: int = 0, seed: int = 0, **settings
):
    """Run one learner right here, optionally redrawing the picture every few tries.

    Returns (run, logbook). `draw(tries, knobs, score)` makes whatever should be shown.
    """
    log = Logbook(target=target, score_every=1)

    def watch(tries, knobs, score, kept=None, tried=None):
        every = max(redraw_every, 10 ** (len(str(tries)) - 2))  # redraw less often as the run gets longer
        if draw is not None and redraw_every and (tries == 1 or tries % every == 0):
            mo.output.replace(draw(tries, knobs, score))
            time.sleep(0.03)  # slow down just enough to see it move
        return log(tries, knobs, score, kept=kept, tried=tried)

    run = LEARNERS[learner](problem, start_knobs(problem, seed), budget, learner_dice(seed), watch, **settings)
    return run, log


@app.function
def line_plot(problem, knobs_list, labels, title: str):
    """The dots, and one line per set of knobs."""
    x, y = problem.facts["x"], problem.facts["y"]
    figure, axis = plt.subplots(figsize=(5, 3.4))
    axis.scatter(x, y, s=8, color="#888")
    xs = np.array([-1.0, 1.0])
    for knobs, label in zip(knobs_list, labels):
        axis.plot(xs, knobs[0] * xs + knobs[1], label=label, linewidth=2)
    axis.set_ylim(-5, 6)
    axis.set_title(title, fontsize=10)
    axis.legend(fontsize=8, loc="upper left")
    figure.tight_layout()
    return figure


@app.function
def tries_and_kept_chart(paint_results: dict, doodle_results: dict):
    """Left: tries to paint the cat vs knobs. Right: share of the all-knob hiker's nudges kept vs knobs (doodles)."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6))
    for learner in ["lottery", "hiker_one", "hiker_all", "compass"]:
        points = []
        for canvas in paint_results["canvases"]:
            tries = [r["reached_target_at"] for r in canvas["runs"] if r["learner"] == learner]
            if sum(t is not None for t in tries) * 2 > len(tries):  # most seeds got there
                points.append((canvas["knobs"], np.median([t for t in tries if t is not None])))
        if points:
            left.plot(*zip(*points, strict=True), "o-", color=LEARNER_COLORS[learner], label=learner)
    left.set(
        xscale="log",
        yscale="log",
        xlabel="knobs (pixels)",
        ylabel="tries to paint the cat (median)",
        title="Paint the cat",
    )
    left.legend(fontsize=8)
    # Right: the all-knob hiker on the doodle problems. One line per nudge size (the seed-0 tuning runs),
    # plus the nudge size it actually used (tuned per problem, median over seeds).
    knobs = [p["knobs"] for p in doodle_results["problems"]]
    shades = plt.cm.Greys(np.linspace(0.35, 0.85, len(doodle_results["meta"]["settings"]["HIKER_NUDGES"])))
    for nudge, shade in zip(doodle_results["meta"]["settings"]["HIKER_NUDGES"], shades, strict=True):
        kept = [
            100 * next(r["acceptance"]["overall"] for r in p["tuning_runs"] if r["settings"] == {"nudge_size": nudge})
            for p in doodle_results["problems"]
        ]
        right.plot(knobs, kept, "o-", color=shade, label=f"nudge {nudge:g}")
    tuned = [
        100 * np.median([r["acceptance"]["overall"] for r in p["final_runs"] if r["learner"] == "hiker_all"])
        for p in doodle_results["problems"]
    ]
    right.plot(knobs, tuned, "s-", color=LEARNER_COLORS["hiker_all"], linewidth=2.5, label="tuned nudge")
    right.set(
        xscale="log",
        xlabel="knobs",
        ylabel="% of nudges kept",
        title="Doodles: how many nudges the all-knob hiker keeps",
    )
    right.legend(fontsize=8)
    figure.tight_layout()
    return figure


@app.function
def doodle_curves_chart(problem: dict):
    """Training score and validation accuracy against tries, every learner, every seed."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 3.4))
    for run in problem["final_runs"]:
        color = LEARNER_COLORS[run["learner"]]
        label = run["learner"] if run["seed"] == 0 else None
        left.plot(*zip(*run["score_curve"], strict=True), color=color, alpha=0.7, label=label)
        right.plot(
            *zip(*[(t, 100 * a) for t, a in run["check_curve"]], strict=True), color=color, alpha=0.7, label=label
        )
    right.axhline(100 * problem["chance_accuracy"], color="#999", linestyle=":", label="chance")
    left.set(xlabel="tries", ylabel="training score (cross-entropy)", title=f"{problem['name']}: score, all seeds")
    right.set(xlabel="tries", ylabel="validation accuracy %", title=f"{problem['knobs']:,} knobs")
    left.legend(fontsize=8)
    right.legend(fontsize=8)
    figure.tight_layout()
    return figure


@app.function
def line_break_chart(problem, log, step_size: float):
    """Left: the score at every step (log scale). Right: the path the two knobs took over the score's landscape."""
    path = np.array([log.snapshots[t] for t in sorted(log.snapshots)])
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6))
    left.plot([t - 1 for t, _ in log.scores], [s for _, s in log.scores], "o-", markersize=3)
    left.set(
        yscale="log",
        xlabel="steps",
        ylabel="score (log scale)",
        title=f"step size {step_size}: score after {len(path) - 1} steps = {log.last[1]:.3g}",
    )
    slopes, intercepts = np.meshgrid(np.linspace(-1, 6, 120), np.linspace(-3, 4, 120))
    scores = np.array([problem.score(k) for k in np.stack([slopes.ravel(), intercepts.ravel()], axis=1)]).reshape(
        slopes.shape
    )
    right.contour(slopes, intercepts, np.log(scores), levels=20, colors="#bbb", linewidths=0.7)
    right.plot(path[:, 0], path[:, 1], "o-", markersize=3, color=LEARNER_COLORS["compass"])
    right.set(xlim=(-1, 6), ylim=(-3, 4), xlabel="slope knob", ylabel="intercept knob", title="where the knobs went")
    figure.tight_layout()
    return figure


@app.function
def breaks_chart(breaks: dict):
    """The doodle net under the compass at each step size: training score and validation accuracy."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6))
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(breaks["runs"])))
    for run, color in zip(breaks["runs"], colors, strict=True):
        scores = [np.nan if s is None else s for s in run["scores"]]
        left.plot(range(len(scores)), scores, color=color, label=f"step {run['step_size']:g}")
        accuracy = run["validation_accuracy"]
        right.plot(
            [t - 1 for t, _ in accuracy],
            [100 * a for _, a in accuracy],
            color=color,
            label=f"step {run['step_size']:g}",
        )
    left.axhline(breaks["chance_score"], color="#999", linestyle=":", label="a shrug (log 4)")
    right.axhline(100 * breaks["chance_accuracy"], color="#999", linestyle=":", label="chance")
    left.set(
        yscale="log",
        xlabel="steps",
        ylabel="training score",
        title=f"{breaks['problem']}: compass, different step sizes",
    )
    right.set(xlabel="steps", ylabel="validation accuracy %")
    left.legend(fontsize=7)
    right.legend(fontsize=7)
    figure.tight_layout()
    return figure


@app.function
def paint_panel(problem, tries: int, knobs, caption: str) -> mo.Html:
    """The canvas so far, next to the cat it's trying to be."""
    side = problem.facts["side"]
    return mo.hstack(
        [canvas_image(knobs, side, caption), canvas_image(problem.facts["target"], side, "the target")], justify="start"
    )


@app.cell(hide_code=True)
def _():
    mo.md("""
    # How AI learns, starting from random guessing

    This notebook is the companion to the Simplest Version episode of the same name. Every number in the episode comes from the recorded runs in `results/` (produced by `run_all.py`), and the cells below either replay those results or run small learners live right here on your CPU.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Knobs and a score

    A model is a box of knobs (the real name is parameters), and a score says how wrong it is right now. Lower is better, so learning just means turning the knobs until the score stops dropping.

    We'll start with the smallest model we could build, a straight line through 200 noisy dots. It has 2 knobs, slope and intercept, and its score is the average squared distance from the line to the dots. Drag the two sliders below toward the best line (slope around 2.48, intercept around 0.68) and watch your score drop toward the floor of 0.1003.
    """)
    return


@app.cell
def _():
    line_problem = make_line()
    slope_slider = mo.ui.slider(-5, 5, step=0.05, value=-2.0, label="slope knob", show_value=True)
    intercept_slider = mo.ui.slider(-5, 5, step=0.05, value=3.0, label="intercept knob", show_value=True)
    mo.hstack([slope_slider, intercept_slider], justify="start")
    return intercept_slider, line_problem, slope_slider


@app.cell
def _(intercept_slider, line_problem, slope_slider):
    _your_knobs = np.array([slope_slider.value, intercept_slider.value])
    _best_knobs = np.array(line_problem.facts["best_knobs"])
    mo.hstack(
        [
            line_plot(line_problem, [_your_knobs, _best_knobs], ["your knobs", "best possible"], "Turn the knobs"),
            mo.vstack(
                [
                    mo.stat(f"{line_problem.score(_your_knobs):.3f}", label="your score (lower is better)"),
                    mo.stat(f"{line_problem.facts['best_score']:.3f}", label="best possible score"),
                ]
            ),
        ],
        justify="start",
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## v1, the lottery

    You just turned 2 knobs by hand, so the dumbest way to automate that is to let a computer guess at random. The lottery has one rule. Pick a random setting for every knob, check the score, and keep the best set you've seen so far. You can read the whole loop in `learner/lottery.py`.

    On a 2-knob line, it actually works. Across 20 random seeds, it got within 10% of the best possible score every time, taking a median of 1,148 tries, though luck swings wildly from 10 tries on the luckiest seed to 7,483 on the unluckiest. Drag the seed slider below to try different runs of luck.
    """)
    return


@app.cell
def _():
    lottery_seed = mo.ui.slider(0, 19, value=0, label="seed (a different run of luck)", show_value=True)
    lottery_seed
    return (lottery_seed,)


@app.cell
def _(line_problem, lottery_seed):
    _target = config.LINE_TARGET_RATIO * line_problem.facts["best_score"]
    _run, _log = run_live(line_problem, "lottery", config.LINE_BUDGET, target=_target, seed=lottery_seed.value)
    _when = (
        f"hit the target after {_log.reached_target_at:,} tries" if _log.reached_target_at else "never hit the target"
    )
    line_plot(line_problem, [_run.knobs], [f"lottery's best: score {_run.score:.3f}"], f"The lottery {_when}")
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## More knobs break the lottery

    Two knobs are easy to stumble onto by luck, so let's add more. Here the knobs are the pixels of a canvas and the score is how far the canvas sits from a target cat doodle (this is just matching one picture, not recognising cats yet).

    On a 2x2 canvas (4 knobs), the lottery hits our target (5% of the starting score) in a median of 592 tries. Move up to 4x4 (16 knobs) and it never gets there in 200,000 tries on any of our 5 seeds. Pick a canvas size below and press the button to watch it fail live.
    """)
    return


@app.cell
def _():
    lottery_side = mo.ui.slider(steps=[2, 4, 7], value=2, label="canvas side (pixels)", show_value=True)
    lottery_go = mo.ui.run_button(label="Run the lottery (up to 20,000 tries)")
    mo.hstack([lottery_side, lottery_go], justify="start")
    return lottery_go, lottery_side


@app.cell
def _(lottery_go, lottery_side):
    mo.stop(not lottery_go.value, mo.md("*Press the button to watch the lottery paint.*"))
    _problem = make_paint(lottery_side.value)
    _target_score = config.PAINT_TARGET_FRACTION * _problem.facts["start_score"]

    def _draw(tries, knobs, score):
        return paint_panel(_problem, tries, knobs, f"best after {tries:,} tries")

    _run, _log = run_live(_problem, "lottery", 20_000, target=_target_score, draw=_draw, redraw_every=500)
    _result = (
        f"Hit the target after {_log.reached_target_at:,} tries."
        if _log.reached_target_at
        else "Never hit the target in 20,000 tries."
    )
    mo.vstack([_draw(_run.tries, _run.knobs, _run.score), mo.md(_result)])
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## v2, the hiker

    The lottery throws away everything it got right on every single guess. The fix is hill climbing, which we call the hiker (`learner/hiker.py`). Instead of starting over from scratch, you nudge the knobs a little from where you already are and keep the nudge only if the score drops.

    We test two versions, one that nudges a single pixel at a time and one that nudges all of them at once. Both easily paint the cat where the lottery gave up, reaching the target in a median of 28 tries at 2x2, 166 or 144 at 4x4, 557 or 357 at 7x7, 1,838 or 1,778 at 14x14, and 7,077 or 6,442 at 28x28. Pick a version and a nudge size below, then press the button to watch it paint the 7x7 cat (try turning the nudge size all the way down to 0.01 or up to 1.0 to see how sensitive it is).
    """)
    return


@app.cell
def _():
    hiker_kind = mo.ui.dropdown(
        {"one pixel at a time": "hiker_one", "all pixels at once": "hiker_all"},
        value="one pixel at a time",
        label="nudge",
    )
    hiker_nudge = mo.ui.slider(steps=[0.01, 0.03, 0.1, 0.3, 1.0], value=0.3, label="nudge size", show_value=True)
    hiker_go = mo.ui.run_button(label="Paint the cat (7x7)")
    mo.hstack([hiker_kind, hiker_nudge, hiker_go], justify="start")
    return hiker_go, hiker_kind, hiker_nudge


@app.cell
def _(hiker_go, hiker_kind, hiker_nudge):
    mo.stop(not hiker_go.value, mo.md("*Press the button to watch the hiker paint.*"))
    _problem = make_paint(7)
    _target_score = config.PAINT_TARGET_FRACTION * _problem.facts["start_score"]

    def _draw(tries, knobs, score):
        return paint_panel(_problem, tries, knobs, f"after {tries:,} tries")

    _run, _log = run_live(
        _problem,
        hiker_kind.value,
        50_000,
        target=_target_score,
        draw=_draw,
        redraw_every=10,
        nudge_size=hiker_nudge.value,
    )
    _kept = np.mean(_log.kept) if _log.kept else 0
    _result = (
        f"Hit the target after {_log.reached_target_at:,} tries."
        if _log.reached_target_at
        else "Never hit the target in 50,000 tries."
    )
    mo.vstack([_draw(_run.tries, _run.knobs, _run.score), mo.md(f"{_result} It kept {_kept:.0%} of its nudges.")])
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Full size, 28x28 pixels

    Here's the same race at full doodle size (28x28, or 784 knobs), replayed from the seed-0 recording in `results/e2_paint_canvases.npz` over the first 10,000 tries. Drag the frame slider from left to right to scrub through the run.

    The lottery's individual tickets are pure static, and because not one random canvas ever beat the plain grey start, its kept canvas stays flat grey the whole way. Both hikers speckle the cat into focus over thousands of tries (median 7,077 tries one pixel at a time, 6,442 all pixels at once), while a third learner we haven't met yet, the compass, hits the target in 16 tries.
    """)
    return


@app.cell
def _():
    film_path = config.RESULTS_DIR / "e2_paint_canvases.npz"
    film = dict(np.load(film_path)) if film_path.exists() else None
    mo.stop(film is None, missing("e2_paint_canvases.npz"))
    film_frame = mo.ui.slider(
        0, len(film["film_tries"]) - 1, value=len(film["film_tries"]) - 1, label="frame", full_width=True
    )
    film_frame
    return film, film_frame


@app.cell
def _(film, film_frame):
    _i = film_frame.value
    _panels = [("lottery_tickets", "lottery: this try's ticket"), ("lottery", "lottery: best so far")]
    _panels += [("hiker_one", "hiker, one pixel"), ("hiker_all", "hiker, all pixels"), ("compass", "compass")]
    mo.vstack(
        [
            mo.md(f"**Try {int(film['film_tries'][_i]):,}**"),
            mo.hstack(
                [canvas_image(film[f"film_{key}"][_i] / 255, 28, label, width=140) for key, label in _panels],
                justify="start",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Why the hiker struggles

    The hiker's real problem shows up when you scale up the knobs. On the left, the tries needed to paint the cat climb right alongside the pixel count (around 8 to 9 tries per pixel at 28x28), while the lottery stalls past 2x2 and the compass takes 16 tries at every size because each pixel is independent.

    On the right, we switch to the doodle classifiers you'll see next. With one fixed nudge size of 0.02, the share of nudges the all-knob hiker keeps falls from 26.8% at 100 knobs down to 4.1% at 100,996 knobs. Tuning picks tinier nudges for bigger models so it keeps 25% to 44% overall, though tinier nudges move less, and by the end of a run on the biggest net it still throws away about 9 in 10 nudges (dropping from 42.6% kept in tries 2 to 501 to 10.6% in tries 2,502 to 3,000).
    """)
    return


@app.cell
def _():
    paint_results = load_result("e2_paint")
    doodle_results = load_result("e3_doodles")
    mo.stop(paint_results is None or doodle_results is None, missing("e2_paint.json / e3_doodles.json"))
    tries_and_kept_chart(paint_results, doodle_results)
    return doodle_results, paint_results


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## The doodle classifiers

    Painting one cat only proves a learner can copy a picture. To test actual recognition, we trained six models on hand-drawn doodles from the Quick, Draw! dataset by Google (CC BY 4.0), ranging from a 100-knob straight-line classifier telling cats from fish (50% is chance) up to a 100,996-knob neural net sorting cats, fish, apples, and houses (25% is chance).

    Every learner got the same 3,000 tries on 2,000 training doodles per class, had its settings picked on 500 validation doodles per class, and was scored once on 1,000 test doodles per class it had never seen. On cat vs fish the all-knob hiker ties the compass around 92%, while on four classes the compass pulls ahead (92.2% vs 87.4% at 100,996 knobs) and the one-knob hiker collapses to 50.7% because it can't even touch most of the knobs in 3,000 tries. Use the dropdown below the table to compare every learner's learning curves across all six problems.
    """)
    return


@app.cell
def _(doodle_results):
    _rows = []
    for _problem in doodle_results["problems"]:
        for _learner, _runs in scoreboard.by_learner(_problem["final_runs"]).items():
            _rows.append(
                {
                    "problem": _problem["name"],
                    "knobs": _problem["knobs"],
                    "learner": _learner,
                    "setting": ", ".join(f"{k}={v:g}" for k, v in _problem["chosen_settings"][_learner].items()) or "-",
                    "test accuracy % (median)": round(100 * float(np.median([r["test_accuracy"] for r in _runs])), 1),
                    "min-max": scoreboard.spread_text([r["test_accuracy"] for r in _runs], 100).split(" ", 1)[-1],
                    "chance %": round(100 * _problem["chance_accuracy"]),
                    "seconds (median)": round(float(np.median([r["seconds_learning"] for r in _runs])), 1),
                }
            )
    mo.ui.table(_rows, selection=None, page_size=24)
    return


@app.cell
def _(doodle_results):
    doodle_choice = mo.ui.dropdown(
        [p["name"] for p in doodle_results["problems"]], value="four_net128", label="problem"
    )
    doodle_choice
    return (doodle_choice,)


@app.cell
def _(doodle_choice, doodle_results):
    doodle_curves_chart(next(p for p in doodle_results["problems"] if p["name"] == doodle_choice.value))
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Try a doodle run live

    Pick one of the two smaller cat-vs-fish problems and any learner below, then press the button to run all 3,000 tries right here on your CPU using the exact settings the full run picked. Because it uses the same starting seed, your curve should land right on top of the grey recorded curve in a few seconds.
    """)
    return


@app.cell
def _():
    live_problem = mo.ui.dropdown(["catfish_7", "catfish_14"], value="catfish_14", label="problem")
    live_learner = mo.ui.dropdown(list(LEARNERS), value="hiker_all", label="learner")
    live_go = mo.ui.run_button(label="Run 3,000 tries here")
    mo.hstack([live_problem, live_learner, live_go], justify="start")
    return live_go, live_learner, live_problem


@app.cell
def _(doodle_results, live_go, live_learner, live_problem):
    mo.stop(not live_go.value, mo.md("*Press the button to run it live.*"))
    _recorded = next(p for p in doodle_results["problems"] if p["name"] == live_problem.value)
    _settings = _recorded["chosen_settings"][live_learner.value]
    _problem = make_doodle(live_problem.value)
    _started = time.perf_counter()
    _run, _log = run_live(_problem, live_learner.value, config.DOODLE_BUDGET, **_settings)
    _seconds = time.perf_counter() - _started
    _seed0 = next(r for r in _recorded["final_runs"] if r["learner"] == live_learner.value and r["seed"] == 0)
    _figure, _axis = plt.subplots(figsize=(6, 3.2))
    _axis.plot(*zip(*_seed0["score_curve"]), color="#999", linewidth=4, label="recorded (seed 0)")
    _axis.plot(*zip(*_log.scores), color=LEARNER_COLORS[live_learner.value], label="just now")
    _axis.set(
        xlabel="tries", ylabel="training score", title=f"{live_learner.value} on {live_problem.value}, {_settings}"
    )
    _axis.legend(fontsize=8)
    _figure.tight_layout()
    mo.vstack(
        [
            _figure,
            mo.md(
                f"Took {_seconds:.1f} s. Validation accuracy now: {_problem.accuracy(_run.knobs, 'validation'):.1%}."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## v3, the compass

    The hiker is walking downhill blindfolded, testing one random nudge at a time. What if every try could tell you which way to turn every single knob at once? It can. That's gradient descent, which we call the compass (`learner/compass.py`), and its entire rule is `knobs = knobs - step_size * problem.direction(knobs)` (how `direction()` works out the slope is the next episode).

    On the 2-knob line, the compass hits the target in a median of 7 tries (4 to 10 across 20 seeds). On paint, every pixel is independent, so every pixel moves the right way on every step and it hits the target in 16 tries (15 steps) at every canvas size from 2x2 to 28x28. On the biggest 100,996-knob doodle net, it reaches 92.2% test accuracy in 3,000 tries. Pick a canvas size and step size below and press the button to watch it paint the cat live.
    """)
    return


@app.cell
def _():
    compass_step = mo.ui.slider(
        steps=[0.01, 0.05, 0.1, 0.2, 0.5], value=0.05, label="step size (paint)", show_value=True
    )
    compass_side = mo.ui.slider(steps=[2, 4, 7, 14, 28], value=28, label="canvas side", show_value=True)
    compass_go = mo.ui.run_button(label="Paint the cat with the compass")
    mo.hstack([compass_step, compass_side, compass_go], justify="start")
    return compass_go, compass_side, compass_step


@app.cell
def _(compass_go, compass_side, compass_step):
    mo.stop(not compass_go.value, mo.md("*Press the button to watch the compass paint.*"))
    _problem = make_paint(compass_side.value)
    _target_score = config.PAINT_TARGET_FRACTION * _problem.facts["start_score"]

    def _draw(tries, knobs, score):
        return paint_panel(_problem, tries, knobs, f"after {tries - 1} steps")

    _run, _log = run_live(
        _problem, "compass", 2_000, target=_target_score, draw=_draw, redraw_every=1, step_size=compass_step.value
    )
    _result = (
        f"Hit the target after {_log.reached_target_at:,} tries ({_run.direction_calls} steps)."
        if _log.reached_target_at
        else "Didn't hit the target in 2,000 tries."
    )
    mo.vstack([_draw(_run.tries, _run.knobs, _run.score), mo.md(_result)])
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## The compass breaks

    The compass knows which way is downhill, but it doesn't know how far to step. That leaves one knob of its own, the step size (the real name is learning rate).

    Drag the slider below to run 50 steps on the line from a starting score of 2.72. A tiny step like 0.05 crawls and finishes at 0.163, 0.5 settles cleanly at 0.1003, 1.0 bounces between two wrong lines forever at 0.598, and 1.1 explodes to about 41 million (41,172,484).
    """)
    return


@app.cell
def _():
    break_step = mo.ui.slider(
        steps=[0.05, 0.1, 0.5, 0.9, 1.0, 1.1, 1.5], value=0.5, label="step size (line)", show_value=True
    )
    break_step
    return (break_step,)


@app.cell
def _(break_step, line_problem):
    _log = Logbook(score_every=1, snapshot_at=range(1, config.LINE_SWEEP_STEPS + 2))
    _start = np.array(config.LINE_SWEEP_START)
    LEARNERS["compass"](
        line_problem, _start, config.LINE_SWEEP_STEPS + 1, learner_dice(0), _log, step_size=break_step.value
    )
    line_break_chart(line_problem, _log, break_step.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## The same failure on the doodle net

    Turning the step size too high breaks the 25,252-knob doodle net (`four_net32`, recorded over 1,000 steps) in a quieter way. Steps of 0.1 and 0.5 reach 91.2% and 91.3% validation accuracy, while 1.0 is a near miss that still hits 89.1% despite switching off 25 of its 32 hidden units.

    At step sizes 2.0 and 5.0, the early steps overshoot so hard that all 32 hidden units go dead, outputting zero for every training doodle. Once every unit is switched off, no direction signal reaches the first layer to revive them, leaving the net stuck at a score of 1.386 and exactly chance accuracy (25.0%).
    """)
    return


@app.cell
def _():
    breaks = load_result("e4_compass_breaks")
    mo.stop(breaks is None, missing("e4_compass_breaks.json"))
    breaks_chart(breaks)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## The scoreboard

    Here's the full scoreboard from `results/summary.txt`, showing every learner and every problem as medians with min-to-max spreads across seeds.

    One honest caveat about the try counter belongs right here. A compass step does a score plus a direction calculation, so on our CPU one compass step costs 2.5 to 3.1 tries' worth of time (about 3 tries). The stopwatch in E3 backs that up, with 3,000 tries on the 100,996-knob net taking a median of 361.9 seconds for the compass against 124.1 seconds for the all-knob hiker, though the compass still wins on four classes.
    """)
    return


@app.cell
def _():
    _summary = config.RESULTS_DIR / "summary.txt"
    mo.stop(not _summary.exists(), missing("summary.txt"))
    mo.plain_text(_summary.read_text())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## The real thing

    Our hand-made compass isn't a toy approximation. When we ran it beside PyTorch's `torch.optim.SGD` (torch 2.15.0+cpu) for 100 steps on the 25,252-knob net from the exact same starting knobs at step size 0.5, PyTorch's version took exactly the same steps, to about twelve decimal places (max relative difference 4.5e-13, well under the 0.0001 pass threshold).

    Real models with billions of knobs (GPT-3 has 175 billion, trained with Adam at a step size of 0.00006 that warms up and decays) learn with some refined version of this compass and tiny, carefully scheduled steps because, as we just saw, big steps break things. This notebook doesn't need PyTorch installed, since it just reads the recorded run from `results/e5_real_thing.json`.
    """)
    return


@app.cell
def _():
    real = load_result("e5_real_thing")
    mo.stop(real is None, missing("e5_real_thing.json (run without --skip-torch)"))
    _figure, _axis = plt.subplots(figsize=(6, 3.2))
    _axis.plot(real["ours"], color=LEARNER_COLORS["compass"], linewidth=4, label="our compass")
    _axis.plot(real["torch"], color="#111", linestyle="--", label=f"PyTorch SGD ({real['torch_version']})")
    _axis.set(xlabel="steps", ylabel="training score", title=f"{real['problem']}, step size {real['step_size']}")
    _axis.legend(fontsize=8)
    _figure.tight_layout()
    mo.vstack(
        [
            _figure,
            mo.md(
                f"Largest relative difference over {real['steps']} steps: **{real['max_relative_difference']:.1e}** ({'PASS' if real['passed'] else 'FAIL'} at {real['tolerance']:g})."
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
