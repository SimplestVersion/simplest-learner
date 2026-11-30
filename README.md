# How AI learns from guessing

[Watch the Simplest Version episode](https://www.youtube.com/watch?v=uZF72mDpdak).

This is the companion repo to the Simplest Version episode "How AI learns, starting from random guessing". A model is a box of knobs (the real name is parameters), a score says how wrong it is, and learning is turning those knobs until the score is low. In these experiments three learners race from the same starting knobs, each built around one rule, the lottery (random guessing), the hiker (hill climbing), and the compass (gradient descent). Everything runs on a normal CPU with numpy, and every number in the episode comes from `results/`.

## The three learners

**v1, the lottery** (`learner/lottery.py`) sets every knob at random on each try and keeps the best set it has seen so far. It works on a 2-knob line, beats chance on the doodle classifiers, and stalls completely once a canvas reaches 4x4 pixels (16 knobs).

**v2, the hiker** (`learner/hiker.py`) nudges the knobs a little from its current best and keeps the nudge only if the score drops. We test two versions, one that nudges a single knob at a time and one that nudges every knob at once. On small models the all-knob hiker keeps pace with the compass, though on larger models it has to take tinier steps and throws away most of its nudges by the end of a run.

**v3, the compass** (`learner/compass.py`) asks `problem.direction(knobs)` which way every knob should move to lower the score and updates them with `knobs = knobs - step_size * direction`. It moves every knob in the right direction on every step, and its only catch is picking a step size (learning rate) that neither crawls nor overshoots.

## Run it

You need [uv](https://docs.astral.sh/uv/). Then, from this folder:

```bash
# Install Python dependencies and open the notebook. Recorded results need no dataset or PyTorch.
uv sync --locked
uv run --locked marimo edit notebook.py

# Run the tests, or export a static notebook (live controls require marimo edit).
uv run --locked pytest
uv run --locked marimo export html notebook.py -o notebook.html

# Download and verify Quick, Draw! (about 420 MB) and run the quick CPU smoke test.
uv run --locked python download.py
uv run --locked python run_all.py --quick --skip-torch

# Rerun all experiments except the PyTorch check. This overwrites the recorded results.
uv run --locked python run_all.py --skip-torch

# To include the original PyTorch check, opt in to the CPU-only torch group.
uv run --locked --group torch python run_all.py --only E5
```

When `run_all.py` finishes, it prints the full scoreboard of tries, seconds, and accuracies across every experiment and saves the same table to `results/summary.txt`. Every experiment's raw numbers also land in `results/*.json`, which `notebook.py` reads directly.

## What's in here

| file | what it is |
|---|---|
| `config.py` | every knob you might want to turn, each explained; look for `# TRY THIS:` |
| `run_all.py` | runs every experiment and writes `results/`; start reading here |
| `notebook.py` | the marimo notebook that follows the episode |
| `download.py` | downloads and checks the doodles |
| `learner/lottery.py`, `hiker.py`, `compass.py` | the three learners |
| `learner/problems.py` | the problems: the line, paint the cat, the doodle classifiers |
| `learner/models.py` | the straight-line classifier and the small neural net |
| `learner/directions.py` | how the compass knows which way is downhill (next episode) |
| `learner/race.py` | runs a learner fairly and counts every try |
| `learner/logbook.py` | what gets written down during a run |
| `learner/data.py` | downloading, checking, splitting and shrinking the doodles |
| `learner/results.py`, `scoreboard.py` | writing `results/*.json` and the scoreboard |
| `tests/` | checks for the things most likely to be silently wrong |
| `results/` | every number in the episode (made by `run_all.py`) |

## The experiments

**E1, the line (2 knobs)** fits a straight line to 200 noisy dots over 20 seeds (`results/e1_line.json`). Every learner reaches the target (a median of 1,148 tries for the lottery, 108 for the hiker, and 7 for the compass), and a step-size sweep from `(0, 0)` shows the compass crawling at 0.05, bouncing forever at 1.0, and exploding to about 41 million after 50 steps at 1.1.

**E2, paint the cat (4 to 784 knobs)** turns the pixels of a canvas into knobs and scores how close the canvas gets to cat #18 (`results/e2_paint.json`, the 28x28 replay frames in `results/e2_paint_canvases.npz`, and a target picture that is regenerated as `results/paint_target.png` when you run E2). The lottery succeeds at 2x2 (median 592 tries) and never finishes in 200,000 tries at 4x4 and up, the hikers need around 8 to 9 tries per pixel at 28x28 (6,442 all-pixel, 7,077 one-pixel), and the compass takes 16 tries at every size because each pixel is independent.

**E3, doodle classifiers (100 to 100,996 knobs)** tests real recognition across six models, from cat vs fish (50% chance) to four-class neural nets (25% chance), giving every learner 3,000 tries over 5 seeds (`results/e3_doodles.json`). On cat vs fish the all-knob hiker ties the compass around 92%, while on four classes the compass pulls ahead to 92.2% test accuracy at 100,996 knobs against the all-knob hiker's 87.4% and the one-knob hiker's 50.7%.

**E4, the compass breaks on the doodle net** runs the compass for 1,000 steps on the 25,252-knob net across six step sizes (`results/e4_compass_breaks.json`). Steps of 0.1 and 0.5 reach 91.2% and 91.3% validation accuracy, while steps of 2.0 and 5.0 overshoot so hard that all 32 hidden units switch off and the net gets stuck at chance (25.0%).

**E5, the real thing** runs our compass side by side with PyTorch's `torch.optim.SGD` (torch 2.15.0+cpu) for 100 steps on the 25,252-knob net from identical starting knobs (`results/e5_real_thing.json`). PyTorch's version takes the exact same steps to about twelve decimal places, with a maximum relative difference of 4.5e-13.

**E6, what one try costs** times `score()` and `direction()` on one CPU thread across all six doodle problems (`results/e6_cost.json`). A compass step takes one score plus one direction call, which works out to 2.5 to 3.1 tries' worth of wall time.

**The scoreboard** (`results/summary.txt`) pulls every experiment into one plain-text table of medians and min-to-max spreads.

Every JSON file in `results/` begins with a `meta` header recording the date, software versions, CPU, thread setting, config values, and wall time. A `null` value in a run means the learner never reached the target within its budget, or a score grew too large to write down.

## Things to try

Every setting lives in `config.py`, and the comments marked `# TRY THIS:` are good first edits before re-running an experiment with `uv run python run_all.py --only ...`.

Raise `DOODLE_BUDGET` from `3_000` to `10_000` and re-run E3 to see how much of the gap the all-knob hiker closes when you give it more tries (on our check of `four_net32` seed 0, it rose from 87.0% to 89.1% test accuracy while the compass stayed at 90.0%).

Add `0.75` and `1.5` to `BREAK_STEP_SIZES` and re-run E4 to pin down the exact step size where `four_net32` starts switching off its hidden units and falls to 25% chance.

Change `PAINT_TARGET_INDEX` from `18` to any other index in the cat training pile and re-run E2 to paint a different cat, or widen `LINE_KNOB_RANGE` from `(-5.0, 5.0)` to `(-50, 50)` in E1 to watch the lottery search a bigger box.

You can also shrink `TRAIN_PER_CLASS` from `2_000` to `200` to see how fewer training doodles affect accuracy, or set `REQUIRE_EPISODE_DATA = False` and swap a new category name into `DOODLE_CLASSES` to train on different Quick, Draw! doodles.

## Fair play

Every learner on a problem starts from the exact same knobs for each seed, and we repeat every experiment across multiple seeds (20 on the line, 5 on paint and doodles) so one lucky run can't carry a learner. One try means one look at the score on the training data, and `learner/race.py` counts every try itself rather than trusting the learners to report their own count.

Counting tries isn't the whole story, so we keep a stopwatch too. In E6, one compass step (a score plus a direction call on one CPU thread) costs 2.5 to 3.1 tries' worth of time across the doodle problems, and the E3 run times reflect that.

Each learner's settings (nudge size or step size) are picked from a fixed list using only the 500 validation doodles per class on seed 0. The 1,000 test doodles per class are touched once at the very end, so no setting is ever tuned on test accuracy. One deliberate simplification is that every score and every direction uses the entire training pile at once, whereas real training uses small random batches.

## Data

Doodles: Quick, Draw! dataset by Google, CC BY 4.0, https://github.com/googlecreativelab/quickdraw-dataset

We use the 28x28 bitmaps of four classes (`cat`, `fish`, `apple`, `house`). They are not included in this repo; `download.py` (or `run_all.py`) downloads them from `https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/<class>.npy` and checks their SHA-256 fingerprints against `config.py`.

## License

The companion code and notebook are [MIT licensed](LICENSE). See [dataset attribution](DATA-NOTICE.md) for the separately licensed Quick, Draw! data.
