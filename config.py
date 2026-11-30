"""Every knob you might want to turn, in one place.

Each setting says what it does and what happens if you change it. The numbers
in the episode came from exactly these values; if you change one and re-run
`run_all.py`, your `results/` will no longer match the video (that's the point).

Lines marked `# TRY THIS:` are good first experiments.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Where things live
# ---------------------------------------------------------------------------

DATA_DIR = Path(__file__).parent / "data"  # downloaded doodles go here
RESULTS_DIR = Path(__file__).parent / "results"  # run_all.py writes every number here
# `run_all.py --quick` writes here instead, so a smoke test never overwrites the real results.
QUICK_RESULTS_DIR = RESULTS_DIR / "quick"

# ---------------------------------------------------------------------------
# Fair timing
# ---------------------------------------------------------------------------

# How many CPU threads numpy may use inside one process. One thread per process
# keeps the stopwatch honest: a learner can't look faster just because numpy
# quietly used more cores for it.
THREADS_PER_PROCESS = 1

# How many experiments run side by side (as separate processes) in E3 and E4.
# More is faster in total but each run's stopwatch gets a bit noisier, because the
# runs share the CPU's memory and cache. Set to 1 for the cleanest timings.
PARALLEL_PROCESSES = 8

# ---------------------------------------------------------------------------
# The doodles (Quick, Draw! by Google, CC BY 4.0)
# ---------------------------------------------------------------------------

DOODLE_URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{name}.npy"

# The four doodle classes we use. Any name from the Quick, Draw! list works
# (https://github.com/googlecreativelab/quickdraw-dataset/blob/master/categories.txt),
# but only these four have known checksums below.
DOODLE_CLASSES = ["cat", "fish", "apple", "house"]

# The SHA-256 fingerprints of the files the episode used (downloaded 2026-11-21).
# If Google ever changes a file, the download stops and tells you.
EXPECTED_SHA256 = {
    "cat": "21a281839d3f2eef601d57d2338a4eafdf24649f8d0a0e42d3ec3e595911463e",
    "fish": "7ed4f4ce04546a0935149780c73fdd3c376d121e7df5ac1307586a78769e5fc9",
    "apple": "a70df0030c146cfe4aa9a17aa2a320d5f64ac166fdc3d2cfb439b8322fd8bb0d",
    "house": "92e1de1e129349525cb63f6dba6d1b54a0db0a3fc4f18b77cf9f1be4105b2a19",
}
# TRY THIS: set to False to use whatever Google serves today, or a new class.
REQUIRE_EPISODE_DATA = True

# How many doodles of each class go into each pile. Learners only ever see
# "train". We pick settings by looking at "validation". "test" is looked at once,
# at the very end, so it can't flatter us.
# TRY THIS: TRAIN_PER_CLASS = 200 and watch test accuracy drop (less to learn from).
TRAIN_PER_CLASS = 2_000
VALIDATION_PER_CLASS = 500
TEST_PER_CLASS = 1_000

# Which doodles land in which pile is shuffled with this seed. Same seed, same piles.
SPLIT_SEED = 0

# ---------------------------------------------------------------------------
# Seeds: every random choice comes from a seed, so every run can be repeated.
# ---------------------------------------------------------------------------

# Each experiment is repeated once per seed and we report the middle (median)
# result and the spread (min to max). One lucky run proves nothing.
SEEDS = [0, 1, 2, 3, 4]

# ---------------------------------------------------------------------------
# E1. The line: 2 knobs (slope and intercept)
# ---------------------------------------------------------------------------

LINE_POINTS = 200  # how many dots we fit the line to
LINE_TRUE_SLOPE = 2.5  # the dots are made from y = 2.5 x + 0.7 ...
LINE_TRUE_INTERCEPT = 0.7
LINE_NOISE = 0.3  # ... plus this much random wobble, so no line fits perfectly
LINE_DATA_SEED = 2  # which random dots we get

# Where knobs start, and where the lottery draws its guesses from.
# TRY THIS: widen to (-50, 50) and watch the lottery need far more tries.
LINE_KNOB_RANGE = (-5.0, 5.0)

LINE_HIKER_NUDGE = 0.1  # the hiker nudges both knobs by a random amount about this big
LINE_COMPASS_STEP = 0.5  # how far the compass steps each time

# "Good enough" = a score within 10% of the best any straight line can do.
LINE_TARGET_RATIO = 1.10
LINE_BUDGET = 20_000  # each learner gets at most this many tries
LINE_SEEDS = list(range(20))  # 20 seeds here: runs are cheap and the lottery is very lucky-or-not

# The compass breaks: step sizes to try from knobs (0, 0), for a fixed number of steps.
# On this problem anything below 1.0 settles, exactly 1.0 bounces forever, above 1.0 explodes.
LINE_STEP_SIZES = [0.05, 0.1, 0.5, 0.9, 1.0, 1.1, 1.5]
LINE_SWEEP_STEPS = 50
LINE_SWEEP_START = (0.0, 0.0)
LINE_TRAJECTORY_STEP_SIZES = [0.5, 1.0, 1.1]  # keep every knob position for these (for animation)

# ---------------------------------------------------------------------------
# E2. Paint the cat: the knobs are the pixels
# ---------------------------------------------------------------------------

# Which cat (position in the cat training pile) we try to paint. Picked by eye
# from the first 64: a clear smiling face with two ears that still reads as a
# cat at 7x7. TRY THIS: another number paints another cat.
PAINT_TARGET_INDEX = 18

# Canvas sizes (pixels per side). Knobs = side x side. 28 is the doodles' real size;
# smaller canvases are the same cat, blurred down by averaging blocks of pixels.
PAINT_SIDES = [2, 4, 7, 14, 28]
PAINT_START_BRIGHTNESS = 0.5  # every pixel starts mid-grey

PAINT_ONE_PIXEL_NUDGE = 0.3  # one-pixel hiker: change one random pixel by about this much
PAINT_ALL_PIXEL_NUDGES = [0.01, 0.03, 0.1, 0.3]  # all-pixel hiker: we try each on seed 0 and keep the fastest
PAINT_COMPASS_STEP = 0.05  # small on purpose: at 0.5 the compass paints the cat in a single step

PAINT_TARGET_FRACTION = 0.05  # done when the score is 5% of where it started
PAINT_BUDGET = 200_000

# Snapshots of the canvas (tries) for the episode's pictures, at these canvas sizes, seed 0.
PAINT_SNAPSHOT_TRIES = [1, 10, 100, 1_000, 10_000, 100_000]
PAINT_SNAPSHOT_SIDES = [7, 28]

# The "film": the 28x28 canvas every 50 tries for the first 10,000 tries, seed 0.
PAINT_FILM_SIDE = 28
PAINT_FILM_EVERY = 50
PAINT_FILM_TRIES = 10_000
PAINT_FILM_EVERY_TRY_UNTIL = 50  # ... plus every single try for the first 50 (the compass is done by ~16)

# ---------------------------------------------------------------------------
# E3. Doodle classifiers: the "it's real AI" proof
# ---------------------------------------------------------------------------

# name: which classes, the picture size the model sees, and the model.
# hidden=None is a straight-line classifier; a number is a small neural net with
# that many hidden units. TRY THIS: add {"classes": ["cat", "fish"], "side": 28, "hidden": 8}.
DOODLE_PROBLEMS = {
    "catfish_7": {"classes": ["cat", "fish"], "side": 7, "hidden": None},
    "catfish_14": {"classes": ["cat", "fish"], "side": 14, "hidden": None},
    "catfish_28": {"classes": ["cat", "fish"], "side": 28, "hidden": None},
    "four_linear": {"classes": ["cat", "fish", "apple", "house"], "side": 28, "hidden": None},
    "four_net32": {"classes": ["cat", "fish", "apple", "house"], "side": 28, "hidden": 32},
    "four_net128": {"classes": ["cat", "fish", "apple", "house"], "side": 28, "hidden": 128},
}

# Starting knobs are small random numbers of about this size. The lottery also
# draws every guess this way.
DOODLE_KNOB_SCALE = 0.05

# TRY THIS: DOODLE_BUDGET = 10_000 and see whether the hiker ever catches up.
DOODLE_BUDGET = 3_000

# Settings we try on seed 0; the one with the best validation accuracy is used
# for all seeds. (The lottery has nothing to tune.)
HIKER_NUDGES = [0.002, 0.005, 0.01, 0.02]  # all-knob hiker: every knob nudged by about this much
HIKER_ONE_KNOB_MULTIPLIER = 10  # one-knob hiker: one knob nudged by 10x the above (it only moves one)
COMPASS_STEPS = [0.1, 0.5, 2.0]

SCORE_EVERY = 50  # write down the training score every 50 tries
VALIDATION_EVERY = 100  # check validation accuracy every 100 tries
ACCEPT_WINDOW = 500  # report the hikers' acceptance rate per 500-try window

# ---------------------------------------------------------------------------
# E4. The compass breaks on the doodle net
# ---------------------------------------------------------------------------

BREAK_PROBLEM = "four_net32"
# TRY THIS: add 0.75 and 1.5 to find exactly where it tips over.
BREAK_STEP_SIZES = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0]
BREAK_STEPS = 1_000
BREAK_VALIDATION_EVERY = 50

# ---------------------------------------------------------------------------
# E5. The real thing: our compass against PyTorch's
# ---------------------------------------------------------------------------

REAL_PROBLEM = "four_net32"
REAL_STEP_SIZE = 0.5
REAL_STEPS = 100
REAL_TOLERANCE = 1e-4  # pass if every score agrees to within this relative error

# ---------------------------------------------------------------------------
# E6. What one try costs
# ---------------------------------------------------------------------------

COST_REPEATS = 100  # time this many calls and take the middle (median) one
