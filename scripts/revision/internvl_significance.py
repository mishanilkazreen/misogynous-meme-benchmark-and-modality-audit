"""are the zero-shot InternVL differences in the scaling table larger than chance?

Runs no model. Reads the committed per-meme test predictions of the zero-shot InternVL runs and, for
each comparison the paper describes, computes:

- the test macro-F1 of both runs (identical to the table, checked against the files);
- a paired bootstrap of the macro-F1 difference over the 1,000 test memes (95% interval);
- an exact McNemar test on per-meme correctness.

Writes ``results/revision/r2_sca/internvl_significance.json``. The scaling paragraph of
``submission/main.tex`` quotes these numbers.

Usage::

    uv run python -m scripts.revision.internvl_significance
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np

from scripts.revision.harmeme_analysis import exact_mcnemar_p

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "revision" / "r2_sca" / "internvl_significance.json"
TEST_DIR = ROOT / "results" / "test"
N_BOOT = 10_000
SEED = 0
# (label, file slug) of the zero-shot runs in Table 6 (tab:internvl_scaling)
RUNS = {
    "InternVL3.5-1B": "internvl3_5_1b_hf",
    "InternVL3.5-2B": "internvl3_5_2b_hf",
    "InternVL3.5-4B": "internvl3_5_4b_hf",
    "InternVL3.5-8B": "internvl3_5_8b_hf",
    "InternVL3-1B": "internvl3_1b_hf",
    "InternVL3-2B": "internvl3_2b_hf",
    "InternVL3-8B": "internvl3_8b_hf",
}
# the comparisons the scaling paragraph makes: neighbouring sizes and the two generations
PAIRS = (
    ("InternVL3.5-2B", "InternVL3.5-1B"),
    ("InternVL3.5-4B", "InternVL3.5-2B"),
    ("InternVL3.5-8B", "InternVL3.5-4B"),
    ("InternVL3.5-2B", "InternVL3-2B"),
    ("InternVL3-8B", "InternVL3.5-8B"),
)


def macro_f1(pred: np.ndarray, gold: np.ndarray) -> float:
    """Unweighted mean of the F1 of class 1 and class 0 (MAMI Score A)."""
    scores = []
    for cls in (1, 0):
        tp = float(np.sum((pred == cls) & (gold == cls)))
        fp = float(np.sum((pred == cls) & (gold != cls)))
        fn = float(np.sum((pred != cls) & (gold == cls)))
        scores.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return float(np.mean(scores))


def load(slug: str) -> tuple[dict[str, int], dict[str, int], float]:
    """Predictions and gold labels by meme ID, and the macro-F1 stored in the file."""
    path = TEST_DIR / f"internvl_test_{slug}.json"
    record = json.loads(path.read_text(encoding="utf-8"))[0]
    rows = record["sample_predictions"]
    if len(rows) != 1000:
        raise ValueError(f"{path}: expected 1000 predictions, found {len(rows)}")
    pred = {str(r["image_id"]): int(r["prediction"]) for r in rows}
    gold = {str(r["image_id"]): int(r["ground_truth"]) for r in rows}
    return pred, gold, float(record["f1"])


def compare(first: str, second: str, rng: np.random.Generator) -> dict[str, Any]:
    """Paired bootstrap and McNemar test of ``first`` minus ``second``."""
    p1, gold, f1_file = load(RUNS[first])
    p2, gold2, f2_file = load(RUNS[second])
    if gold != gold2:
        raise ValueError(f"{first} and {second} do not share the same test labels")
    ids = sorted(gold)
    y = np.array([gold[i] for i in ids])
    a = np.array([p1[i] for i in ids])
    b = np.array([p2[i] for i in ids])
    f1_a, f1_b = macro_f1(a, y), macro_f1(b, y)
    for label, mine, stored in ((first, f1_a, f1_file), (second, f1_b, f2_file)):
        if abs(mine - stored) > 1e-9:
            raise ValueError(f"{label}: macro-F1 {mine} differs from the file ({stored})")
    diffs = np.empty(N_BOOT)
    for k in range(N_BOOT):
        idx = rng.integers(0, len(ids), size=len(ids))
        diffs[k] = macro_f1(a[idx], y[idx]) - macro_f1(b[idx], y[idx])
    only_a = int(np.sum((a == y) & (b != y)))
    only_b = int(np.sum((b == y) & (a != y)))
    low, high = (float(np.percentile(diffs, q)) for q in (2.5, 97.5))
    return {
        "first": first,
        "second": second,
        "macro_f1_first": round(f1_a, 4),
        "macro_f1_second": round(f1_b, 4),
        "difference": round(f1_a - f1_b, 4),
        "ci95": [round(low, 4), round(high, 4)],
        "ci_excludes_zero": bool(low > 0 or high < 0),
        "mcnemar_only_first_right": only_a,
        "mcnemar_only_second_right": only_b,
        "mcnemar_p": exact_mcnemar_p(only_a, only_b),
    }


def main() -> None:
    """Compute every comparison and write the JSON artefact."""
    rng = np.random.default_rng(SEED)
    comparisons = [compare(first, second, rng) for first, second in PAIRS]
    result: dict[str, Any] = {
        "task": "zero-shot InternVL significance tests",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": "test",
        "n_memes": 1000,
        "n_boot": N_BOOT,
        "seed": SEED,
        "metric": "macro-F1 (MAMI Score A), zero-shot runs, one prompt",
        "comparisons": comparisons,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for row in comparisons:
        print(
            f"{row['first']} - {row['second']}: {row['difference']:+.4f} "
            f"[{row['ci95'][0]:+.4f}, {row['ci95'][1]:+.4f}]  McNemar p={row['mcnemar_p']:.3g}"
        )


if __name__ == "__main__":
    main()
