"""mean and standard deviation of the fine-tuned InternVL rows over QLoRA seeds.

Reads the per-meme predictions of the SCIAMA S5 (seed 1) and S5-seed (seeds 2 and 3) jobs, scores
every file with the official MAMI scorer (Score A = macro-F1 on Task A), and writes
``results/revision/r2_sca/internvl_seeds.json``. The paper's InternVL scaling table and text take
their fine-tuned numbers from this file.

Usage::

    uv run python -m scripts.revision.internvl_seeds
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
from typing import Any

from scripts.official_mami_evaluation import compute_scoreA

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "revision" / "r2_sca" / "internvl_seeds.json"
MODELS = {"InternVL3-1B-hf": "internvl3_1b_hf", "InternVL3.5-1B-hf": "internvl3_5_1b_hf"}
SEEDS = (1, 2, 3)
SPLITS = ("validation", "test")


def score_file(path: Path) -> dict[str, float]:
    """Score A, accuracy, positive rate and refusals from one benchmark file."""
    record = json.loads(path.read_text(encoding="utf-8"))[0]
    preds = record["sample_predictions"]
    if len(preds) != 1000:
        raise ValueError(f"{path}: expected 1000 predictions, found {len(preds)}")
    truth = {p["image_id"]: [bool(p["ground_truth"]), False, False, False, False] for p in preds}
    sub = {p["image_id"]: [bool(p["prediction"]), False, False, False, False] for p in preds}
    score_a = float(compute_scoreA(truth, sub))
    if abs(score_a - float(record["f1"])) > 1e-9:
        raise ValueError(
            f"{path}: official Score A {score_a} differs from stored f1 {record['f1']}"
        )
    return {
        "score_a": score_a,
        "accuracy": sum(p["prediction"] == p["ground_truth"] for p in preds) / len(preds),
        "positive_rate": sum(p["prediction"] == 1 for p in preds) / len(preds),
        "refusals": sum(bool(p.get("refusal")) for p in preds),
    }


def summarise(values: list[float]) -> dict[str, float]:
    """Mean, sample standard deviation, minimum and maximum."""
    return {
        "mean": statistics.mean(values),
        "sd": statistics.stdev(values),
        "min": min(values),
        "max": max(values),
    }


def main() -> int:
    """Score every seed file and write the summary."""
    models: dict[str, Any] = {}
    for name, slug in MODELS.items():
        per_seed: dict[str, dict[str, Any]] = {}
        for seed in SEEDS:
            per_seed[str(seed)] = {}
            for split in SPLITS:
                path = (
                    ROOT / "results" / split / f"internvl_{split}_{slug}_finetuned_seed{seed}.json"
                )
                per_seed[str(seed)][split] = {
                    "file": str(path.relative_to(ROOT)),
                    **score_file(path),
                }
        summary = {
            split: {
                metric: summarise([per_seed[str(s)][split][metric] for s in SEEDS])
                for metric in ("score_a", "accuracy")
            }
            for split in SPLITS
        }
        gaps = [
            per_seed[str(s)]["validation"]["score_a"] - per_seed[str(s)]["test"]["score_a"]
            for s in SEEDS
        ]
        models[name] = {
            "seeds": per_seed,
            "summary": summary,
            "validation_minus_test_score_a": {"per_seed": gaps, "min": min(gaps), "max": max(gaps)},
        }
    payload = {
        "task": "fine-tuned InternVL rows over QLoRA seeds 1-3",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": "uv run python -m scripts.revision.internvl_seeds",
        "scorer": "scripts/official_mami_evaluation.py (compute_scoreA)",
        "sd": "sample standard deviation (n - 1) over the three seeds",
        "sciama_jobs": {
            "seed 1": "S5 (3579026, 3584855)",
            "seeds 2 and 3": "S5-seed (3615436-3615440)",
        },
        "models": models,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for name, data in models.items():
        t = data["summary"]["test"]
        print(
            f"{name}: test Score A {t['score_a']['mean']:.4f} +/- {t['score_a']['sd']:.4f}, "
            f"accuracy {100 * t['accuracy']['mean']:.2f} +/- {100 * t['accuracy']['sd']:.2f}; "
            f"validation Score A {data['summary']['validation']['score_a']['mean']:.4f} +/- "
            f"{data['summary']['validation']['score_a']['sd']:.4f}, accuracy "
            f"{100 * data['summary']['validation']['accuracy']['mean']:.2f} +/- "
            f"{100 * data['summary']['validation']['accuracy']['sd']:.2f}; gap "
            f"{data['validation_minus_test_score_a']['min']:.4f}-"
            f"{data['validation_minus_test_score_a']['max']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
