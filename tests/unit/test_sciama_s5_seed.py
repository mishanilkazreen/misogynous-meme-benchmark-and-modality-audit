"""Tests for the S5-seed SCIAMA job key.

S5-seed trains extra QLoRA seeds for an InternVL model. It must expect only the fine-tuned outputs
for its seed (the zero-shot outputs already exist from S5 and are inputs), and it must refuse seed 1.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "OpenGVLab/InternVL3-1B-hf"


def _checks() -> ModuleType:
    """Load sciama/sciama_checks.py as a module."""
    spec = importlib.util.spec_from_file_location(
        "_sciama_checks_s5_seed", ROOT / "sciama" / "sciama_checks.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _args(job: str, seed: int) -> argparse.Namespace:
    """Arguments as main() would parse them."""
    return argparse.Namespace(
        job=job, model_id=MODEL_ID, task="singleclass", seed=seed, model="2b", n=200
    )


def test_s5_seed_expects_only_finetuned_outputs_for_its_seed() -> None:
    """Outputs are the two fine-tuned files for the seed; zero-shot files are inputs."""
    checks = _checks()
    spec = checks.build_spec(_args("S5-seed", 2))
    names = sorted(p.name for p in spec.outputs)
    assert names == [
        "internvl_test_internvl3_1b_hf_finetuned_seed2.json",
        "internvl_validation_internvl3_1b_hf_finetuned_seed2.json",
    ]
    assert sorted(p.name for p in spec.inputs) == [
        "internvl_test_internvl3_1b_hf.json",
        "internvl_validation_internvl3_1b_hf.json",
    ]
    assert spec.trains is True
    assert spec.weights == [MODEL_ID]


def test_s5_still_lists_zero_shot_outputs() -> None:
    """The original S5 job is unchanged: zero-shot and fine-tuned outputs."""
    checks = _checks()
    names = {p.name for p in checks.build_spec(_args("S5", 1)).outputs}
    assert "internvl_test_internvl3_1b_hf.json" in names
    assert "internvl_test_internvl3_1b_hf_finetuned_seed1.json" in names


def test_s5_seed_refuses_seed_one() -> None:
    """Seed 1 belongs to S5; S5-seed must not be able to target it."""
    checks = _checks()
    with pytest.raises(SystemExit):
        checks.main(["prereqs", "--job", "S5-seed", "--model-id", MODEL_ID, "--seed", "1"])


def test_submit_wrapper_and_job_script_use_s5_seed() -> None:
    """submit.sh routes S5-seed to its job script, which runs the S5-seed check and no zero-shot step."""
    submit = (ROOT / "sciama" / "submit.sh").read_text(encoding="utf-8")
    assert "S5-seed)     SCRIPT=exp03_internvl_seed.slurm" in submit
    job = (ROOT / "sciama" / "jobs" / "exp03_internvl_seed.slurm").read_text(encoding="utf-8")
    assert "prereqs --job S5-seed" in job
    assert job.count("benchmark_internvl.py") == 1
    assert "--lora-path" in job
