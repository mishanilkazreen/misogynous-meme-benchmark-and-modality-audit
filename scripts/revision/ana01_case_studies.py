"""ANA-01: per-example SHAP case studies of misclassified test memes.

This script re-fits the XGBoost concatenated-fusion classifier on frozen CLIP
ViT-L-14-quickgelu embeddings with the exact settings used by
``scripts/revision/modality_ablation.py`` (``XGBClassifier(verbosity=0,
random_state=42, tree_method="hist", device="cpu")``, no scaler, concat columns
0:768 image / 768:1536 text), scores the test split with the official
SemEval-2022 Task 5 scorer, identifies the memes the model misclassifies from its
MEASURED predictions, computes per-example SHAP attributions with
``shap.TreeExplainer``, and selects a reproducible set of misclassified memes by a
deterministic measured rule (highest image-block absolute-SHAP share, fixed
tie-break and sample cap). It writes the committed artefacts
``results/revision/ana01/case_studies.json`` and ``summary.md`` with provenance
(model descriptor, split, embedding SHA-256) on every record, plus one per-example
SHAP figure per selected meme under ``results/figures/ana01_shap_<image_id>.png``.

Anti-expansion policy: this module reads ONLY committed or locally produced
artefacts (the CLIP ``.npz`` feature files written by
``scripts/revision/extract_features.py`` and the MAMI dataset accessed through
``utils.dataset.DatasetManager`` for verbatim transcripts). It never fabricates or
hand-picks examples; the selection is a documented deterministic function of the
measured SHAP values.

Usage:
    uv run python -m scripts.revision.ana01_case_studies
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import platform
import subprocess
import sys
from typing import TYPE_CHECKING, Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from scripts.official_mami_evaluation import compute_scoreA

if TYPE_CHECKING:
    from xgboost import XGBClassifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ana01_case_studies")

ROOT = Path(__file__).resolve().parents[2]
EMB_DIR = ROOT / "results" / "embeddings"
OUT_DIR = ROOT / "results" / "revision" / "ana01"
FIG_DIR = ROOT / "results" / "figures"
GLOBAL_SHAP_CSV = ROOT / "results" / "shap_modality_importance.csv"

SPLITS: tuple[str, ...] = ("train", "validation", "test")
IMAGE_DIM = 768
TEXT_DIM = 768
MAX_SAMPLES = 6
MODEL_DESCRIPTOR = (
    "XGBoost concat fusion on frozen CLIP ViT-L-14-quickgelu/openai embeddings "
    "(image cols 0:768, text cols 768:1536), re-fitted on the train split with "
    "auto_benchmark get_models_dict defaults (verbosity=0, random_state=42, "
    "tree_method='hist', device='cpu'), no scaler"
)
SELECTION_RULE = (
    "From the test split, keep memes the re-fitted model misclassifies on Task A "
    "(predicted label != true label, measured). Rank them by descending image-block "
    "absolute-SHAP share (sum of |SHAP| over image columns 0:768 divided by the sum "
    "over all 1536 columns). Break ties by ascending integer image_id. Keep the top "
    f"{MAX_SAMPLES}. No example is hand-picked; the set is a deterministic function "
    "of the measured SHAP values."
)


@dataclass
class SplitData:
    """Embeddings and labels of one split from one CLIP feature file."""

    image: np.ndarray
    text: np.ndarray
    y_a: np.ndarray
    ids: np.ndarray
    sha256: str
    path: str


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_split(split: str, emb_dir: Path = EMB_DIR) -> SplitData:
    """Load one CLIP ViT-L-14-quickgelu split, raising if the feature file is absent."""
    path = emb_dir / f"{split}_vit_l_14_quickgelu.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing; regenerate with "
            "'uv run python -m scripts.revision.extract_features --features clip'"
        )
    npz = np.load(path)
    image = npz["image_embeddings"].astype(np.float32)
    text = npz["text_embeddings"].astype(np.float32)
    if image.shape[1] != IMAGE_DIM or text.shape[1] != TEXT_DIM:
        raise ValueError(
            f"{path}: expected {IMAGE_DIM}+{TEXT_DIM} dims, got {image.shape[1]}+{text.shape[1]}"
        )
    return SplitData(
        image=image,
        text=text,
        y_a=npz["labels"].astype(int),
        ids=np.asarray([str(x) for x in npz["image_ids"]]),
        sha256=sha256_file(path),
        path=str(path.relative_to(ROOT)).replace("\\", "/"),
    )


def concat_features(data: SplitData) -> np.ndarray:
    """Return the concatenated [image; text] feature matrix (columns 0:768 image)."""
    return np.hstack([data.image, data.text])


def shap_to_class1(shap_values: Any, n_features: int) -> np.ndarray:
    """Normalise ``TreeExplainer`` output to a 2D positive-class array.

    ``shap`` returns a list (one array per class), a 3D array (n, features, classes)
    or a 2D array (n, features) depending on version; this collapses every form to
    the positive-class (index 1 / last) 2D array of shape (n_samples, n_features).
    """
    if isinstance(shap_values, list):
        arr = np.asarray(shap_values[1] if len(shap_values) > 1 else shap_values[0])
    else:
        arr = np.asarray(shap_values)
        if arr.ndim == 3:
            arr = arr[:, :, -1]
    if arr.ndim != 2 or arr.shape[1] != n_features:
        raise ValueError(f"unexpected SHAP shape {arr.shape}; expected (n, {n_features})")
    return arr


def tree_shap_values(model: XGBClassifier, x: np.ndarray) -> tuple[np.ndarray, str]:
    """Return per-example TreeSHAP values and the method used.

    Prefers ``shap.TreeExplainer``. When the installed ``shap`` cannot parse the
    XGBoost 3.x ``base_score`` config (shap issue #4184: ``base_score`` is stored
    as a bracketed vector string such as ``'[5E-1]'``), it falls back to the
    identical TreeSHAP computed natively by the fitted booster through
    ``Booster.predict(..., pred_contribs=True)``. Both paths run exact TreeSHAP on
    the same fitted model; the fallback returns the per-feature contributions with
    the trailing bias column dropped.
    """
    import shap
    import xgboost

    n_features = x.shape[1]
    try:
        explainer = shap.TreeExplainer(model)
        return shap_to_class1(explainer.shap_values(x), n_features), "shap.TreeExplainer"
    except ValueError:
        booster = model.get_booster()
        dmatrix = xgboost.DMatrix(x)
        contribs = np.asarray(booster.predict(dmatrix, pred_contribs=True))
        if contribs.ndim == 3:
            contribs = contribs[:, -1, :]
        values = contribs[:, :n_features]
        if values.shape != (x.shape[0], n_features):
            raise ValueError(
                f"unexpected pred_contribs shape {contribs.shape}; expected (n, {n_features}+1)"
            ) from None
        return values, "xgboost.Booster.pred_contribs"


def official_score_a(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Score A from ``scripts/official_mami_evaluation.py`` on binary Task A labels."""
    truth = {str(i): [bool(y_true[i]), False, False, False, False] for i in range(len(y_true))}
    submission = {str(i): [bool(y_pred[i]), False, False, False, False] for i in range(len(y_pred))}
    return float(compute_scoreA(truth, submission))


def load_transcripts() -> dict[str, str]:
    """Return a verbatim ``image_id -> text`` map for the test split (rule 6)."""
    from utils.dataset import DatasetManager

    dataset = DatasetManager().load_dataset(split="test")
    transcripts: dict[str, str] = {}
    for idx in range(len(dataset)):
        sample = dataset[idx]
        transcripts[str(sample["image_id"])] = str(sample.get("text", ""))
    return transcripts


def global_split_reference() -> dict[str, float]:
    """Read the committed global image/text SHAP percentages from the CSV."""
    reference: dict[str, float] = {}
    for line in GLOBAL_SHAP_CSV.read_text(encoding="utf-8").splitlines()[1:]:
        parts = line.split(",")
        if len(parts) == 3:
            reference[parts[0]] = float(parts[2])
    return reference


def save_shap_figure(
    image_id: str,
    image_share: float,
    text_share: float,
    true_label: int,
    pred_label: int,
) -> str:
    """Save a per-example image-vs-text absolute-SHAP share bar chart and return its filename."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(
        ["Image block (CLIP visual)", "Text block (CLIP text)"],
        [100.0 * image_share, 100.0 * text_share],
        color=["#4C72B0", "#DD8452"],
    )
    ax.set_ylabel("Per-example modality reliance (% of total |SHAP|)")
    ax.set_title(
        f"Meme {image_id}: true={true_label}, predicted={pred_label}",
    )
    ax.set_ylim(0, 100)
    for bar, share in zip(bars, [image_share, text_share], strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{100.0 * share:.1f}%",
            ha="center",
            va="bottom",
        )
    fig.tight_layout()
    filename = f"ana01_shap_{image_id}.png"
    fig.savefig(FIG_DIR / filename, dpi=300)
    plt.close(fig)
    return filename


def build_model() -> XGBClassifier:
    """Return the unfitted XGBoost concat classifier with the ablation settings."""
    from xgboost import XGBClassifier

    return XGBClassifier(verbosity=0, random_state=42, tree_method="hist", device="cpu")


def load_phashes() -> dict[str, int]:
    """Load 64-bit perceptual hashes from EXP-02 (``image_id -> int``)."""
    path = ROOT / "results" / "revision" / "exp02" / "phash.csv"
    if not path.exists():
        return {}
    out: dict[str, int] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            out[Path(row["file_name"]).stem] = int(row["phash"], 16)
    return out


def mami_cache_root() -> Path:
    """Return the local Kaggle MAMI dataset root without importing torch."""
    base = (
        Path.home()
        / ".cache"
        / "kagglehub"
        / "datasets"
        / "chukwuebukaanulunko"
        / "multimodal-misogyny-detection-mami-2022"
        / "versions"
    )
    versions = sorted(p for p in base.iterdir() if p.is_dir()) if base.exists() else []
    if not versions:
        raise FileNotFoundError(f"MAMI dataset cache not found under {base}")
    return versions[-1]


def read_split_meta(root: Path, split: str) -> dict[str, tuple[dict[str, str], Path]]:
    """Read ``image_id -> (tsv_row, image_path)`` from ``root`` without importing torch."""
    tsv_name, img_subdir = {
        "train": ("train.tsv", "training_images"),
        "validation": ("validation.tsv", "training_images"),
        "test": ("test.tsv", "test_images"),
    }[split]
    meta: dict[str, tuple[dict[str, str], Path]] = {}
    with (root / tsv_name).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            file_name = row["file_name"]
            meta[Path(file_name).stem] = (
                dict(row),
                root / "MAMI_2022_images" / img_subdir / file_name,
            )
    return meta


def find_background_candidates(max_samples: int = MAX_SAMPLES, top_k: int = 5) -> int:
    """List top visually similar training memes for the committed ANA-01 false positives."""
    splits = {name: load_split(name) for name in SPLITS}
    train, test = splits["train"], splits["test"]
    model = build_model()
    x_train = concat_features(train)
    model.fit(x_train, train.y_a)

    x_test = concat_features(test)
    y_test_pred = np.asarray(model.predict(x_test)).astype(int)
    y_test_prob = np.asarray(model.predict_proba(x_test))[:, 1]
    shap_values, _ = tree_shap_values(model, x_test)
    abs_shap = np.abs(shap_values)
    img_abs = abs_shap[:, :IMAGE_DIM].sum(axis=1)
    tot_abs = img_abs + abs_shap[:, IMAGE_DIM:].sum(axis=1)
    image_share = np.where(tot_abs > 0, img_abs / tot_abs, 0.0)

    committed = json.loads((OUT_DIR / "case_studies.json").read_text(encoding="utf-8"))
    committed_ids = [str(r["image_id"]) for r in committed["records"][:max_samples]]
    id_to_test_idx = {str(tid): i for i, tid in enumerate(test.ids)}
    selected = [id_to_test_idx[cid] for cid in committed_ids]

    y_tr_pred = np.asarray(model.predict(x_train)).astype(int)
    y_tr_prob = np.asarray(model.predict_proba(x_train))[:, 1]
    tr_norm = train.image / np.linalg.norm(train.image, axis=1, keepdims=True)
    te_norm = test.image / np.linalg.norm(test.image, axis=1, keepdims=True)
    phashes = load_phashes()

    root = mami_cache_root()
    tr_meta = {
        k: (str(r.get("text", "")), str(p)) for k, (r, p) in read_split_meta(root, "train").items()
    }
    te_meta = {
        k: (str(r.get("text", "")), str(p)) for k, (r, p) in read_split_meta(root, "test").items()
    }

    for idx in selected:
        fp_id = str(test.ids[idx])
        fp_txt, fp_path = te_meta[fp_id]
        sims = tr_norm @ te_norm[idx]
        fp_hash = phashes.get(fp_id)
        if fp_hash is not None:
            hdists = np.array(
                [(fp_hash ^ phashes[str(tid)]).bit_count() for tid in train.ids],
                dtype=int,
            )
        else:
            hdists = np.full(len(train.ids), -1, dtype=int)

        top_cos = np.argsort(-sims)[:top_k]
        top_phash = np.argsort(hdists)[:3] if fp_hash is not None else np.array([], dtype=int)
        top_neg = np.argsort(np.where((train.y_a == 0) & (y_tr_pred == 0), -sims, np.inf))[:3]
        print(
            f"=== FP {fp_id} | true={test.y_a[idx]} pred={y_test_pred[idx]} "
            f"p1={y_test_prob[idx]:.3f} img_share={100 * image_share[idx]:.2f}% "
            f"path={fp_path} text={fp_txt!r} ==="
        )
        seen: list[tuple[str, int]] = []
        for tag, arr in [("cos", top_cos), ("phash", top_phash), ("y0", top_neg)]:
            for j in arr.tolist():
                seen.append((tag, j))
        printed: set[int] = set()
        for tag, j in seen:
            if j in printed:
                continue
            printed.add(j)
            tid = str(train.ids[j])
            txt, img_path = tr_meta[tid]
            print(
                f"  [{tag:5s}] train={tid:>5s} true={train.y_a[j]} pred={y_tr_pred[j]} "
                f"p1={y_tr_prob[j]:.3f} cos={sims[j]:.4f} phash={hdists[j]:2d} "
                f"path={img_path} text={txt!r}"
            )
    return 0


def detect_photo_box(
    arr: np.ndarray, *, has_divider_line: bool = False
) -> tuple[int, int, int, int]:
    """Return ``(x0, y0, x1, y1)`` of the photograph panel below a top caption bar."""
    h, w = arr.shape[:2]
    gray = arr.mean(axis=2)
    top_limit = int(0.55 * h)
    start_y = int(0.08 * h)

    if has_divider_line:
        # Locate the horizontal border line between a textured header and a light photo top.
        row_med = np.median(gray[start_y : int(0.40 * h)], axis=1)
        divider_rel = int(np.argmin(row_med))
        y0 = start_y + divider_rel + 2
        while y0 < int(0.40 * h) and np.median(gray[y0]) < 180:
            y0 += 1
        y0 = min(y0 + 1, int(0.40 * h))
    else:
        margin = max(1, int(0.05 * w))
        # Use < 225 across the central band to distinguish dense photos from sparse caption text.
        row_photo = np.mean(arr[:, margin : w - margin].min(axis=2) < 225, axis=1)
        row_edge = np.mean(arr[:, margin : w - margin].min(axis=2) < 235, axis=1)
        win = 30
        body_y = int(0.35 * h)
        for y in range(int(0.12 * h), max(int(0.12 * h) + 1, top_limit - win)):
            if float(np.min(row_photo[y : y + win])) >= 0.40:
                body_y = y
                break
        y0 = body_y
        # Walk upward from inside the photo until hitting the >=4 px white spacer below text.
        while y0 > start_y and not np.all(row_edge[max(0, y0 - 4) : y0] < 0.02):
            y0 -= 1
        while y0 < h and row_edge[y0] < 0.02:
            y0 += 1
        logger.debug("Detected body_y=%d -> y0=%d for shape=%s", body_y, y0, arr.shape)

    # Trim outer solid-white padding around the detected photograph panel.
    panel = arr[y0:h]
    nonwhite = panel.min(axis=2) < 245
    col_ink = np.mean(nonwhite, axis=0)
    row_panel_ink = np.mean(nonwhite, axis=1)
    x0, x1, y1 = 0, w, h
    while x0 < w // 4 and col_ink[x0] < 0.005:
        x0 += 1
    while x1 - 1 > 3 * w // 4 and col_ink[x1 - 1] < 0.005:
        x1 -= 1
    while y1 - y0 > h // 4 and row_panel_ink[y1 - y0 - 1] < 0.005:
        y1 -= 1
    return (x0, y0, x1, y1)


def encode_image_files(paths: list[Path], out_npz: Path) -> int:
    """Encode image files with CLIP ViT-L-14-quickgelu in a torch-only process."""
    import open_clip
    import torch

    model_clip, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-L-14-quickgelu", pretrained="openai"
    )
    model_clip.eval()
    imgs = [Image.open(p).convert("RGB") for p in paths]
    batch = torch.stack([preprocess(im) for im in imgs])
    with torch.no_grad():
        feats = model_clip.encode_image(batch)
        feats = feats / feats.norm(dim=-1, keepdim=True)
    np.savez(out_npz, embeddings=feats.float().cpu().numpy())
    return 0


def run_background_swap(
    target_id: str = "15100",
    donor_ids: tuple[str, ...] = ("8255", "1397", "418"),
) -> int:
    """Swap training donor backgrounds into FP ``target_id`` keeping caption placement fixed."""
    splits = {name: load_split(name) for name in SPLITS}
    train, test = splits["train"], splits["test"]
    model = build_model()
    x_train = concat_features(train)
    model.fit(x_train, train.y_a)

    root = mami_cache_root()
    tr_meta = read_split_meta(root, "train")
    te_meta = read_split_meta(root, "test")
    tr_row = {k: r for k, (r, _) in tr_meta.items()}
    te_row = {k: r for k, (r, _) in te_meta.items()}
    tr_idx = {str(tid): i for i, tid in enumerate(train.ids)}
    te_idx = {str(tid): i for i, tid in enumerate(test.ids)}

    target_i = te_idx[target_id]
    target_path = te_meta[target_id][1]
    target_pil = Image.open(target_path).convert("RGB")
    target_arr = np.asarray(target_pil)
    tx0, ty0, tx1, ty1 = detect_photo_box(target_arr)
    logger.info(
        "Target %s size=%s photo_box=(%d,%d,%d,%d)", target_id, target_pil.size, tx0, ty0, tx1, ty1
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    swapped_paths: list[Path] = []
    donor_boxes: dict[str, list[int]] = {}
    for donor_id in donor_ids:
        donor_path = tr_meta[donor_id][1]
        donor_pil = Image.open(donor_path).convert("RGB")
        donor_arr = np.asarray(donor_pil)
        dx0, dy0, dx1, dy1 = detect_photo_box(donor_arr, has_divider_line=(donor_id == "8255"))
        donor_boxes[donor_id] = [dx0, dy0, dx1, dy1]
        logger.info(
            "Donor %s size=%s photo_box=(%d,%d,%d,%d)", donor_id, donor_pil.size, dx0, dy0, dx1, dy1
        )
        crop = donor_pil.crop((dx0, dy0, dx1, dy1)).resize(
            (tx1 - tx0, ty1 - ty0), Image.Resampling.LANCZOS
        )
        swapped_pil = target_pil.copy()
        swapped_pil.paste(crop, (tx0, ty0))
        out_img = OUT_DIR / f"swap_{target_id}_bg_{donor_id}.png"
        swapped_pil.save(out_img)
        swapped_paths.append(out_img)

    # Run CLIP encoding in an isolated child process so torch and xgboost never share libomp.
    emb_npz = OUT_DIR / "_swap_clip_cache.npz"
    cmd = [
        sys.executable,
        "-m",
        "scripts.revision.ana01_case_studies",
        "--encode-out",
        str(emb_npz),
        "--encode-images",
        str(target_path),
        *(str(p) for p in swapped_paths),
    ]
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    clip_vecs = np.load(emb_npz)["embeddings"].astype(np.float32)
    emb_npz.unlink()

    target_reenc = clip_vecs[0]
    npz_cos = float(
        np.dot(target_reenc, test.image[target_i])
        / (np.linalg.norm(target_reenc) * np.linalg.norm(test.image[target_i]))
    )
    orig_x = concat_features(test)[target_i : target_i + 1]
    reenc_x = np.hstack([target_reenc[None, :], test.text[target_i : target_i + 1]])
    orig_p1 = float(model.predict_proba(orig_x)[0, 1])
    reenc_p1 = float(model.predict_proba(reenc_x)[0, 1])
    logger.info(
        "Verification on unmodified %s: cos(reenc, npz)=%.6f, npz p1=%.4f (pred=%d), reenc p1=%.4f (pred=%d)",
        target_id,
        npz_cos,
        orig_p1,
        int(orig_p1 >= 0.5),
        reenc_p1,
        int(reenc_p1 >= 0.5),
    )

    tr_preds = np.asarray(model.predict(x_train)).astype(int)
    tr_probs = np.asarray(model.predict_proba(x_train))[:, 1]
    records: list[dict[str, Any]] = []

    for idx_pos, donor_id in enumerate(donor_ids, start=1):
        donor_i = tr_idx[donor_id]
        out_img = swapped_paths[idx_pos - 1]
        swapped_img_emb = clip_vecs[idx_pos : idx_pos + 1]
        swapped_x = np.hstack([swapped_img_emb, test.text[target_i : target_i + 1]])
        swapped_pred = int(model.predict(swapped_x)[0])
        swapped_p1 = float(model.predict_proba(swapped_x)[0, 1])
        shap_vals, _ = tree_shap_values(model, swapped_x)
        abs_sv = np.abs(shap_vals[0])
        img_abs = float(abs_sv[:IMAGE_DIM].sum())
        txt_abs = float(abs_sv[IMAGE_DIM:].sum())
        img_share = img_abs / (img_abs + txt_abs)

        rec = {
            "target_id": target_id,
            "target_true_label": int(test.y_a[target_i]),
            "target_pred_label": int(orig_p1 >= 0.5),
            "target_prob_misogynous": orig_p1,
            "target_transcript": str(te_row[target_id].get("text", "")),
            "donor_id": donor_id,
            "donor_split": "train",
            "donor_true_label": int(train.y_a[donor_i]),
            "donor_pred_label": int(tr_preds[donor_i]),
            "donor_prob_misogynous": float(tr_probs[donor_i]),
            "donor_transcript": str(tr_row[donor_id].get("text", "")),
            "donor_photo_cosine_with_target": float(
                np.dot(train.image[donor_i], test.image[target_i])
                / (np.linalg.norm(train.image[donor_i]) * np.linalg.norm(test.image[target_i]))
            ),
            "target_photo_box": [tx0, ty0, tx1, ty1],
            "donor_photo_box": donor_boxes[donor_id],
            "swapped_image": str(out_img.relative_to(ROOT)).replace("\\", "/"),
            "swapped_pred_label": swapped_pred,
            "swapped_prob_misogynous": swapped_p1,
            "prediction_flipped": swapped_pred != int(orig_p1 >= 0.5),
            "swapped_image_block_abs_shap": img_abs,
            "swapped_text_block_abs_shap": txt_abs,
            "swapped_image_block_share": img_share,
        }
        records.append(rec)
        logger.info(
            "Swap %s <- bg(%s) [donor true=%d pred=%d p1=%.3f]: swapped pred=%d p1=%.4f flipped=%s img_share=%.2f%%",
            target_id,
            donor_id,
            rec["donor_true_label"],
            rec["donor_pred_label"],
            rec["donor_prob_misogynous"],
            swapped_pred,
            swapped_p1,
            rec["prediction_flipped"],
            100.0 * img_share,
        )

    payload = {
        "task": "ANA-01 background-swap counterfactual test (R1 W4)",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": "uv run python -m scripts.revision.ana01_case_studies --background-swap",
        "model": MODEL_DESCRIPTOR,
        "target_reencode_cosine": npz_cos,
        "target_reencode_prob_misogynous": reenc_p1,
        "records": records,
    }
    (OUT_DIR / "background_swap.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return 0


FN_OUT_DIR = ROOT / "results" / "revision" / "r2_qua"
CONTACT_SHEET = ROOT / "build" / "r2_qua" / "fn_contact_sheet.png"


def _make_contact_sheet(records: list[dict[str, Any]], root: Path, out: Path) -> None:
    """Grid of the candidate memes with ID, P(misogynous) and image share, for choosing by hand.

    Written under build/ (not committed): it reproduces MAMI images, which are not redistributed.
    """
    cols = 6
    rows = (len(records) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.6 * rows))
    for ax in np.asarray(axes).ravel():
        ax.axis("off")
    for ax, rec in zip(np.asarray(axes).ravel(), records, strict=False):
        with Image.open(root / rec["image_path"]) as img:
            ax.imshow(img.convert("RGB"))
        ax.set_title(
            f"{rec['image_id']}  P(mis)={rec['p_misogynous']:.2f}\n"
            f"image share {100 * rec['image_block_share']:.1f}%",
            fontsize=9,
        )
    fig.suptitle("the 33 false negatives (misogynous memes the model missed)", fontsize=12)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def write_fn_candidates(emb_dir: Path) -> int:
    """list every false negative of the model behind the case studies.

    Re-fits the same model on the same embeddings, refuses to continue unless it reproduces the
    committed counts and the six committed false-positive cases exactly, then writes all false
    negatives (no selection) to results/revision/r2_qua/fn_candidates.json.
    """
    committed = json.loads((OUT_DIR / "case_studies.json").read_text(encoding="utf-8"))
    splits = {name: load_split(name, emb_dir) for name in SPLITS}
    train, test = splits["train"], splits["test"]
    if (test.sha256, train.sha256) != (
        committed["test_embedding_sha256"],
        committed["train_embedding_sha256"],
    ):
        raise RuntimeError(
            f"embeddings in {emb_dir} differ from those behind case_studies.json; "
            "pass --embedding-dir with the September files"
        )
    model = build_model()
    model.fit(concat_features(train), train.y_a)
    x_test = concat_features(test)
    y_pred = np.asarray(model.predict(x_test)).astype(int)
    prob = np.asarray(model.predict_proba(x_test))[:, 1]
    shap_values, shap_method = tree_shap_values(model, x_test)
    abs_shap = np.abs(shap_values)
    image_abs = abs_shap[:, :IMAGE_DIM].sum(axis=1)
    text_abs = abs_shap[:, IMAGE_DIM:].sum(axis=1)
    total = image_abs + text_abs
    image_share = np.where(total > 0, image_abs / total, 0.0)

    fp = np.flatnonzero((y_pred == 1) & (test.y_a == 0))
    fn = np.flatnonzero((y_pred == 0) & (test.y_a == 1))
    if (len(fp), len(fn)) != (committed["n_false_positives"], committed["n_false_negatives"]):
        raise RuntimeError(f"re-fit gives {len(fp)} FP / {len(fn)} FN, not the committed counts")
    index_of = {str(tid): i for i, tid in enumerate(test.ids)}
    for rec in committed["records"]:
        i = index_of[str(rec["image_id"])]
        # SHAP contributions are float32; 1e-6 is well above their rounding (~6e-8 observed on
        # 2026-12-09) and far below any difference that could change the ranking.
        if abs(float(image_share[i]) - float(rec["image_block_share"])) > 1e-6:
            raise RuntimeError(f"re-fit does not reproduce case {rec['image_id']}")

    # Transcripts come verbatim from the local MAMI test.tsv (load_transcripts() would contact
    # Kaggle through kagglehub); they must equal the six committed transcripts.
    meta = read_split_meta(mami_cache_root(), "test")
    transcripts = {k: str(row.get("text", "")) for k, (row, _) in meta.items()}
    for rec in committed["records"]:
        if transcripts.get(str(rec["image_id"])) != rec["transcript"]:
            raise RuntimeError(
                f"test.tsv transcript of {rec['image_id']} differs from the committed one"
            )
    records: list[dict[str, Any]] = []
    for i in sorted(fn.tolist(), key=lambda k: int(test.ids[k])):
        image_id = str(test.ids[i])
        img_path = meta[image_id][1]
        records.append(
            {
                "image_id": image_id,
                "split": "test",
                "true_label": int(test.y_a[i]),
                "predicted_label": int(y_pred[i]),
                "error_type": "FN",
                "p_misogynous": float(prob[i]),
                "image_block_abs_shap": float(image_abs[i]),
                "text_block_abs_shap": float(text_abs[i]),
                "image_block_share": float(image_share[i]),
                "text_block_share": float(1.0 - image_share[i]),
                "transcript": transcripts.get(image_id, ""),
                "image_path": str(img_path.relative_to(mami_cache_root())).replace("\\", "/"),
            }
        )
    FN_OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "task": "all false negatives of the ANA-01 model (no selection)",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": (
            "uv run python -m scripts.revision.ana01_case_studies --fn-candidates "
            f"--embedding-dir {str(emb_dir.relative_to(ROOT)).replace(chr(92), '/')}"
        ),
        "model": committed["model"],
        "shap_method": shap_method,
        "test_embedding_file": test.path,
        "test_embedding_sha256": test.sha256,
        "train_embedding_sha256": train.sha256,
        "reproduction_check": (
            "re-fit reproduces the committed FP/FN counts and, within 1e-6 (float32 SHAP), the "
            "image-block share and transcript of all six committed false-positive cases in "
            "results/revision/ana01/case_studies.json"
        ),
        "image_path_root": "MAMI 2022 Kaggle dataset root (not redistributed)",
        "image_share_by_outcome": {
            name: {
                "n": int(mask.sum()),
                "median": float(np.median(image_share[mask])),
                "min": float(image_share[mask].min()),
                "max": float(image_share[mask].max()),
            }
            for name, mask in (
                ("false_positive", (y_pred == 1) & (test.y_a == 0)),
                ("false_negative", (y_pred == 0) & (test.y_a == 1)),
                ("true_positive", (y_pred == 1) & (test.y_a == 1)),
                ("true_negative", (y_pred == 0) & (test.y_a == 0)),
            )
        },
        "records": records,
    }
    out = FN_OUT_DIR / "fn_candidates.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _make_contact_sheet(records, mami_cache_root(), CONTACT_SHEET)
    logger.info("Wrote %s (%d false negatives) and %s", out, len(records), CONTACT_SHEET)
    return 0


def write_fn_selection() -> int:
    """copy the hand-picked false negatives from the candidates file.

    Reads the IDs (first word of each line) from results/revision/r2_qua/selected_ids.txt, copies
    their records unchanged from fn_candidates.json, and writes false_negatives.json.
    """
    candidates = json.loads((FN_OUT_DIR / "fn_candidates.json").read_text(encoding="utf-8"))
    pool = {str(r["image_id"]): r for r in candidates["records"]}
    lines = (FN_OUT_DIR / "selected_ids.txt").read_text(encoding="utf-8").splitlines()
    chosen = [
        (ln.split()[0], ln.split(maxsplit=1)[1] if " " in ln.strip() else "")
        for ln in lines
        if ln.strip()
    ]
    missing = [cid for cid, _ in chosen if cid not in pool]
    if missing or not 1 <= len(chosen) <= 6:
        raise ValueError(
            f"need 1-6 IDs from the 33 candidates; unknown: {missing}, given {len(chosen)}"
        )
    records = []
    for cid, reason in chosen:
        rec = dict(pool[cid])
        records.append(rec)
        logger.info("Selected %s (%s)", cid, reason)
    # Decision D2: at most two SHAP figures, for the chosen memes the model was most sure were
    # harmless (lowest P(misogynous)), in the same style as the false-positive figures.
    for rec in sorted(records, key=lambda r: r["p_misogynous"])[:2]:
        name = save_shap_figure(
            rec["image_id"],
            rec["image_block_share"],
            rec["text_block_share"],
            rec["true_label"],
            rec["predicted_label"],
        )
        rec["figure"] = str((FIG_DIR / name).relative_to(ROOT)).replace("\\", "/")
    reasons = dict(chosen)
    payload = {
        "task": "false-negative case studies chosen by hand",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": "uv run python -m scripts.revision.ana01_case_studies --fn-select",
        "model": candidates["model"],
        "test_embedding_sha256": candidates["test_embedding_sha256"],
        "selection_rule": (
            "Chosen by hand by the authors from the 33 measured false "
            "negatives in results/revision/r2_qua/fn_candidates.json; every value below is copied "
            "unchanged from that file. The authors' reasons are in selection_reasons."
        ),
        "figure_rule": (
            "SHAP figures (decision D2: at most two) for the two chosen memes with the lowest "
            "P(misogynous); only those records carry a figure path"
        ),
        "selection_reasons": reasons,
        "records": records,
    }
    out = FN_OUT_DIR / "false_negatives.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote %s (%d records)", out, len(records))
    return 0


def main() -> int:
    """Re-fit, score, compute SHAP, select misclassified memes and write the artefacts."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--max-samples", type=int, default=MAX_SAMPLES)
    parser.add_argument("--find-bg-candidates", action="store_true")
    parser.add_argument("--background-swap", action="store_true")
    parser.add_argument("--encode-images", nargs="+", default=None)
    parser.add_argument("--encode-out", type=Path, default=None)
    parser.add_argument("--fn-candidates", action="store_true", help="list every false negative")
    parser.add_argument(
        "--fn-select", action="store_true", help="record the hand-picked false negatives"
    )
    parser.add_argument(
        "--embedding-dir",
        type=Path,
        default=None,
        help="folder with {split}_vit_l_14_quickgelu.npz (default results/embeddings)",
    )
    args = parser.parse_args()
    if args.fn_select:
        return write_fn_selection()
    if args.fn_candidates:
        return write_fn_candidates((args.embedding_dir or EMB_DIR).resolve())
    if args.encode_images is not None:
        if args.encode_out is None:
            raise ValueError("--encode-out is required with --encode-images")
        return encode_image_files([Path(p) for p in args.encode_images], args.encode_out)
    if args.find_bg_candidates:
        return find_background_candidates(max_samples=args.max_samples)
    if args.background_swap:
        return run_background_swap()
    max_samples = args.max_samples

    splits = {name: load_split(name) for name in SPLITS}
    train, test = splits["train"], splits["test"]

    model = build_model()
    model.fit(concat_features(train), train.y_a)

    x_test = concat_features(test)
    y_pred = np.asarray(model.predict(x_test)).astype(int)
    score_a = official_score_a(test.y_a, y_pred)
    accuracy = float(np.mean(y_pred == test.y_a))

    misclassified = np.flatnonzero(y_pred != test.y_a)
    false_positives = int(np.sum((y_pred == 1) & (test.y_a == 0)))
    false_negatives = int(np.sum((y_pred == 0) & (test.y_a == 1)))
    logger.info(
        "Test Score A %.4f, accuracy %.4f, %d misclassified (%d FP, %d FN)",
        score_a,
        accuracy,
        len(misclassified),
        false_positives,
        false_negatives,
    )
    if len(misclassified) == 0:
        raise RuntimeError("no misclassified test memes; cannot build case studies")

    shap_values, shap_method = tree_shap_values(model, x_test)
    logger.info("Computed TreeSHAP via %s", shap_method)
    abs_shap = np.abs(shap_values)
    image_abs = abs_shap[:, :IMAGE_DIM].sum(axis=1)
    text_abs = abs_shap[:, IMAGE_DIM:].sum(axis=1)
    total_abs = image_abs + text_abs
    image_share = np.where(total_abs > 0, image_abs / total_abs, 0.0)

    def sort_key(index: int) -> tuple[float, int]:
        return (-float(image_share[index]), int(test.ids[index]))

    selected = sorted((int(i) for i in misclassified), key=sort_key)[:max_samples]

    transcripts = load_transcripts()
    reference = global_split_reference()

    records: list[dict[str, Any]] = []
    for rank, index in enumerate(selected, start=1):
        image_id = str(test.ids[index])
        img_share = float(image_share[index])
        txt_share = float(1.0 - img_share)
        figure = save_shap_figure(
            image_id, img_share, txt_share, int(test.y_a[index]), int(y_pred[index])
        )
        records.append(
            {
                "image_id": image_id,
                "split": "test",
                "model": MODEL_DESCRIPTOR,
                "embedding_file": test.path,
                "embedding_sha256": test.sha256,
                "true_label": int(test.y_a[index]),
                "predicted_label": int(y_pred[index]),
                "error_type": "FP" if y_pred[index] == 1 else "FN",
                "image_block_abs_shap": float(image_abs[index]),
                "text_block_abs_shap": float(text_abs[index]),
                "image_block_share": img_share,
                "text_block_share": txt_share,
                "selection_rank": rank,
                "transcript": transcripts.get(image_id, ""),
                "figure": figure,
            }
        )

    import shap
    import sklearn
    import xgboost

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "task": "ANA-01 qualitative case studies of misclassified memes",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": "uv run python -m scripts.revision.ana01_case_studies",
        "scorer": "scripts/official_mami_evaluation.py (compute_scoreA)",
        "model": MODEL_DESCRIPTOR,
        "shap_method": shap_method,
        "selection_rule": SELECTION_RULE,
        "max_samples": max_samples,
        "test_embedding_file": test.path,
        "test_embedding_sha256": test.sha256,
        "train_embedding_file": train.path,
        "train_embedding_sha256": train.sha256,
        "test_score_a": score_a,
        "test_accuracy": accuracy,
        "n_misclassified": len(misclassified),
        "n_false_positives": false_positives,
        "n_false_negatives": false_negatives,
        "global_modality_shap_percent": reference,
        "versions": {
            "python": platform.python_version(),
            "shap": shap.__version__,
            "xgboost": xgboost.__version__,
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
        },
        "records": records,
    }
    (OUT_DIR / "case_studies.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    summary_lines = [
        "# ANA-01 Qualitative Case Studies of Misclassified Memes",
        "",
        "Model:",
        "",
        "```text",
        MODEL_DESCRIPTOR,
        "```",
        "",
        f"Test Score A (official scorer): {score_a:.4f}; accuracy {accuracy:.4f}.",
        "",
        (
            f"Misclassified test memes: {len(misclassified)} "
            f"({false_positives} false positive, {false_negatives} false negative)."
        ),
        "",
        "## Selection rule",
        "",
        "```text",
        SELECTION_RULE,
        "```",
        "",
        "## Global modality SHAP reference",
        "",
        (
            f"Global XGBoost SHAP split (results/shap_modality_importance.csv): "
            f"image {reference.get('image', float('nan')):.2f}%, "
            f"text {reference.get('text', float('nan')):.2f}%."
        ),
        "",
        "## Selected memes",
        "",
        "| Rank | image_id | True | Predicted | Error | Image |SHAP| share | Figure |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for record in records:
        summary_lines.append(
            f"| {record['selection_rank']} | {record['image_id']} | "
            f"{record['true_label']} | {record['predicted_label']} | "
            f"{record['error_type']} | {100.0 * record['image_block_share']:.2f}% | "
            f"{record['figure']} |"
        )
    (OUT_DIR / "summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    logger.info(
        "Wrote %s, %s and %d figures",
        OUT_DIR / "case_studies.json",
        OUT_DIR / "summary.md",
        len(records),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
