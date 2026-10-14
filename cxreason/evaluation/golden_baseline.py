"""Offline integrity and semantic regression checks for a Path-1 baseline.

``strict`` verification detects changes to the saved baseline artifacts.
``semantic`` verification compares a future implementation while ignoring JSON
formatting and other non-semantic serialization details. Building a manifest
also replays every response through the deterministic scorer and reconstructs
the official Path-1 routing. No model or GPU is required.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from cxreason.evaluation.choice_scorer import score_choice


SCHEMA_VERSION = 1
DEFAULT_BASELINE_ID = "medgemma4b_path1_deterministic_mcq_v1"
MEASUREMENT_TASKS = {
    "rotation",
    "projection",
    "cardiomegaly",
    "mediastinal_widening",
    "carina_angle",
    "aortic_knob_enlargement",
    "descending_aorta_enlargement",
    "descending_aorta_tortuous",
}


class GoldenBaselineError(RuntimeError):
    """Raised when an artifact violates the frozen Path-1 contract."""


@dataclass(frozen=True)
class BaselineLayout:
    output_dir: Path
    inference_root: Path
    scoring_root: Path
    config_path: Path
    metrics_path: Path
    run_summary_path: Path
    model_slug: str
    evaluation_path: str
    scorer: str

    @classmethod
    def discover(cls, output_dir: Path) -> "BaselineLayout":
        output_dir = output_dir.resolve()
        configs = sorted(output_dir.glob("inference/*/*/config.json"))
        if len(configs) != 1:
            raise GoldenBaselineError(
                f"Expected exactly one inference config below {output_dir}, "
                f"found {len(configs)}"
            )
        config_path = configs[0]
        config = _load_json(config_path)
        model_slug = config_path.parent.name
        evaluation_path = _require_string(config, "evaluation_path", config_path)
        scorer = _require_string(config, "scorer", config_path)
        inference_root = config_path.parent
        scoring_root = output_dir / "scoring" / evaluation_path / scorer / model_slug
        if not scoring_root.is_dir():
            raise GoldenBaselineError(f"Missing scoring directory: {scoring_root}")
        return cls(
            output_dir=output_dir,
            inference_root=inference_root,
            scoring_root=scoring_root,
            config_path=config_path,
            metrics_path=output_dir / "metrics.txt",
            run_summary_path=output_dir / "run_summary.json",
            model_slug=model_slug,
            evaluation_path=evaluation_path,
            scorer=scorer,
        )


@dataclass(frozen=True)
class ExpectedStage:
    key: str
    scorer_stage: str
    question: str
    answer: str
    images: tuple[Path, ...]


def _load_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise GoldenBaselineError(f"Cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise GoldenBaselineError(f"Expected a JSON object in {path}")
    return value


def _require_string(payload: dict[str, Any], key: str, source: Path) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise GoldenBaselineError(f"Missing string {key!r} in {source}")
    return value


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else [value]


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return _sha256_bytes(payload)


def _case_files(root: Path) -> dict[str, Path]:
    return {
        path.relative_to(root).as_posix(): path
        for path in sorted(root.glob("*/*.json"))
    }


def _find_stage_file(qa_root: Path, task: str, stage: str, dicom: str) -> Path:
    matches = sorted((qa_root / task / "path1" / stage).glob(f"*/{dicom}.json"))
    if len(matches) != 1:
        raise GoldenBaselineError(
            f"Expected one QA file for {task}/{stage}/{dicom}, found {len(matches)}"
        )
    return matches[0]


def _qa_pairs(payload: dict[str, Any], source: Path) -> list[tuple[str, str]]:
    questions = _as_list(payload.get("question"))
    answers = _as_list(payload.get("answer"))
    if not questions or len(questions) != len(answers):
        raise GoldenBaselineError(
            f"Question/answer count mismatch in {source}: "
            f"{len(questions)} questions and {len(answers)} answers"
        )
    pairs: list[tuple[str, str]] = []
    for question, answer in zip(questions, answers):
        if not isinstance(question, str) or not isinstance(answer, str):
            raise GoldenBaselineError(f"Non-string question or answer in {source}")
        pairs.append((question, answer))
    return pairs


def _stored_score(scoring: dict[str, Any], stage_key: str, source: Path) -> int:
    key = f"stage-{stage_key}"
    value = scoring.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise GoldenBaselineError(f"Missing integer {key!r} in {source}")
    return value


def _expected_stages(
    *,
    task: str,
    dicom: str,
    scoring: dict[str, Any],
    scoring_path: Path,
    qa_root: Path,
    benchmark_root: Path,
    mimic_root: Path,
    qa_files: set[Path],
) -> list[ExpectedStage]:
    stages: list[ExpectedStage] = []
    init_path = qa_root / task / "path1" / "init" / "basic" / f"{dicom}.json"
    qa_files.add(init_path)
    init = _load_json(init_path)
    init_pairs = _qa_pairs(init, init_path)
    if len(init_pairs) != 1:
        raise GoldenBaselineError(f"Expected one initial question in {init_path}")
    init_images = init.get("img_path")
    if not isinstance(init_images, list) or not all(
        isinstance(value, str) for value in init_images
    ):
        raise GoldenBaselineError(f"Invalid img_path in {init_path}")
    stages.append(
        ExpectedStage(
            "init",
            "init",
            init_pairs[0][0],
            init_pairs[0][1],
            tuple(mimic_root / value for value in init_images),
        )
    )
    if _stored_score(scoring, "init", scoring_path) == -1:
        return stages

    criteria_path = _find_stage_file(qa_root, task, "stage1", dicom)
    qa_files.add(criteria_path)
    criteria_pairs = _qa_pairs(_load_json(criteria_path), criteria_path)
    for index, (question, answer) in enumerate(criteria_pairs):
        key = f"criteria_{index}"
        stages.append(ExpectedStage(key, "criteria", question, answer, ()))
        if _stored_score(scoring, key, scoring_path) != 1:
            return stages

    custom_path = qa_root / task / "path1" / "stage1.5" / "basic" / f"{dicom}.json"
    if custom_path.is_file():
        qa_files.add(custom_path)
        custom_pairs = _qa_pairs(_load_json(custom_path), custom_path)
        if len(custom_pairs) != 1:
            raise GoldenBaselineError(f"Expected one Stage 1.5 question in {custom_path}")
        stages.append(
            ExpectedStage(
                "custom_criteria",
                "custom_criteria",
                custom_pairs[0][0],
                custom_pairs[0][1],
                (),
            )
        )
        if _stored_score(scoring, "custom_criteria", scoring_path) != 1:
            return stages

    body_path = _find_stage_file(qa_root, task, "stage2", dicom)
    qa_files.add(body_path)
    body = _load_json(body_path)
    body_pairs = _qa_pairs(body, body_path)
    image_groups = body.get("img_path")
    if not isinstance(image_groups, list) or len(image_groups) != len(body_pairs):
        raise GoldenBaselineError(f"Stage-2 image-group mismatch in {body_path}")
    for index, ((question, answer), image_group) in enumerate(
        zip(body_pairs, image_groups)
    ):
        if not isinstance(image_group, list) or not all(
            isinstance(value, str) for value in image_group
        ):
            raise GoldenBaselineError(f"Invalid Stage-2 image group in {body_path}")
        key = f"bodypart_{index}"
        images = tuple(
            benchmark_root / "segmask_bodypart" / value.lstrip("/\\")
            for value in image_group
        )
        stages.append(ExpectedStage(key, "bodypart", question, answer, images))
        if _stored_score(scoring, key, scoring_path) != 1:
            return stages

    measurement_path = qa_root / task / "path1" / "stage3" / "basic" / f"{dicom}.json"
    qa_files.add(measurement_path)
    measurement_pairs = _qa_pairs(_load_json(measurement_path), measurement_path)
    if len(measurement_pairs) != 1:
        raise GoldenBaselineError(f"Expected one Stage-3 question in {measurement_path}")
    stages.append(
        ExpectedStage(
            "measurement",
            "measurement",
            measurement_pairs[0][0],
            measurement_pairs[0][1],
            (),
        )
    )
    if _stored_score(scoring, "measurement", scoring_path) != 1:
        return stages

    final_path = qa_root / task / "path1" / "stage4" / "basic" / f"{dicom}.json"
    qa_files.add(final_path)
    final_pairs = _qa_pairs(_load_json(final_path), final_path)
    if len(final_pairs) != 1:
        raise GoldenBaselineError(f"Expected one Stage-4 question in {final_path}")
    stages.append(ExpectedStage("final", "final", *final_pairs[0], ()))
    return stages


def _absolute_key(path: Path) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(path)))


def _portable_image_ref(path: Path, benchmark_root: Path, mimic_root: Path) -> str:
    absolute = Path(os.path.abspath(os.fspath(path)))
    for label, root in (("benchmark", benchmark_root), ("mimic", mimic_root)):
        try:
            relative = absolute.relative_to(Path(os.path.abspath(os.fspath(root))))
        except ValueError:
            continue
        return f"{label}:{relative.as_posix()}"
    return absolute.as_posix()


def _validate_case(
    *,
    task: str,
    dicom: str,
    inference_path: Path,
    scoring_path: Path,
    qa_root: Path,
    benchmark_root: Path,
    mimic_root: Path,
    qa_files: set[Path],
    image_inventory: dict[str, int],
) -> tuple[dict[str, Any], Counter[str], Counter[str]]:
    inference = _load_json(inference_path)
    scoring = _load_json(scoring_path)
    if inference.get("dicom") != dicom:
        raise GoldenBaselineError(
            f"DICOM mismatch in {inference_path}: {inference.get('dicom')!r}"
        )
    stages = _expected_stages(
        task=task,
        dicom=dicom,
        scoring=scoring,
        scoring_path=scoring_path,
        qa_root=qa_root,
        benchmark_root=benchmark_root,
        mimic_root=mimic_root,
        qa_files=qa_files,
    )
    expected_stage_keys = [stage.key for stage in stages]
    actual_stage_keys = sorted(
        key.removeprefix("stage-")
        for key in inference
        if key.startswith("stage-")
    )
    if sorted(expected_stage_keys) != actual_stage_keys:
        raise GoldenBaselineError(
            f"Routing mismatch for {task}/{dicom}: expected {expected_stage_keys}, "
            f"found {actual_stage_keys}"
        )

    expected_scoring_keys = {f"stage-{key}" for key in expected_stage_keys}
    if "final" in expected_stage_keys and task in MEASUREMENT_TASKS:
        expected_scoring_keys.add("stage-measured_value")
        if scoring.get("stage-measured_value") != "deterministic":
            raise GoldenBaselineError(f"Invalid measured-value marker in {scoring_path}")
    actual_scoring_keys = {key for key in scoring if key.startswith("stage-")}
    if expected_scoring_keys != actual_scoring_keys:
        raise GoldenBaselineError(
            f"Scoring-key mismatch for {task}/{dicom}: expected "
            f"{sorted(expected_scoring_keys)}, found {sorted(actual_scoring_keys)}"
        )

    audit = inference.get("scorer_audit")
    if not isinstance(audit, dict) or set(audit) != set(expected_stage_keys):
        raise GoldenBaselineError(f"Scorer-audit routing mismatch for {task}/{dicom}")

    semantic_stages: list[dict[str, Any]] = []
    attempts: Counter[str] = Counter()
    correct: Counter[str] = Counter()
    for stage in stages:
        record = inference.get(f"stage-{stage.key}")
        if not isinstance(record, dict):
            raise GoldenBaselineError(f"Missing stage-{stage.key} in {inference_path}")
        if record.get("query") != stage.question:
            raise GoldenBaselineError(f"Question mismatch at {task}/{dicom}/{stage.key}")
        if record.get("answer") != stage.answer:
            raise GoldenBaselineError(
                f"Reference-answer mismatch at {task}/{dicom}/{stage.key}"
            )
        recorded_images = record.get("img_path")
        if not isinstance(recorded_images, list) or not all(
            isinstance(value, str) for value in recorded_images
        ):
            raise GoldenBaselineError(f"Invalid image list at {task}/{dicom}/{stage.key}")
        if [_absolute_key(Path(value)) for value in recorded_images] != [
            _absolute_key(value) for value in stage.images
        ]:
            raise GoldenBaselineError(
                f"Image ordering/path mismatch at {task}/{dicom}/{stage.key}"
            )
        portable_images: list[str] = []
        for image in stage.images:
            if not image.is_file():
                raise GoldenBaselineError(
                    f"Missing image for {task}/{dicom}/{stage.key}: {image}"
                )
            portable = _portable_image_ref(image, benchmark_root, mimic_root)
            image_inventory[portable] = image.stat().st_size
            portable_images.append(portable)

        response = record.get("response")
        if not isinstance(response, str):
            raise GoldenBaselineError(f"Missing response at {task}/{dicom}/{stage.key}")
        rescored = score_choice(
            stage=stage.scorer_stage,
            question=stage.question,
            answer=stage.answer,
            response=response,
        )
        stored_score = _stored_score(scoring, stage.key, scoring_path)
        if rescored.score != stored_score:
            raise GoldenBaselineError(
                f"Rescore mismatch at {task}/{dicom}/{stage.key}: "
                f"saved={stored_score}, replayed={rescored.score}"
            )
        expected_audit = json.loads(json.dumps(asdict(rescored)))
        if audit.get(stage.key) != expected_audit:
            raise GoldenBaselineError(
                f"Scorer-audit mismatch at {task}/{dicom}/{stage.key}"
            )
        category = re.sub(r"_\d+$", "", stage.key)
        attempts[category] += 1
        if stored_score == 1:
            correct[category] += 1
        semantic_stages.append(
            {
                "key": stage.key,
                "scorer_stage": stage.scorer_stage,
                "query": stage.question,
                "answer": stage.answer,
                "response": response,
                "images": portable_images,
                "score": stored_score,
                "audit": expected_audit,
            }
        )

    semantic_case = {
        "task": task,
        "dicom": dicom,
        "system_message": inference.get("system_message"),
        "cxr_path": str(inference.get("cxr_path", "")).replace("\\", "/"),
        "measured_value": inference.get("measured_value"),
        "scorer": inference.get("scorer"),
        "stages": semantic_stages,
        "measured_value_marker": scoring.get("stage-measured_value"),
    }
    return (
        {
            "semantic_sha256": canonical_sha256(semantic_case),
            "inference_sha256": sha256_file(inference_path),
            "scoring_sha256": sha256_file(scoring_path),
            "route": expected_stage_keys,
        },
        attempts,
        correct,
    )


def _parse_metrics(path: Path) -> dict[str, float | str]:
    if not path.is_file():
        raise GoldenBaselineError(f"Missing metrics file: {path}")
    metrics: dict[str, float | str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([A-Za-z0-9_]+):\s*(.+)", line.strip())
        if not match:
            continue
        key, raw_value = match.groups()
        try:
            metrics[key] = float(raw_value)
        except ValueError:
            metrics[key] = raw_value
    required = {
        "Completion_score",
        "Completion_refined",
        "Depth_score",
        "Depth_refined",
        "Consistency_score",
        "Alignment_score",
        "Alignment_refined",
    }
    missing = required - set(metrics)
    if missing:
        raise GoldenBaselineError(f"Missing metrics in {path}: {sorted(missing)}")
    return metrics


def _tree_sha256(values: dict[str, str]) -> str:
    return canonical_sha256(dict(sorted(values.items())))


def build_manifest(
    output_dir: Path,
    *,
    benchmark_root: Path | None = None,
    mimic_root: Path | None = None,
    baseline_id: str = DEFAULT_BASELINE_ID,
) -> dict[str, Any]:
    """Validate an offline Path-1 run and return its reproducibility manifest."""

    layout = BaselineLayout.discover(output_dir)
    config = _load_json(layout.config_path)
    benchmark_root = (
        benchmark_root.resolve()
        if benchmark_root is not None
        else Path(_require_string(config, "cxreasonbench_base_dir", layout.config_path))
    )
    mimic_root = (
        mimic_root.resolve()
        if mimic_root is not None
        else Path(_require_string(config, "mimic_cxr_base", layout.config_path))
    )
    qa_root = benchmark_root / "qa"
    dx_path = benchmark_root / "dx_by_dicoms.json"
    if not qa_root.is_dir() or not dx_path.is_file() or not mimic_root.is_dir():
        raise GoldenBaselineError(
            "Benchmark or MIMIC roots are incomplete: "
            f"qa={qa_root}, index={dx_path}, mimic={mimic_root}"
        )

    dx_by_dicoms = _load_json(dx_path)
    selected_tasks = config.get("selected_tasks")
    if not isinstance(selected_tasks, list) or not all(
        isinstance(task, str) for task in selected_tasks
    ):
        raise GoldenBaselineError(f"Invalid selected_tasks in {layout.config_path}")
    expected_cases: dict[str, tuple[str, str]] = {}
    task_case_counts: dict[str, int] = {}
    selected_index: dict[str, list[str]] = {}
    for task in selected_tasks:
        dicoms = dx_by_dicoms.get(task)
        if not isinstance(dicoms, list) or not all(isinstance(dicom, str) for dicom in dicoms):
            raise GoldenBaselineError(f"Invalid DICOM index for task {task!r}")
        limit = config.get("limit_per_task")
        if limit is not None:
            if not isinstance(limit, int) or limit <= 0:
                raise GoldenBaselineError("limit_per_task must be null or positive")
            dicoms = dicoms[:limit]
        selected_index[task] = dicoms
        task_case_counts[task] = len(dicoms)
        for dicom in dicoms:
            key = f"{task}/{dicom}.json"
            if key in expected_cases:
                raise GoldenBaselineError(f"Duplicate expected case: {key}")
            expected_cases[key] = (task, dicom)

    inference_files = _case_files(layout.inference_root)
    scoring_files = _case_files(layout.scoring_root)
    expected_keys = set(expected_cases)
    if set(inference_files) != expected_keys:
        missing = sorted(expected_keys - set(inference_files))[:10]
        extra = sorted(set(inference_files) - expected_keys)[:10]
        raise GoldenBaselineError(
            f"Inference case set mismatch: missing={missing}, extra={extra}"
        )
    if set(scoring_files) != expected_keys:
        missing = sorted(expected_keys - set(scoring_files))[:10]
        extra = sorted(set(scoring_files) - expected_keys)[:10]
        raise GoldenBaselineError(
            f"Scoring case set mismatch: missing={missing}, extra={extra}"
        )

    qa_files: set[Path] = set()
    image_inventory: dict[str, int] = {}
    cases: dict[str, dict[str, Any]] = {}
    stage_attempts: Counter[str] = Counter()
    stage_correct: Counter[str] = Counter()
    route_counts: Counter[str] = Counter()
    for key in sorted(expected_cases):
        task, dicom = expected_cases[key]
        snapshot, attempts, correct = _validate_case(
            task=task,
            dicom=dicom,
            inference_path=inference_files[key],
            scoring_path=scoring_files[key],
            qa_root=qa_root,
            benchmark_root=benchmark_root,
            mimic_root=mimic_root,
            qa_files=qa_files,
            image_inventory=image_inventory,
        )
        cases[key] = snapshot
        stage_attempts.update(attempts)
        stage_correct.update(correct)
        route_counts[",".join(snapshot["route"])] += 1

    qa_hashes: dict[str, str] = {}
    for qa_file in sorted(qa_files):
        if not qa_file.is_file():
            raise GoldenBaselineError(f"Missing referenced QA file: {qa_file}")
        qa_hashes[qa_file.relative_to(benchmark_root).as_posix()] = sha256_file(qa_file)

    core_config_keys = (
        "model_id",
        "model_revision",
        "img_size",
        "max_new_tokens",
        "seed",
        "shot",
        "evaluation_path",
        "scorer",
        "selected_tasks",
        "limit_per_task",
    )
    core_config = {key: config.get(key) for key in core_config_keys}
    run_summary = _load_json(layout.run_summary_path) if layout.run_summary_path.is_file() else None
    metrics = _parse_metrics(layout.metrics_path)
    inference_hashes = {key: cases[key]["inference_sha256"] for key in sorted(cases)}
    scoring_hashes = {key: cases[key]["scoring_sha256"] for key in sorted(cases)}
    return {
        "schema_version": SCHEMA_VERSION,
        "baseline_id": baseline_id,
        "layout": {
            "inference": layout.inference_root.relative_to(layout.output_dir).as_posix(),
            "scoring": layout.scoring_root.relative_to(layout.output_dir).as_posix(),
            "metrics": layout.metrics_path.name,
            "run_summary": layout.run_summary_path.name,
        },
        "config": {
            "core": core_config,
            "core_sha256": canonical_sha256(core_config),
            "raw_sha256": sha256_file(layout.config_path),
            "model_path": config.get("model_path"),
            "environment": config.get("environment"),
        },
        "dataset": {
            "benchmark_root": benchmark_root.as_posix(),
            "mimic_root": mimic_root.as_posix(),
            "case_index_sha256": canonical_sha256(selected_index),
            "dx_by_dicoms_sha256": sha256_file(dx_path),
            "qa_file_count": len(qa_hashes),
            "qa_tree_sha256": _tree_sha256(qa_hashes),
            "image_count": len(image_inventory),
            "image_inventory_sha256": canonical_sha256(dict(sorted(image_inventory.items()))),
        },
        "results": {
            "case_count": len(cases),
            "task_case_counts": dict(sorted(task_case_counts.items())),
            "stage_attempts": dict(sorted(stage_attempts.items())),
            "stage_correct": dict(sorted(stage_correct.items())),
            "route_counts": dict(sorted(route_counts.items())),
            "metrics": metrics,
        },
        "artifacts": {
            "inference_tree_sha256": _tree_sha256(inference_hashes),
            "scoring_tree_sha256": _tree_sha256(scoring_hashes),
            "metrics_sha256": sha256_file(layout.metrics_path),
            "run_summary_sha256": sha256_file(layout.run_summary_path) if layout.run_summary_path.is_file() else None,
            "run_summary": run_summary,
        },
        "cases": cases,
    }


def _semantic_projection(manifest: dict[str, Any]) -> dict[str, Any]:
    cases = manifest.get("cases", {})
    return {
        "schema_version": manifest.get("schema_version"),
        "baseline_id": manifest.get("baseline_id"),
        "config": {
            "core": manifest.get("config", {}).get("core"),
            "core_sha256": manifest.get("config", {}).get("core_sha256"),
        },
        "dataset": {
            key: manifest.get("dataset", {}).get(key)
            for key in (
                "case_index_sha256",
                "dx_by_dicoms_sha256",
                "qa_file_count",
                "qa_tree_sha256",
                "image_count",
                "image_inventory_sha256",
            )
        },
        "results": manifest.get("results"),
        "cases": {
            key: {
                "semantic_sha256": value.get("semantic_sha256"),
                "route": value.get("route"),
            }
            for key, value in cases.items()
        },
    }


def _diff(expected: Any, actual: Any, *, limit: int = 50) -> list[str]:
    differences: list[str] = []

    def visit(left: Any, right: Any, path: str) -> None:
        if len(differences) >= limit:
            return
        if type(left) is not type(right):
            differences.append(f"{path}: type {type(left).__name__} != {type(right).__name__}")
            return
        if isinstance(left, dict):
            left_keys, right_keys = set(left), set(right)
            if left_keys != right_keys:
                differences.append(
                    f"{path}: missing={sorted(left_keys - right_keys)[:5]}, "
                    f"extra={sorted(right_keys - left_keys)[:5]}"
                )
            for key in sorted(left_keys & right_keys):
                visit(left[key], right[key], f"{path}.{key}")
            return
        if isinstance(left, list):
            if len(left) != len(right):
                differences.append(f"{path}: length {len(left)} != {len(right)}")
            for index, (left_value, right_value) in enumerate(zip(left, right)):
                visit(left_value, right_value, f"{path}[{index}]")
            return
        if left != right:
            differences.append(f"{path}: {left!r} != {right!r}")

    visit(expected, actual, "$")
    return differences


def compare_manifests(
    expected: dict[str, Any], actual: dict[str, Any], *, mode: str = "strict"
) -> list[str]:
    """Return differences between an expected and actual manifest."""

    if mode not in {"strict", "semantic"}:
        raise ValueError("mode must be 'strict' or 'semantic'")
    if mode == "semantic":
        expected, actual = _semantic_projection(expected), _semantic_projection(actual)
    return _diff(expected, actual)


def load_manifest(path: Path) -> dict[str, Any]:
    manifest = _load_json(path)
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise GoldenBaselineError(
            f"Unsupported manifest schema in {path}: {manifest.get('schema_version')!r}"
        )
    return manifest


def write_manifest(path: Path, manifest: dict[str, Any], *, overwrite: bool = False) -> None:
    if path.exists() and not overwrite:
        raise GoldenBaselineError(
            f"Manifest already exists: {path}. Pass overwrite=True to replace it."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def summary_lines(manifest: dict[str, Any]) -> Iterable[str]:
    results = manifest["results"]
    dataset = manifest["dataset"]
    yield f"Baseline: {manifest['baseline_id']}"
    yield f"Cases: {results['case_count']}"
    yield f"Tasks: {len(results['task_case_counts'])}"
    yield f"Referenced QA files: {dataset['qa_file_count']}"
    yield f"Referenced images: {dataset['image_count']}"
    yield f"Stage attempts: {json.dumps(results['stage_attempts'], sort_keys=True)}"
    yield f"Stage correct: {json.dumps(results['stage_correct'], sort_keys=True)}"
    yield f"Metrics: {json.dumps(results['metrics'], sort_keys=True)}"

