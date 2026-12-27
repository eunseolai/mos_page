"""Validate evaluator CSVs and report descriptive and paired TTS results."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import itertools
import json
import math
from pathlib import Path
import re
import statistics
import sys

from generate_manifest import KIND, MODELS, ROOT, STYLES, condition

PREDICTIONS = (*STYLES, "uncertain")
SCOPES = ("all", *STYLES)
EXPECTED_EVALUATORS = 5
TRIALS = 16
FIELDS = (
    "evaluator_id", "presentation_order", "audio_filename", "speaker_id", "model",
    "training_loss", "enhancement_applied", "target_style", "predicted_style",
    "naturalness_score", "style_correct", "audio_duration_seconds", "response_time_seconds",
    "playback_count", "timestamp",
)
BLIND_FIELDS = (
    "evaluator_id", "dataset_id", "presentation_order", "clip_id", "predicted_style",
    "naturalness_score", "audio_duration_seconds", "response_time_seconds",
    "playback_count", "timestamp",
)
PAIRS = (
    ("gradient_loss_without_enhancement", "baseline", "gradient"),
    ("gradient_loss_with_enhancement", "baseline_enhanced", "gradient_enhanced"),
    ("enhancement_original_loss", "baseline", "baseline_enhanced"),
    ("enhancement_gradient_loss", "gradient", "gradient_enhanced"),
)
OUTPUT_CSVS = {"mos_summary.csv", "mos_comparisons.csv", "style_confusion_matrix.csv"}


def load_samples(path):
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    if manifest.get("kind") != KIND:
        raise ValueError("평가용 manifest 형식이 올바르지 않습니다.")
    speakers = set(manifest["speakers"])
    samples = manifest["samples"]
    by_name = {row["audio_filename"]: row for row in samples}
    keys = {(row["speaker_id"], row["model"], row["target_style"]) for row in samples}
    if (len(speakers) != 2 or len(samples) != TRIALS or len(by_name) != TRIALS
            or keys != set(itertools.product(speakers, MODELS, STYLES))):
        raise ValueError("평가용 manifest에 필요한 16개 조합이 없습니다.")
    for row in samples:
        loss, enhancement = condition(row["model"])
        duration = row["audio_duration_seconds"]
        if (row["training_loss"] != loss or row["enhancement_applied"] != enhancement
                or not math.isfinite(duration) or duration <= 0):
            raise ValueError(f"평가용 manifest 음성 메타데이터 오류: {row['audio_filename']}")
    return by_name, sorted(speakers)


def join_blind_response(row, samples, key_dir, source_dataset_id, keys):
    dataset_id = row["dataset_id"]
    clip_id = row["clip_id"]
    if not re.fullmatch(r"[0-9a-f]{32}", dataset_id):
        raise ValueError(f"dataset_id 형식 오류: {dataset_id!r}")
    if not re.fullmatch(r"clip_[0-9a-f]{32}", clip_id):
        raise ValueError(f"clip_id 형식 오류: {clip_id!r}")
    if dataset_id not in keys:
        key_path = key_dir / f"{dataset_id}.json"
        key = json.loads(key_path.read_text(encoding="utf-8-sig"))
        if key["source_dataset_id"] != source_dataset_id:
            raise ValueError(f"{dataset_id}: 이 정답표에 해당하는 로컬 manifest를 지정하세요.")
        mapping = key["clips"]
        if (not isinstance(mapping, dict) or not all(
            re.fullmatch(r"clip_[0-9a-f]{32}", clip) for clip in mapping
        ) or sorted(mapping.values()) != sorted(samples)):
            raise ValueError(f"{dataset_id}: 로컬 정답표의 익명 ID와 원본 음성이 일치하지 않습니다.")
        keys[dataset_id] = mapping
    filename = keys[dataset_id].get(clip_id)
    if filename is None:
        raise ValueError(f"로컬 정답표에 없는 음성: {clip_id}")
    sample = samples[filename]
    return {
        **row,
        **{field: str(sample[field]) for field in (
            "audio_filename", "speaker_id", "model", "training_loss",
            "enhancement_applied", "target_style",
        )},
        "style_correct": str(int(row["predicted_style"] == sample["target_style"])),
    }


def read_csvs(folder, diagnostics, samples, key_dir, source_dataset_id):
    files = sorted(path for path in folder.glob("*.csv") if path.name not in OUTPUT_CSVS)
    rows = []
    keys = {}
    for path in files:
        try:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream, strict=True)
                header = reader.fieldnames or []
                blind = set(BLIND_FIELDS).issubset(header)
                if len(header) != len(set(header)) or (not blind and not set(FIELDS).issubset(header)):
                    diagnostics.append(f"오류 {path.name}: 필수 열 누락 또는 열 이름 중복")
                    continue
                file_evaluators = set()
                for row in reader:
                    location = f"{path.name}:{reader.line_num}"
                    if None in row or any(value is None for value in row.values()):
                        diagnostics.append(f"오류 {location}: CSV 열 수가 헤더와 다릅니다")
                        rows.append((path.name, location, None))
                        continue
                    if row["evaluator_id"].strip():
                        file_evaluators.add(row["evaluator_id"])
                    if blind:
                        try:
                            row = join_blind_response(row, samples, key_dir, source_dataset_id, keys)
                        except (OSError, ValueError, KeyError, TypeError) as exc:
                            diagnostics.append(f"오류 {location}: 익명 응답 연결 실패: {exc}")
                            rows.append((path.name, location, None))
                            continue
                    rows.append((path.name, location, row))
                if len(file_evaluators) > 1:
                    diagnostics.append(f"경고 {path.name}: 한 파일에 여러 평가자 ID가 있습니다: "
                                       f"{', '.join(sorted(file_evaluators))}")
        except (OSError, UnicodeError, csv.Error) as exc:
            diagnostics.append(f"오류 {path.name}: CSV 읽기 실패: {exc}")
    if not files:
        diagnostics.append("경고 입력 응답 CSV가 없습니다.")
    return rows, len(files)


def validate_row(raw, samples):
    errors = []
    normalized = raw.copy()
    for field in FIELDS:
        if not raw[field].strip():
            errors.append(f"{field} 누락")
    if raw["evaluator_id"] != raw["evaluator_id"].strip():
        errors.append("evaluator_id 앞뒤에 공백이 있습니다")
    for field, choices in (
        ("model", MODELS), ("training_loss", ("baseline", "gradient")),
        ("target_style", STYLES), ("predicted_style", PREDICTIONS),
    ):
        if raw[field] not in choices:
            errors.append(f"{field} 값 오류: {raw[field]!r}")
    for field, low, high in (
        ("presentation_order", 1, TRIALS), ("naturalness_score", 1, 5),
        ("style_correct", 0, 1), ("enhancement_applied", 0, 1),
        ("playback_count", 1, None),
    ):
        try:
            value = int(raw[field])
            if str(value) != raw[field] or value < low or (high is not None and value > high):
                raise ValueError
            normalized[field] = value
        except ValueError:
            errors.append(f"{field} 정수 또는 범위 오류: {raw[field]!r}")
    for field in ("audio_duration_seconds", "response_time_seconds"):
        try:
            value = float(raw[field])
            if not math.isfinite(value) or value <= 0:
                raise ValueError
            normalized[field] = value
        except ValueError:
            errors.append(f"{field} 양수 또는 유한값 오류: {raw[field]!r}")
    try:
        timestamp = datetime.fromisoformat(raw["timestamp"])
        if timestamp.utcoffset() is None:
            raise ValueError
        normalized["timestamp"] = timestamp
    except ValueError:
        errors.append(f"timestamp ISO 8601 시간대 포함 형식 오류: {raw['timestamp']!r}")
    sample = samples.get(raw["audio_filename"])
    if sample is None:
        errors.append(f"manifest에 없는 음성: {raw['audio_filename']!r}")
    else:
        for field in ("speaker_id", "model", "training_loss", "enhancement_applied", "target_style"):
            if normalized[field] != sample[field]:
                errors.append(f"{field} manifest 불일치: {raw[field]!r}, 기대값 {sample[field]!r}")
        duration = normalized["audio_duration_seconds"]
        if isinstance(duration, float) and not math.isclose(
            duration, sample["audio_duration_seconds"], rel_tol=0, abs_tol=0.000001
        ):
            errors.append("audio_duration_seconds manifest 불일치")
    expected = int(raw["predicted_style"] == raw["target_style"])
    if normalized["style_correct"] != expected:
        errors.append(f"style_correct 계산 오류: {raw['style_correct']!r}, 기대값 {expected}")
    return normalized, errors


def valid_responses(rows, samples, diagnostics):
    id_files = defaultdict(set)
    exact = {}
    by_audio = defaultdict(list)
    by_order = defaultdict(list)
    candidates = {}
    invalid = set()

    for filename, location, raw in rows:
        if raw is None:
            continue
        evaluator = raw["evaluator_id"]
        if evaluator.strip():
            id_files[evaluator].add(filename)
        signature = tuple(raw[field] for field in FIELDS)
        if signature in exact:
            diagnostics.append(f"경고 {location}: 동일 응답 중복, 첫 기록 {exact[signature]}만 유지")
            continue
        exact[signature] = location
        normalized, errors = validate_row(raw, samples)
        if errors:
            diagnostics.append(f"오류 {location}: {' / '.join(errors)}")
            invalid.add(location)
        candidates[location] = normalized
        if evaluator.strip() and raw["audio_filename"].strip():
            by_audio[evaluator, raw["audio_filename"]].append(location)
        order = normalized["presentation_order"]
        if evaluator.strip() and isinstance(order, int):
            by_order[evaluator, order].append(location)

    for evaluator, files in sorted(id_files.items()):
        if len(files) > 1:
            diagnostics.append(f"경고 평가자 ID {evaluator!r}가 여러 파일에 있습니다: "
                               f"{', '.join(sorted(files))}")
    for field, groups in (("동일 음성", by_audio), ("presentation_order", by_order)):
        for (evaluator, value), locations in groups.items():
            if len(locations) > 1:
                diagnostics.append(f"오류 {evaluator!r} {field} 중복 ({value!r}): "
                                   f"{', '.join(locations)}. 충돌 행 모두 제외")
                invalid.update(locations)
    return [row for location, row in candidates.items() if location not in invalid], sorted(id_files)


def describe(rows):
    scores = [row["naturalness_score"] for row in rows]
    return {
        "n": len(rows),
        "mos_mean": statistics.mean(scores) if scores else None,
        "mos_sd": statistics.stdev(scores) if len(scores) > 1 else None,
        "accuracy_percent": statistics.mean(row["style_correct"] for row in rows) * 100 if rows else None,
        "uncertain_percent": 100 * sum(row["predicted_style"] == "uncertain" for row in rows) / len(rows)
        if rows else None,
        "response_time_total_seconds": sum(row["response_time_seconds"] for row in rows) if rows else None,
        "response_time_mean_seconds": statistics.mean(row["response_time_seconds"] for row in rows)
        if rows else None,
    }


def record_key(row):
    return row["evaluator_id"], row["speaker_id"], row["target_style"]


def difference(base, comparison):
    if base is None or comparison is None:
        return None
    return comparison - base


def aggregate(rows):
    groups = {(model, style): [
        row for row in rows if row["model"] == model
        and (style == "all" or row["target_style"] == style)
    ] for model, style in itertools.product(MODELS, SCOPES)}
    stats = {key: describe(group) for key, group in groups.items()}
    summary = [
        {"model": model, "target_style": style, **values,
         "expected_n": 20 if style == "all" else 10}
        for (model, style), values in stats.items()
    ]
    comparisons = []
    for (name, base, comparison), style in itertools.product(PAIRS, SCOPES):
        left = {record_key(row): row for row in groups[base, style]}
        right = {record_key(row): row for row in groups[comparison, style]}
        pairs = sorted(left.keys() & right.keys())
        mos = [right[key]["naturalness_score"] - left[key]["naturalness_score"] for key in pairs]
        acc = [right[key]["style_correct"] - left[key]["style_correct"] for key in pairs]
        first, second = stats[base, style], stats[comparison, style]
        comparisons.append({
            "comparison": name, "baseline_model": base, "comparison_model": comparison,
            "target_style": style, "baseline_n": first["n"], "comparison_n": second["n"],
            "mos_difference": difference(first["mos_mean"], second["mos_mean"]),
            "accuracy_difference_pp": difference(first["accuracy_percent"], second["accuracy_percent"]),
            "paired_n": len(pairs), "paired_mos_difference": statistics.mean(mos) if pairs else None,
            "paired_accuracy_difference_pp": 100 * statistics.mean(acc) if pairs else None,
        })
    matrices = []
    for model in ("all", *MODELS):
        selected = rows if model == "all" else groups[model, "all"]
        for style in STYLES:
            counts = Counter(row["predicted_style"] for row in selected if row["target_style"] == style)
            matrices.append({
                "model": model, "target_style": style,
                **{predicted: counts[predicted] for predicted in PREDICTIONS},
                "n": counts.total(),
            })
    return summary, comparisons, matrices


def display(value):
    return f"{value:.6f}".rstrip("0").rstrip(".") if isinstance(value, float) else value


def report(rows, evaluators, speakers, samples, input_count, file_count, diagnostics, summary,
           comparisons, matrices):
    valid_count = len(rows)
    expected = EXPECTED_EVALUATORS * TRIALS
    missing_seen = sum(
        TRIALS - sum(row["evaluator_id"] == evaluator for row in rows) for evaluator in evaluators
    )
    unseen_slots = max(0, EXPECTED_EVALUATORS - len(evaluators)) * TRIALS
    lines = [
        "음성 품질 평가 결과",
        f"응답 파일 {file_count}개 / 실제 평가자 ID {len(evaluators)}명 / 계획 {EXPECTED_EVALUATORS}명",
        f"읽은 응답 행 {input_count}개 / 유효 응답 {valid_count}개 / 계획 {expected}개",
        f"기록된 행 중 집계 제외 {input_count - valid_count}개",
        f"확인된 평가자의 누락 응답 {missing_seen}개",
        f"추가 모집 인원에 해당하는 응답 부족 {unseen_slots}개",
        f"누락 합계 {missing_seen + unseen_slots}개 (확인된 평가자의 누락 + 미참여 인원 분)",
        f"계획 응답 수 대비 차이 {valid_count - expected:+d}개 (유효 − 계획)",
        "표준편차는 표본 표준편차이며, 유효 응답이 2개 미만이면 비워 둡니다.",
        "uncertain은 정확도에서 오답으로 포함됩니다.",
        "", "평가자별 응답 수 및 소요 시간",
    ]
    if len(evaluators) != EXPECTED_EVALUATORS:
        diagnostics.append(f"경고 평가자 ID {len(evaluators)}명 (계획 {EXPECTED_EVALUATORS}명)")
    for evaluator in evaluators:
        group = sorted((row for row in rows if row["evaluator_id"] == evaluator),
                       key=lambda row: row["presentation_order"])
        absent_orders = sorted(set(range(1, TRIALS + 1)) - {row["presentation_order"] for row in group})
        absent_files = sorted(samples.keys() - {row["audio_filename"] for row in group})
        if absent_orders:
            diagnostics.append(f"경고 {evaluator!r}: 유효 응답 {len(group)}/{TRIALS}, "
                               f"누락 순번 {absent_orders}, 누락 음성 {', '.join(absent_files)}")
        total = sum(row["response_time_seconds"] for row in group)
        lines.append(f"- {evaluator!r}: {len(group)}/{TRIALS}개, 유효 음성별 응답 시간 합계 {total:.3f}초")
        for earlier, later in itertools.pairwise(group):
            if later["timestamp"] < earlier["timestamp"]:
                diagnostics.append(f"경고 {evaluator!r}: 응답 {earlier['presentation_order']} → "
                                   f"{later['presentation_order']}의 확정 시각이 역순입니다.")
        for row in group:
            if row["response_time_seconds"] + 0.05 < row["audio_duration_seconds"]:
                diagnostics.append(f"경고 {evaluator!r}: 응답 {row['presentation_order']}의 소요 시간이 "
                                   "음성 길이보다 짧습니다. 시간 값은 집계에 포함했습니다.")
    total = sum(row["response_time_seconds"] for row in rows)
    lines += [f"유효 응답 시간 합계 {total:.3f}초 (음성 화면 진입부터 저장까지의 시간 합산)",
              "", "화자별 응답 수"]
    lines.extend(f"- {speaker}: {sum(row['speaker_id'] == speaker for row in rows)}개"
                 for speaker in speakers)
    lines += ["", "모델 및 발화 스타일별 집계"]
    for item in summary:
        metrics = " / ".join(
            f"{key}={display(item[key]) if item[key] is not None else 'NA'}"
            for key in ("mos_mean", "mos_sd", "accuracy_percent", "uncertain_percent")
        )
        lines.append(f"- {item['model']} / {item['target_style']} (n={item['n']}/{item['expected_n']}): {metrics}")
    lines += ["", "조건 비교 (비교 대상 − 기준; 정확도 차이 pp)"]
    for item in comparisons:
        metrics = " / ".join(
            f"{key}={display(item[key]) if item[key] is not None else 'NA'}"
            for key in ("mos_difference", "accuracy_difference_pp",
                        "paired_mos_difference", "paired_accuracy_difference_pp")
        )
        lines.append(f"- {item['baseline_model']} → {item['comparison_model']} / {item['target_style']} "
                     f"(기준 n={item['baseline_n']}, 비교 n={item['comparison_n']}, "
                     f"paired n={item['paired_n']}): {metrics}")
    lines += ["", "전체 혼동 행렬 (응답 regular / whisper / uncertain)"]
    for item in matrices:
        if item["model"] == "all":
            lines.append(f"- {item['target_style']} (n={item['n']}): "
                         + " / ".join(str(item[column]) for column in PREDICTIONS))
    lines += ["", "검증 결과", *(diagnostics or ["검증 오류나 경고가 없습니다."])]
    return "\n".join(lines) + "\n"


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: display(value) for key, value in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "manifest.json")
    parser.add_argument("--key-dir", type=Path, default=ROOT / ".mos-private")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    destination = args.output_dir or args.results_dir
    diagnostics = []
    try:
        samples, speakers = load_samples(args.manifest)
        source_dataset_id = json.loads(args.manifest.read_text(encoding="utf-8-sig")).get("dataset_id")
        raw, files = read_csvs(args.results_dir, diagnostics, samples, args.key_dir, source_dataset_id)
        rows, evaluators = valid_responses(raw, samples, diagnostics)
        summary, comparisons, matrices = aggregate(rows)
        message = report(rows, evaluators, speakers, samples, len(raw), files, diagnostics,
                         summary, comparisons, matrices)
        destination.mkdir(parents=True, exist_ok=True)
        write_csv(destination / "mos_summary.csv", summary)
        write_csv(destination / "mos_comparisons.csv", comparisons)
        write_csv(destination / "style_confusion_matrix.csv", matrices)
        (destination / "evaluation_report.txt").write_text(message, encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1
    for diagnostic in diagnostics:
        print(diagnostic, file=sys.stderr)
    print(f"분석 파일 저장: {destination} (평가자 ID {len(evaluators)}명, 유효 응답 {len(rows)}개)")
    return int(any(item.startswith("오류") for item in diagnostics))


if __name__ == "__main__":
    raise SystemExit(main())
