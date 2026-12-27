"""Validate existing PCM WAVs and build the static evaluation manifest."""

import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
from urllib.parse import quote
import wave

ROOT = Path(__file__).resolve().parent
KIND = "tts-mos-evaluation-v1"
MODELS = ("baseline", "baseline_enhanced", "gradient", "gradient_enhanced")
STYLES = ("regular", "whisper")
NAME = re.compile(
    rf"(?P<speaker>.+)_(?P<model>{'|'.join(MODELS)})_(?P<style>{'|'.join(STYLES)})\.wav"
)


def condition(model):
    enhanced = model.endswith("_enhanced")
    return model.removesuffix("_enhanced"), int(enhanced)


def local_path(path):
    return path.resolve(strict=True).relative_to(ROOT).as_posix()


def wav_info(path):
    relative = local_path(path)
    with path.open("rb") as stream:
        header = stream.read(12)
        if len(header) != 12 or header[:4] != b"RIFF" or header[8:] != b"WAVE":
            raise ValueError("RIFF/WAVE 헤더가 올바르지 않습니다")
        limit = struct.unpack_from("<I", header, 4)[0] + 8
        if limit > path.stat().st_size:
            raise ValueError("RIFF 데이터가 헤더에 표시된 길이보다 짧습니다")
        audio_format = None
        data_size = None
        while stream.tell() < limit:
            chunk = stream.read(8)
            if len(chunk) != 8:
                raise ValueError("WAV 청크 헤더가 잘렸습니다")
            tag, size = struct.unpack("<4sI", chunk)
            end = stream.tell() + size + size % 2
            if end > limit:
                raise ValueError("WAV 청크가 RIFF 범위를 벗어납니다")
            if tag == b"fmt ":
                if size < 16 or audio_format is not None:
                    raise ValueError("WAV 형식 청크가 올바르지 않습니다")
                audio_format = struct.unpack("<HHIIHH", stream.read(16))
            elif tag == b"data":
                if data_size is not None:
                    raise ValueError("WAV 데이터 청크가 중복됩니다")
                data_size = size
            stream.seek(end)
    if audio_format is None or not data_size:
        raise ValueError("WAV 형식 또는 재생 데이터가 없습니다")
    if audio_format[0] == 3:
        _, channels, rate, byte_rate, alignment, bits = audio_format
        if (not channels or not rate or bits != 32 or alignment != channels * 4
                or byte_rate != rate * alignment or data_size % alignment):
            raise ValueError("32-bit IEEE float WAV 형식이 올바르지 않습니다")
        duration = data_size / alignment / rate
    else:
        duration = pcm_duration(path, data_size)
    return {
        "path": quote(relative, safe="/"),
        "audio_duration_seconds": duration,
        "sha256": file_hash(path),
    }


def pcm_duration(path, data_size):
    with wave.open(str(path), "rb") as wav:
        frames = wav.getnframes()
        if frames < 1 or wav.getframerate() < 1:
            raise ValueError("WAV에 재생할 프레임이 없습니다")
        frame_bytes = wav.getnchannels() * wav.getsampwidth()
        if frames * frame_bytes != data_size:
            raise ValueError("WAV 데이터가 프레임 크기와 일치하지 않습니다")
        for offset in range(0, frames, 65536):
            size = min(65536, frames - offset)
            if len(wav.readframes(size)) != size * frame_bytes:
                raise ValueError("WAV 데이터가 헤더에 표시된 길이보다 짧습니다")
        return frames / wav.getframerate()


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_sources(audio_dirs, filenames, errors):
    directories = {ROOT}
    for folder in audio_dirs:
        directories.update(parent for parent in (folder, *folder.parents)
                           if parent == ROOT or ROOT in parent.parents)
    sources = sorted({directory / "manifest.csv" for directory in directories
                      if (directory / "manifest.csv").is_file()})
    rows = {}
    required = {
        "audio_filename", "speaker_id", "model", "training_loss", "mode",
        "target_style", "text", "checkpoint", "alpha", "kernel", "beta",
    }
    for source in sources:
        try:
            with source.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream, strict=True)
                if not required.issubset(reader.fieldnames or ()):
                    errors.append(f"{source.relative_to(ROOT)}: 필요한 합성 메타데이터 열 누락")
                    continue
                for row in reader:
                    name = row["audio_filename"]
                    if name not in filenames:
                        continue
                    if name in rows:
                        errors.append(f"{source.relative_to(ROOT)}: 합성 manifest 행 중복: {name}")
                    rows[name] = row
        except (OSError, UnicodeError, csv.Error) as exc:
            errors.append(f"{source.relative_to(ROOT)}: {exc}")
    return sources, rows


def verify_metadata(samples, sources, rows, errors):
    sentences = {}
    if not sources:
        print("경고: 합성 manifest.csv가 없어 문장·checkpoint·enhancement 설정은 미검증입니다.")
        return
    for sample in samples:
        name = sample["audio_filename"]
        row = rows.get(name)
        if row is None:
            errors.append(f"{name}: 합성 manifest에서 메타데이터를 찾지 못했습니다")
            continue
        speaker = sample["speaker_id"]
        enhanced = sample["enhancement_applied"]
        expected = {
            "speaker_id": speaker, "model": sample["model"],
            "training_loss": sample["training_loss"], "target_style": sample["target_style"],
            "mode": "enhanced" if enhanced else "original",
        }
        for field, value in expected.items():
            if row[field] != value:
                errors.append(f"{name}: {field}={row[field]!r}, 기대값 {value!r}")
        alpha, kernel, beta = (15, 5, 1.2) if enhanced else (1, 1, 1)
        for field, value in zip(("checkpoint", "alpha", "kernel", "beta"),
                                (30000, alpha, kernel, beta)):
            try:
                actual = float(row[field])
            except (TypeError, ValueError):
                actual = None
            if actual != value:
                errors.append(f"{name}: {field}={row[field]!r}, 기대값 {value}")
        sentence = (row["text"] or "").strip()
        if not sentence:
            errors.append(f"{name}: 문장 누락")
        elif sentences.setdefault(speaker, sentence) != sentence:
            errors.append(f"{name}: 화자 {speaker}의 조건 간 문장이 다릅니다")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speakers", nargs=2, metavar=("ID1", "ID2"))
    parser.add_argument("--reference-regular", type=Path)
    parser.add_argument("--reference-whisper", type=Path)
    args = parser.parse_args()
    output = ROOT / "manifest.json"
    previous = {}
    if output.exists():
        try:
            previous = json.loads(output.read_text(encoding="utf-8-sig"))
            if not isinstance(previous, dict) or previous.get("kind") != KIND:
                raise ValueError("이 도구에서 생성한 평가 manifest가 아닙니다")
        except (ValueError, OSError) as exc:
            parser.error(f"기존 manifest.json 보존: {exc}")

    audio_dirs = sorted({path.resolve() for path in ROOT.rglob("audio") if path.is_dir()})
    files = sorted({path for folder in audio_dirs for path in folder.rglob("*")
                    if path.is_file() and path.suffix.lower() == ".wav"})
    combinations = {}
    errors = []
    selected = args.speakers or previous.get("speakers")
    if selected and (len(selected) != 2 or len(set(selected)) != 2):
        parser.error("서로 다른 화자 ID 두 개를 지정하세요.")
    available = set()
    for path in files:
        match = NAME.fullmatch(path.name)
        if not match:
            errors.append(f"평가 WAV 파일명 형식 오류: {path}")
            continue
        speaker, model, style = match.groups()
        available.add(speaker)
        if selected and speaker not in selected:
            continue
        combinations.setdefault((speaker, model, style), []).append(path)
    speakers = sorted(selected or available)
    print(f"합성 WAV 탐색: {len(files)}개 / 전체 화자: {', '.join(sorted(available)) or '없음'}")
    print(f"평가 선택: {', '.join(speakers) or '없음'}")
    if len(speakers) != 2:
        errors.append(f"평가 화자 {len(speakers)}명. 정확히 2명이 필요합니다. --speakers로 지정하세요.")
    count = sum(map(len, combinations.values()))
    if count != 16:
        errors.append(f"선택한 평가 WAV {count}개. 정확히 16개가 필요합니다.")
    samples = []
    for speaker, model, style in itertools.product(speakers, MODELS, STYLES):
        paths = combinations.get((speaker, model, style), [])
        if len(paths) != 1:
            detail = ", ".join(str(path.relative_to(ROOT)) for path in paths)
            errors.append(f"{speaker}/{model}/{style}: {'중복 ' + detail if paths else '누락'}")
            continue
        path = paths[0]
        try:
            info = wav_info(path)
        except (OSError, ValueError, EOFError, wave.Error) as exc:
            errors.append(f"{path}: {exc}")
            continue
        training_loss, enhanced = condition(model)
        samples.append({
            "audio_filename": path.name, "speaker_id": speaker, "model": model,
            "training_loss": training_loss, "enhancement_applied": enhanced,
            "target_style": style, **info,
        })

    sources, rows = read_sources(audio_dirs, {sample["audio_filename"] for sample in samples}, errors)
    verify_metadata(samples, sources, rows, errors)

    references = {}
    reference_files = {}
    reference_dirs = [ROOT / "reference", *sorted(
        path for path in ROOT.rglob("reference") if path.is_dir() and path != ROOT / "reference"
    )]
    for style, override in zip(STYLES, (args.reference_regular, args.reference_whisper)):
        saved = previous.get("reference_files", {}).get(style)
        if override or saved:
            paths = [ROOT / (override or saved)]
        else:
            paths = [folder / f"gt_{style}.wav" for folder in reference_dirs
                     if (folder / f"gt_{style}.wav").is_file()]
        if len(paths) != 1:
            errors.append(f"GT {style}: {'기본 파일이 여러 개입니다' if paths else '참고 음성이 없습니다'}. "
                          f"실제 사람 WAV를 --reference-{style}로 지정하세요.")
            continue
        path = paths[0]
        try:
            reference_files[style] = local_path(path)
            references[style] = wav_info(path)
        except (OSError, ValueError, EOFError, wave.Error) as exc:
            errors.append(f"GT {style} ({path}): {exc}")

    if len(references) == 2 and references["regular"]["sha256"] == references["whisper"]["sha256"]:
        errors.append("GT regular와 whisper의 WAV 내용이 동일합니다.")
    for style, info in references.items():
        if any(info["sha256"] == sample["sha256"] for sample in samples):
            errors.append(f"GT {style}의 WAV 내용이 합성 평가 음성과 동일합니다.")
        if any(ROOT / reference_files[style] == path.resolve() for path in files):
            errors.append(f"GT {style}가 합성 audio/ 폴더 안의 WAV를 가리킵니다.")
    if errors:
        for error in errors:
            print(f"오류: {error}", file=sys.stderr)
        print("manifest.json 생성을 중단했습니다.", file=sys.stderr)
        return 1

    data = {
        "kind": KIND, "speakers": speakers, "reference_files": reference_files,
        "metadata_verified": bool(sources),
        "metadata_sources": [path.relative_to(ROOT).as_posix() for path in sources],
        "references": references, "samples": samples,
    }
    canonical = json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf-8")
    data["dataset_id"] = hashlib.sha256(canonical).hexdigest()
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=ROOT, suffix=".tmp", delete=False
    ) as stream:
        temp = Path(stream.name)
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    try:
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)
    print(f"manifest.json 생성: 화자 {len(speakers)}명, 평가 WAV {len(samples)}개, GT WAV {len(references)}개")
    if sources:
        print("합성 manifest 대조 완료: 화자별 문장, checkpoint 30000, loss 및 enhancement 설정.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

