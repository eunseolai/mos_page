"""Create anonymized GitHub Pages assets from the local evaluation manifest."""

import json
import re
import struct
from urllib.parse import unquote
from uuid import uuid4

from analyze_results import load_samples
from generate_manifest import ROOT, STYLES, file_hash

PUBLIC_KIND = "tts-mos-public-v1"
CLIP_ID = re.compile(r"clip_[0-9a-f]{32}")


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def checked_wav(record):
    source = (ROOT / unquote(record["path"])).resolve(strict=True)
    source.relative_to(ROOT)
    if file_hash(source) != record["sha256"]:
        raise ValueError(f"WAV 해시가 로컬 manifest와 다릅니다: {source.name}")
    data = source.read_bytes()
    if (data[:4] != b"RIFF" or data[8:12] != b"WAVE"
            or struct.unpack_from("<I", data, 4)[0] + 8 != len(data)):
        raise ValueError(f"공개용 WAV의 RIFF 헤더가 올바르지 않습니다: {source.name}")
    position = 12
    while position < len(data):
        tag, size = struct.unpack_from("<4sI", data, position)
        if tag not in {b"fmt ", b"fact", b"data", b"JUNK", b"PAD "}:
            raise ValueError(f"공개 전에 WAV의 추가 메타데이터를 검토해 주세요: {source.name}, {tag!r}")
        if tag in {b"JUNK", b"PAD "} and any(data[position + 8:position + 8 + size]):
            raise ValueError(f"공개 전에 WAV의 패딩 데이터를 검토해 주세요: {source.name}")
        position += 8 + size + size % 2
    if position != len(data):
        raise ValueError(f"공개용 WAV의 청크 크기가 올바르지 않습니다: {source.name}")
    return data


def main():
    local_manifest = ROOT / "manifest.json"
    source = json.loads(local_manifest.read_text(encoding="utf-8-sig"))
    samples, _ = load_samples(local_manifest)
    if len(source["references"]) != len(STYLES):
        raise ValueError("로컬 manifest에 참고 음성 두 개가 필요합니다.")

    public_path = ROOT / "evaluation.json"
    key_dir = ROOT / ".mos-private"
    key_dir.mkdir(exist_ok=True)
    if public_path.exists():
        previous = json.loads(public_path.read_text(encoding="utf-8"))
        dataset_id = previous["dataset_id"]
        if not re.fullmatch(r"[0-9a-f]{32}", dataset_id):
            raise ValueError("기존 공개 데이터셋 ID가 올바르지 않습니다.")
        key_path = key_dir / f"{dataset_id}.json"
        key = json.loads(key_path.read_text(encoding="utf-8"))
        if key["source_dataset_id"] != source["dataset_id"]:
            raise ValueError("로컬 데이터셋이 기존 공개본과 다릅니다. 새 평가를 시작하기 전에 공개본을 보관하세요.")
    else:
        cached = []
        for path in key_dir.glob("*.json"):
            local_key = json.loads(path.read_text(encoding="utf-8"))
            if local_key.get("source_dataset_id") == source["dataset_id"]:
                cached.append((path.stem, local_key))
        if len(cached) > 1:
            raise ValueError("같은 로컬 데이터셋의 정답표가 여러 개 있습니다.")
        if cached:
            dataset_id, key = cached[0]
        else:
            dataset_id = uuid4().hex
            key = {
                "source_dataset_id": source["dataset_id"],
                "clips": {f"clip_{uuid4().hex}": name for name in samples},
            }
        key_path = key_dir / f"{dataset_id}.json"
    mapping = key["clips"]
    if (not re.fullmatch(r"[0-9a-f]{32}", dataset_id)
            or not all(CLIP_ID.fullmatch(clip_id) for clip_id in mapping)
            or sorted(mapping.values()) != sorted(samples)):
        raise ValueError("로컬 정답표의 익명 ID와 원본 음성이 일치하지 않습니다.")

    public = {"kind": PUBLIC_KIND, "dataset_id": dataset_id, "references": {}, "samples": []}
    audio_files = {}
    for clip_id, original in sorted(mapping.items()):
        record = samples[original]
        path = f"clips/{clip_id}.wav"
        audio_files[path] = checked_wav(record)
        public["samples"].append({
            "clip_id": clip_id, "path": path,
            "audio_duration_seconds": record["audio_duration_seconds"],
        })
    for style in STYLES:
        record = source["references"][style]
        path = f"clips/reference-{style}.wav"
        audio_files[path] = checked_wav(record)
        public["references"][style] = {"path": path, "audio_duration_seconds": record["audio_duration_seconds"]}

    clips = ROOT / "clips"
    clips.mkdir(exist_ok=True)
    if any(path.relative_to(ROOT).as_posix() not in audio_files for path in clips.iterdir()):
        raise ValueError("clips/에 이번 공개본과 관계없는 파일이 있습니다.")
    # Save the mapping before making its public IDs available.
    write_json(key_path, key)
    for path, data in audio_files.items():
        destination = ROOT / path
        if not destination.exists() or destination.read_bytes() != data:
            temporary = destination.with_suffix(".tmp")
            temporary.write_bytes(data)
            temporary.replace(destination)
    write_json(public_path, public)
    print("공개용 evaluation.json, 익명 평가 WAV 16개, 참고 WAV 2개 준비 완료.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, struct.error) as error:
        raise SystemExit(f"오류: {error}") from error
