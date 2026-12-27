# 조건부 TTS 음성 품질 평가

FastSpeech2 기반 Regular/Whisper TTS에서 Gradient loss와 추론 단계 Mel spectrogram enhancement가 음성의 자연스러움과 발화 스타일 전달에 미치는 영향을 확인하는 탐색적 평가입니다. 평가 음성은 화자 2명 × 모델 조건 4개 × 발화 스타일 2개의 16개입니다. 각 화자는 모든 조건에서 같은 영어 문장 한 개를 사용합니다. 평가자 5명이 모두 완료하면 80개 응답이 수집됩니다.

| 조건 | Training loss | Enhancement | Alpha | Kernel | Beta |
| --- | --- | --- | ---: | ---: | ---: |
| `baseline` | Original loss | 미적용 | 1 | 1 | 1 |
| `baseline_enhanced` | Original loss | 적용 | 15 | 5 | 1.2 |
| `gradient` | Gradient loss | 미적용 | 1 | 1 | 1 |
| `gradient_enhanced` | Gradient loss | 적용 | 15 | 5 | 1.2 |

각 학습 손실에 대해 동일한 30,000 step 체크포인트를 사용합니다. Enhancement는 추론 단계의 Mel spectrogram 후처리입니다.

## 음성 파일 및 manifest

- 연구용 합성 WAV의 파일명은 `{speaker_id}_{model}_{style}.wav`입니다. 작업 폴더 아래의 `audio/` 폴더와 그 하위 폴더에서 재귀적으로 탐색합니다.
- 실제 사람이 발화한 참고 WAV의 기본 경로는 `reference/gt_regular.wav`와 `reference/gt_whisper.wav`입니다. 하위 경로의 `reference/` 폴더도 탐색합니다.
- 생성기는 브라우저에서 재생할 WAV의 경로, 길이와 파일 해시를 기록합니다. `audio/` 및 상위 폴더의 기존 합성 `manifest.csv`를 파일명으로 연결하고, 화자별 문장과 체크포인트, 학습 손실, 스타일 및 enhancement 설정을 대조합니다. 합성 당시의 절대 경로는 기록용입니다. 실제 재생에는 현재 파일의 상대 경로를 사용합니다. 합성 manifest가 없으면 문장과 합성 조건의 미검증 상태를 기록합니다.

Python 3.12 이상을 권장합니다. 프로젝트 루트에서 다음 명령을 실행하면 마지막으로 생성한 평가 manifest의 화자 및 GT 경로를 사용해 다시 검증하고 생성합니다.

```sh
python generate_manifest.py
```

처음 생성하거나 화자 또는 GT 경로를 지정할 때는 아래 명령의 예시 ID와 참고 음성 경로를 실제 값으로 바꿉니다.

```sh
python generate_manifest.py --speakers SPEAKER_1 SPEAKER_2 --reference-regular reference/gt_regular.wav --reference-whisper reference/gt_whisper.wav
```

누락, 중복, 읽기 실패 또는 합성 메타데이터 충돌이 있으면 오류를 출력하고 생성을 중단합니다. 실패 시 기존 manifest가 있으면 직전 버전이 남으므로 게시 전에 성공 메시지를 확인하세요.

## 실행 및 게시

검증한 로컬 `manifest.json`으로 익명 공개본을 생성합니다.

```sh
python prepare_public_evaluation.py
python -m http.server 8000 --bind 127.0.0.1
```

생성기는 무작위 음성 ID를 부여하고 `evaluation.json`과 `clips/`에 공개본을 만듭니다. 음성 데이터는 바이트 단위로 복사하며 추가 WAV 메타데이터가 발견되면 생성을 중단합니다. 같은 음성 세트와 로컬 정답표를 사용하면 기존 공개 ID를 재사용합니다. 평가 중 재개를 지원하려면 공개 ID와 주소를 유지하세요. [로컬 평가 페이지](http://127.0.0.1:8000/)

GitHub Pages에 필요한 파일은 `index.html`, `style.css`, `app.js`, `evaluation.json`, `clips/`입니다. 음원의 공개 재배포 권한을 확인한 뒤 이 파일들을 게시 브랜치에서 같은 상대 경로로 제공하세요. `manifest.json`, `.mos-private/`, 원본 WAV 및 응답 CSV는 연구자 PC에서 관리합니다. `.gitignore`가 이 로컬 자료를 공개본에서 제외합니다.

## 평가 진행 및 재개

1. 각 평가자에게 실명과 무관한 고유 ID를 부여합니다. 예를 들어 `E01`부터 `E05`까지 사용할 수 있습니다. 동일 ID를 여러 평가자에게 부여하지 않습니다.
2. 평가자는 ID를 입력하고 실제 사람의 Regular 및 Whisper 참고 음성 두 편을 처음부터 끝까지 듣습니다. 참고 음성의 점수는 수집하지 않습니다.
3. 한 화면에 익명으로 표시된 음성 한 편을 듣고 발화 스타일과 5점 자연스러움 MOS를 선택합니다. 재생 위치를 건너뛴 경우 처음부터 다시 듣습니다. 두 응답을 선택하고 전체 재생을 마치면 다음으로 이동할 수 있으며, 8편 뒤에는 원할 때 다음 평가를 시작할 수 있습니다.
4. 중간에 닫거나 새로고침한 뒤에는 같은 브라우저 프로필과 동일한 URL에서 같은 ID를 입력해 재개합니다. 이전 순서, 완료 응답 및 현재 문항의 응답 초안과 청취 상태가 유지됩니다. CSV의 문항 응답 시간은 최초 문항 진입부터 응답 확정까지이며, 해당 문항에서 재개했다면 접속 사이의 시간도 포함합니다.
5. 완료 화면에서 `mos_results_{evaluator_id}.csv`를 내려받습니다. **응답 파일 제출** 버튼이 표시되면 새 탭의 폼에서 CSV를 직접 첨부해 제출합니다. 다운로드만 제공되는 경우에는 파일을 연구자에게 전달합니다. 같은 ID로 완료 화면을 다시 열면 CSV를 다시 내려받을 수 있습니다.

## CSV 수집 및 결과 분석

파일 제출 버튼을 사용하려면 `index.html`의 `response-upload-url` 메타 태그에 응답자용 HTTPS 파일 업로드 폼 주소를 넣습니다. CSV 첨부 항목을 만든 뒤 평가자 계정으로 접근과 제출을 확인합니다. 버튼은 폼을 새 탭에서 열고, 파일 제출은 평가자가 폼에서 직접 수행합니다.

받은 CSV를 프로젝트의 `results/`에 모은 뒤 실행합니다.

```sh
python analyze_results.py
```

익명 CSV의 `dataset_id`와 `clip_id`는 `.mos-private/<dataset_id>.json`에서 원본 음성으로 연결됩니다. 분석기는 로컬 `manifest.json`에서 실험 조건을 읽고 스타일 정오답을 계산합니다. `--key-dir`과 `--manifest`로 해당 평가의 정답표 디렉터리와 원본 manifest를 지정할 수 있습니다. 이전 형식의 평가 CSV도 읽을 수 있습니다.

기본적으로 같은 폴더에 다음 파일을 저장합니다. 입력 폴더와 출력 폴더는 `--results-dir`, `--output-dir`로 지정할 수 있습니다.

| 파일 | 내용 |
| --- | --- |
| `mos_summary.csv` | 모델별 및 스타일별 MOS 평균과 표본 표준편차, 정확도, uncertain 비율, 응답 수 및 소요 시간 |
| `mos_comparisons.csv` | 네 가지 비교의 MOS 차이와 정확도 차이, 완전한 쌍의 평균 차이 및 사용된 쌍 수 |
| `style_confusion_matrix.csv` | 전체 및 모델별 혼동 행렬. 행은 실제 regular, whisper이며 열은 응답 regular, whisper, uncertain |
| `evaluation_report.txt` | 실제 및 계획 평가자 수, 누락과 유효 응답 수, 평가자별·화자별 응답 수, 소요 시간, 집계 및 검증 메시지 |

차이는 **비교 대상 − 기준**으로 계산하며, 정확도 차이 단위는 percentage point입니다. Paired comparison은 같은 평가자, 화자, 실제 발화 스타일에 속한 응답을 매칭합니다. `uncertain`은 정확도의 분모에 포함되는 오답이며 비율을 별도로 보고합니다. 계산에 필요한 응답이 부족하면 해당 통계 칸은 비워 둡니다.

완전히 동일한 응답이 중복 수집되면 첫 행을 집계에 사용하고 중복 위치를 보고합니다. 평가자 ID와 음성 또는 제시 순번이 겹치는 서로 다른 행은 충돌 행을 모두 제외합니다. 형식이나 manifest 대조 검증에 실패한 행의 위치와 이유를 표시합니다. 검증 오류가 있으면 명령 종료 코드는 1이며, 나머지 유효 행의 집계는 저장합니다. 평가자 5명 미만이나 누락 응답이 있어도 유효 행으로 기술통계를 계산합니다. 원본 응답 CSV는 보존됩니다.

## Blind test와 저장 범위

평가 화면은 음성을 `Audio 01` 등의 번호로 표시합니다. 공개 manifest와 다운로드 CSV는 익명 음성 ID를 사용합니다. 실험 조건과 채점 결과는 연구자 PC에서 분석할 때 연결합니다. 공개 URL을 아는 사람은 익명 음성 파일을 내려받을 수 있습니다.

평가자 ID와 manifest 버전별로 순서와 응답을 브라우저의 `localStorage`에 보관합니다. 브라우저의 사이트 데이터 삭제, 기기나 프로필 변경, 접속 출처 변경 및 manifest의 데이터셋 변경은 재개에 영향을 줍니다. 서버에 응답을 자동 전송하는 기능은 없습니다. 평가 결과는 소규모 탐색 실험의 기술통계로 해석합니다.
