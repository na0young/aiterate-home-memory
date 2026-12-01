# 픽셀 없는 홈 메모리

홈캠 영상을 노트북에서 텍스트 기록으로 바꿔 두고, "오늘 아침에 엄마 약 드셨어?" 같은 질문에 근거 기록과 함께 답하는 로컬 시스템. 영상은 밖으로 보내지 않고, 기록에서 근거를 찾지 못하면 "확인 불가"라고 답함.

## 동작 방식

기록 단계 (영상이 들어올 때 한 번)

1. OpenCV로 1초마다 프레임을 뽑음 (긴 변 1280px)
2. 로컬 VLM(Gemma 4 E4B, Ollama)이 프레임마다 행동, 물건, 한 문장 설명을 JSON으로 냄
3. 같은 행동이 이어지면 하나의 이벤트로 묶고, 3초 이하로 끼어든 구간은 앞뒤 행동에 흡수함
4. 이벤트에 시각과 방을 붙여 KURE-v1 임베딩과 함께 저장함

질의응답 단계 (질문이 올 때마다)

1. "오늘 아침", "3시쯤" 같은 표현을 규칙으로 시간 범위로 바꿈
2. 그 범위 안의 기록에서 질문과 비슷한 5개를 찾음
3. 로컬 Gemma가 답하고, 답에 쓴 기록(시각, 장소, 내용)을 함께 돌려줌

## 폴더 구조

```
ingest/      영상 → 프레임 기록 → 이벤트 (pipeline.py, vlm.py, config.py)
retrieval/   시간 표현 해석, 검색 (search.py)
server/      질문 API (server.py), 웹 데모 (static/index.html)
eval/        평가 스크립트
data/        시나리오, 개발용 질문과 정답 이벤트 (영상은 없음)
scripts/     환경 점검 (check_env.py)
results/     평가 결과 일부
```

## 준비

Python 3.11 이상, Ollama가 돌아가는 GPU 환경이 필요함.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS, Linux: source .venv/bin/activate
pip install -r requirements.txt
```

[Ollama](https://ollama.com)를 설치한 뒤 모델을 받음.

```bash
ollama pull gemma4:e4b
```

`.env.example`을 복사해 `.env`를 만듦. `GEMINI_API_KEY`는 baseline 평가에만 필요함. 키가 들어 있으면 질문 서버도 Gemini로 답하기 때문에, 로컬로만 돌릴 때는 비워 둘 것.

환경 점검:

```bash
python -m scripts.check_env
```

## 데이터

촬영 영상은 개인정보 때문에 저장소에 올리지 않음. 팀 공유 드라이브에서 받아 `data/videos/`에 넣음. 파일 이름은 `data/scenario.csv`의 `video_id`와 같아야 함 (예: `p1_03_living.MOV`).

저장소에는 개발용 질문(`data/qa_p1.csv`, `data/qa_p2p4.csv`)과 개발용 정답 이벤트(`data/gold_dev.jsonl`)만 있음. 평가용(p3) 질문과 정답은 공개하지 않음.

## 실행

명령은 모두 저장소 맨 위 폴더에서 실행함.

### 1. 영상을 이벤트로 바꾸기

```bash
python -m ingest.pipeline --run final
```

결과는 `data/outputs/final/events.jsonl`에 저장됨. 영상 경로를 주지 않으면 `data/videos/`의 영상을 모두 처리하고, 평가용 영상(p3)은 건너뜀. 프레임 기록이 이미 있으면 `--merge-only`로 VLM 없이 이벤트만 다시 만들 수 있음.

### 2. 질문 서버와 웹 데모

PowerShell:

```powershell
$env:EVENTS="data/outputs/final/events.jsonl"
python -m uvicorn server.server:app
```

macOS, Linux:

```bash
EVENTS=data/outputs/final/events.jsonl python -m uvicorn server.server:app
```

- 웹 데모: http://127.0.0.1:8000
- API 문서: http://127.0.0.1:8000/docs 에서 `POST /ask`

```json
{"question": "오늘 아침에 엄마 약 드셨어?", "now": "2026-10-27 12:30"}
```

응답에는 답, 근거 기록 번호, 해석한 시간 범위, 검색된 기록 5개, 응답 시간이 들어 있음.

서버 설정은 환경 변수로 바꿈.

| 변수 | 기본값 | 설명 |
|---|---|---|
| `EVENTS` | `data/gold_dev.jsonl` | 답할 때 쓸 이벤트 파일 |
| `TIME_FILTER` | `on` | `off`면 시간 범위 없이 검색 (비교 실험용) |
| `ANSWERABLE` | `off` | `on`이면 검색 단계에서 답없음 판정 |
| `EMB` | `kure` | 검색 임베딩 |
| `LLM_MODEL` | `gemma4:e4b` | 답변 모델 |

### 3. 평가

서버를 켠 상태에서 종단 평가를 돌림. 질문별 결과는 `results/e2e_<태그>.csv`, 한 줄 요약은 `results/e2e_summary.csv`에 쌓임.

```bash
python eval/eval_e2e.py --tag final
```

baseline(클라우드 VLM)은 `.env`에 Gemini 키가 있어야 함. 비교 스크립트는 API를 다시 부르지 않음.

```bash
python eval/eval_baseline.py --qa data/qa_p1.csv data/qa_p2p4.csv --tag dev
python eval/compare_baseline.py --baseline results/baseline_dev.csv --ours results/e2e_final.csv --events data/outputs/final/events.jsonl
```

그 밖의 평가:

```bash
python eval/eval_events.py --run final        # 이벤트 인식만
python eval/eval_external_charades.py         # 공개 데이터 Charades
python eval/eval_external_etri.py             # 공개 데이터 ETRI-Activity3D 샘플
```

공개 데이터는 각 사이트에서 받아 Charades는 `data/external/charades/`, ETRI 샘플은 `data/external/etri/`에 압축을 풂.

## 결과

최종 VLM 이벤트, 개발용 질문 90개와 평가용 질문 30개 기준. 검색 단계의 신뢰도 필터는 끈 설정(`MIN_CONFIDENCE = 0`).

| | baseline (gemini-3.8-flash) | 이 시스템 |
|---|---|---|
| 정확도, 개발용 | 90.0% | 70.0% (정답 이벤트로는 100.0%) |
| 정확도, 평가용 | 93.3% | 73.3% |
| 외부 전송 (질문당) | 2.35~2.77MB | 0 |

기록이 정확하면 영상을 보내지 않고도 baseline보다 정확했지만, 실제 VLM 기록으로는 정확도 목표(baseline 대비 90%)에 못 미침. 차이는 대부분 영상 인식 단계에서 생김. 자세한 내용은 최종 보고서 참고.
