# W10 모방학습: 주행 기록으로 정책 학습하기 (Raspbot V2)

사람이 조종해서 녹화한 **주행 기록(`lap_*.npz`)** 으로 주행 정책(CNN)을 학습하고, 로봇에서 돌릴 `.onnx` 모델로 내보내는 패키지입니다.
**로봇 없이 아무 컴퓨터에서나** 학습할 수 있습니다. **GPU(RTX 등) 없어도 됩니다** (모델이 작아서 실행 시간은 데이터 크기와 CPU에 따라 달라짐).

## 들어 있는 것

```text
raspbot/
├─ README.md
├─ requirements.txt
├─ notebooks/
│  ├─ W10_train.ipynb                     기본 학습 및 ONNX 내보내기
│  ├─ W10_compare_flip_kmeans.ipynb       좌우 반전·7색 전처리 비교
│  └─ W10_compare_hyperparameters.ipynb   하이퍼파라미터·입력 프레임 수 비교
├─ drive/
│  ├─ drive_policy_30fps.py              30fps 카메라 주행 스크립트
│  └─ drive_policy*.py                   기본·이전 버전·랩 종료 주행 스크립트
├─ model/                               배포용 ONNX와 같은 이름의 JSON
├─ analysis/                            실험 결과 JSON·분할 정보·그래프
├─ laps/                                로컬 수집 데이터
└─ raspbot/                             로컬 Python 가상환경
```

기본 데이터 경로는 `laps/lap_*.npz`이며, 현재 데이터는 30Hz로 기록된 32×32 RGB 프레임입니다.
`laps/middle/`만 사용하려면 설정 셀의 `DATA_DIRS`와 `VAL_DIRS`를 함께 변경합니다.
데이터·가상환경·학습 체크포인트·주행 기록·캐시는 `.gitignore`로 제외합니다.
`model/`의 ONNX·JSON과 `analysis/`의 결과·분할 정보·그래프·팔레트는 Git으로 관리합니다.
노트북은 저장소 루트 또는 notebooks/에서 실행하면 저장소 루트를 작업 폴더로 설정합니다.
주행 스크립트는 저장소 루트의 model/을 찾고 주행 기록을 runs/에 저장합니다.

## 1. 설치 (처음 한 번)

Python 3.10 이상이 필요합니다 (3.11, 3.12 에서 확인). `raspbot` 폴더 **안에서** 터미널을 엽니다
(Windows: 탐색기 주소창에 `powershell` 입력 후 Enter).

**Windows (PowerShell)**
```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```
`python` 이 없다고 나오면 `py -3.12 -m venv .venv` 처럼 `py` 로 만듭니다.

**Mac / Linux**
```
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

- Windows·Mac 에서는 CPU 판 torch 가 설치됩니다. 이 모델은 CPU 로 충분합니다.
- NVIDIA GPU 로 돌리고 싶으면 위 설치 **전에** GPU 판 torch 를 먼저 깝니다 (예: `.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128`, 드라이버에 맞는 명령은 pytorch.org 참고). 노트북이 GPU 를 자동으로 씁니다.

## 2. 학습

```
.venv\Scripts\python -m jupyter lab          (Mac/Linux: .venv/bin/python -m jupyter lab)
```
브라우저가 열리면 `notebooks/W10_train.ipynb` → 메뉴 **Run → Run All Cells**.
VS Code 로 열어도 됩니다 (오른쪽 위 커널 선택에서 이 폴더의 `.venv` 를 고르고 **Run All**).

셀 순서와 확인할 곳:

| 셀 | 하는 일 | 확인 |
|---|---|---|
| ① 설정 | 학습에 쓸 폴더·에폭 등 | 아래 3절 참고 |
| ② 불러오기 | `lap_*.npz` 읽기 | `불러온 바퀴 수` |
| ③ 유효성 검사 | 조작 실수로 잘못 녹화된 바퀴를 자동으로 뺌 (파일은 안 지움) | 표의 `제외` 줄과 이유 |
| ④ 전처리 | 출발 전·도착 후 정지, 오래 멈춘 구간, 같은 화면 프레임을 샘플에서 뺌 | |
| ⑤⑥ | 연속 5장 쌓기 → 바퀴 단위로 train / val 나누기 | |
| ⑦⑧ | LeNet-5 학습. val **균형 정확도**가 가장 좋은 에폭을 고름 | `Best Epoch` |
| ⑨ | 학습 곡선, 혼동행렬, 틀린 샘플 | |
| ⑩ | ONNX 내보내기 + onnxruntime 결과가 torch 와 같은지 검사 | `IR 10, opset 20`, `[저장] ...` |

기본 학습 노트북은 결과 파일 3개를 model/에 저장합니다.

| 파일 | 용도 |
|---|---|
| `w10_policy.onnx` | 로봇에서 돌릴 모델 |
| `w10_policy.json` | 주행 스크립트가 읽는 설정 (제어 주기, 카메라 각도, 바퀴 속도, 사용한 바퀴 목록 등). `.onnx` 와 **항상 같이** 다님 |
| `w10_policy.pt` | PyTorch 가중치 (다시 학습·분석용, 로봇엔 안 올려도 됨) |

**이전 7Hz 데이터 참고 결과** (75바퀴 → train 3613 / val 860 샘플)

| 환경 | 시간 (노트북 전체) | val 균형 정확도 |
|---|---|---|
| GPU 없는 새 환경 (CPU, Python 3.12, torch 2.9) | 약 1분 | 89.3% (27에폭) |
| 원래 PC (RTX GPU, torch 2.11) | - | 89.9% (18에폭) |

이 표는 이전 데이터에 대한 측정입니다. 현재 실험은 같은 분할의 다중 시드 결과로 비교합니다.

## 3. 설정 바꾸기 (① 설정 셀)

자주 쓰는 조합:

| 하고 싶은 것 | ① 에서 바꿀 값 |
|---|---|
| 기본 (이어서 주행 75바퀴) | 그대로 |
| 끊어치기 기록도 같이 학습 | `DATA_DIRS = ["laps_hz7", "laps_hz7_stopgo"]`<br>`STOPGO_DIRS = ["laps_hz7_stopgo"]`<br>`VAL_DIRS = ["laps_hz7"]` (그대로. 끊어치기는 검증에 넣지 않음) |
| 10Hz 기록으로 학습 | `DATA_DIRS = ["laps_hz10"]`, `VAL_DIRS = ["laps_hz10"]` |
| 새로 녹화한 기록 추가 | 4절대로 폴더를 만들고 `DATA_DIRS`, `VAL_DIRS` 에 그 폴더 이름 추가 |
| 결과 파일 이름 바꾸기 (덮어쓰기 방지) | `ONNX_PATH = f"{MODEL_DIR}/w10_policy_새이름.onnx"`, `CONFIG_PATH = f"{MODEL_DIR}/w10_policy_새이름.json"`, `TORCH_PATH = f"{MODEL_DIR}/w10_policy_새이름.pt"` — `.onnx` 와 `.json` 은 **같은 이름**으로 |
| 특정 바퀴 빼기 | `MANUAL_EXCLUDE = ["lap_011_tilt20_spd100_hz7.npz"]` |
| 에폭 수 | `EPOCHS = 40` (기본) |

주의:
- **수집 주기·카메라 각도·바퀴 속도가 같은 데이터를 사용하세요.** 노트북은 가장 많은 바퀴가 쓴 수집 설정(주기·카메라 각도·속도)을 기준으로 잡고, 설정이 다른 바퀴는 ③에서 자동으로 뺍니다. 로봇도 그 기준 설정으로 달리기 때문입니다.
- 정지 행동은 기본으로 학습하지 않습니다 (`DROP_STOP = True`). 자율주행 중 '정지'를 고르면 화면이 안 바뀌어 계속 서 있을 수 있어서입니다.
- 검증(`VAL_DIRS`)은 **이어서 주행한 바퀴로만** 해야 모델끼리 점수를 비교할 수 있습니다.

## 4. 새 주행 기록 가져오기 (로봇에서)

로봇에서 수집 노트북(`~/Week9/raspbot_data_collection.ipynb`)으로 녹화하면 로봇 `~/Week9/laps/` 에 바퀴마다 `lap_NNN_tilt20_spd100_hz7.npz` 가 쌓입니다.

1. 노트북(컴퓨터) Wi-Fi 를 로봇 핫스팟 `A_plus` 에 연결 (비밀번호 `12345678`, "인터넷 없음" 은 정상)
2. 이 패키지 폴더에서 (로봇 비밀번호 `yahboom`):
   ```
   scp -r pi@192.168.1.11:~/Week9/laps laps_new
   ```
   `laps_new` 폴더가 **없을 때** 실행해야 `laps_new/lap_*.npz` 로 바로 들어옵니다 (있으면 `laps_new/laps/` 안으로 들어감).
3. ① 설정에서 `DATA_DIRS = ["laps", "laps_new"]`, `VAL_DIRS = ["laps", "laps_new"]` 로 바꾸고 다시 Run All.
   끊어치기로 녹화했다면 `STOPGO_DIRS` 에도 넣고 `VAL_DIRS` 에서는 뺍니다.

- 로봇은 수집할 때마다 번호를 `lap_001` 부터 다시 매길 수 있습니다. **폴더가 다르면 이름이 겹쳐도 학습은 문제없습니다.** 단 `MANUAL_EXCLUDE` 는 파일 이름으로 빼므로, 이름이 겹치면 양쪽이 다 빠집니다.
- 직접 기록을 만들 때 형식 (`lap_*.npz` 하나 = 한 바퀴):

  | 키 | 모양 / 내용 |
  |---|---|
  | `frames` | `(N, 3, 32, 32)` uint8, RGB |
  | `actions` | `(N,)` 정수. 0 전진 / 1 우회전 / 2 좌회전 / 3 정지 |
  | `timestamps` | `(N,)` 초 단위, 증가해야 함 |
  | `config` | JSON 문자열. `control_hz`, `img_w`, `img_h`, `camera_pan`, `camera_tilt`, `speed_forward`, `turn_outer`, `turn_inner` |

  첫 움직임부터 STACK장을 쌓으려면 출발 직전 이력이 STACK−1장 필요합니다. 이력이 짧으면 충분한 프레임이 쌓인 시점부터 학습 샘플을 만듭니다.
- 자율주행 스크립트의 `--log` 기록(`drive_*.npz`)은 행동이 **모델 자신의 판단**이라 이 노트북의 학습 데이터로 쓰지 않습니다 (키도 `times`, `probs` 등으로 다름). 주행 분석용입니다.

## 5. 로봇에 올려서 주행

`.onnx` 와 `.json` 을 **같은 이름으로, 같은 폴더에** 로봇에 올립니다. 주행 스크립트가 `.json` 에서 제어 주기·카메라 각도·바퀴 속도를 읽어 수집 때와 같은 조건으로 달립니다.

```
scp model/w10_policy.onnx model/w10_policy.json pi@192.168.1.11:~/Week9/model/
```
그다음 로봇 SSH 터미널에서, 로봇에 있는 주행 스크립트에 그 모델을 지정해 실행합니다. 처음엔 `--no-move` 로 바퀴를 들고 판단만 확인한 뒤 트랙에서 돌리세요.
```
cd ~/Week9
python3 drive/drive_policy_30fps.py model/w10_policy.onnx --no-move
```
주행 스크립트는 drive/에 있습니다. 로봇에는 OpenCV, onnxruntime과 Raspbot 라이브러리가 필요합니다.
`drive_policy_30fps.py`는 JSON의 `stack`을 읽고, 없으면 ONNX 채널 수에서 프레임 수를 계산합니다.
`--stack 10`으로 직접 지정할 수도 있으며 ONNX 입력 채널 수와 일치하는지 시작 전에 검사합니다.
`model/`의 기존 모델은 파일 이름과 JSON에서 수집 주기·입력 장수를 확인합니다.

```bash
python3 drive/drive_policy_30fps.py model/모델.onnx --stack 10 --no-move --log
```

하이퍼파라미터 노트북의 마지막 내보내기 셀은 저장된 results.json에서 최고 점수 체크포인트를 골라 model/에 ONNX와 같은 이름의 주행 JSON을 저장합니다.
설정 셀의 EXPORT_SELECTION은 val_bacc 또는 val_acc로 지정합니다.
기본값 val_bacc는 원본+반전 합산 균형 정확도이며, 저장된 .pt에서 모델을 복원하므로 재학습이 필요하지 않습니다.
새 커널에서는 설정·임포트·MyLeNet 모델 정의 셀을 먼저 실행합니다.

기존 체크포인트에 수집 설정이 없으면 당시 학습 NPZ에서 주기·카메라 각도·바퀴 속도를 읽습니다.
향후 체크포인트와 결과 JSON에는 수집 설정을 함께 저장합니다.
내보내기는 실제 검증 영상으로 PyTorch·ONNX 출력과 행동을 비교하고 IR 10·opset 20 이하인지 검사합니다.

현재 내보낸 10장 모델은 longer_seed0의 78에폭이며, 원본 정확도 89.64%, 합산 균형 정확도 89.56%입니다.

```bash
python3 drive/drive_policy_30fps.py model/w10_policy_stack10_longer_seed0_ep78_val_bacc.onnx --no-move --log
```

같은 이름의 JSON에 stack=10이 저장돼 있어 --stack 옵션을 생략할 수 있습니다.

- 로봇의 onnxruntime(1.18)은 ONNX IR 10·opset 20 까지만 읽습니다. ⑩ 셀이 자동으로 맞추고 검사하므로 `[경고] opset` 이 안 나오면 됩니다.

### TP1 3바퀴 주행 (`drive/drive_policy_1207.py`)

`laps/`(30Hz) 로 학습한 10장 모델을 TP1 규칙대로 돌리는 스크립트입니다. 자세한 설명은 파일 맨 위 주석에 있습니다.

- 카메라: 640x480 MJPG (`laps/` 수집 노트북과 같은 모드. `drive_policy_30fps.py` 는 1280x720 이라 학습 화면과 다름)
- 카메라 각도: `--pan` / `--tilt` (기본 90 / 20). 모델 JSON 의 수집 기록값(115 / 0)은 쓰지 않음
- 랩: Enter = 시작 부저 + 출발 → 코너 12개(3바퀴) 뒤 전진 0.6초에 종료 부저 + 정지. 코너 세기·종료 기준은 모두 초 단위
- 모델을 안 적으면 `model/w10_policy_stack10_longer_seed0_ep78_val_bacc.onnx` 사용

```bash
python3 drive/drive_policy_1207.py --view-check        # 출발선에서 화면이 학습 데이터와 같은지 확인 (바퀴 안 돎)
python3 drive/drive_policy_1207.py --laps 1 --log      # 1바퀴 시험: 부저 순간 앞바퀴가 시작선을 넘었는지 확인
python3 drive/drive_policy_1207.py --log               # 3바퀴
python3 drive/drive_policy_1207.py --show runs/기록.npz # 코너·부저·타이밍 요약 (--end-sec 등 다른 기준으로 다시 세기)
```

로봇에는 스크립트와 함께 `model/` 의 모델 `.onnx`·`.json` 과 `view_ref_laps_hz30.npz`(화면 확인 기준)를 올립니다.

## 문제 해결

| 증상 | 해결 |
|---|---|
| `[경고] laps 에 lap_*.npz 가 없습니다` / `불러온 바퀴가 없습니다` | 노트북의 작업 폴더가 패키지 폴더가 아님. 패키지 폴더에서 `jupyter lab` 을 켜거나, 폴더 이름이 `DATA_DIRS` 와 같은지 확인 |
| `No module named 'onnxscript'` 등 | `.venv` 커널이 아닌 다른 파이썬으로 실행 중. 커널을 `.venv` 로 바꾸거나 1절 설치를 다시 |
| ⑩ 에서 `dynamic_shapes` / `external_data` 관련 오류 | torch 가 2.9 보다 오래됨. `.venv\Scripts\python -m pip install -U torch` |
| 그래프 제목의 한글이 네모로 나옴 (`Glyph ... missing` 경고) | 결과엔 영향 없음. 보기 좋게 하려면 ② 셀 맨 위에 `plt.rcParams["font.family"] = "Malgun Gothic"` (Mac: `"AppleGothic"`) |
| val 에서 RIGHT 정확도가 0% 근처 | 반시계 기록은 우회전이 드물므로 행동별 표본 수도 확인. 기본 학습은 BACC_MIN_COUNT 이상인 행동을 점수에 포함하며, 하이퍼파라미터 비교는 원본+반전 검증을 사용 |
| 정확도가 참고 결과와 조금 다름 | CPU/GPU, 라이브러리 버전에 따라 같은 `SEED` 여도 조금 달라질 수 있음. 실제 비교는 주행으로 |

## 실험 노트북

`notebooks/W10_compare_flip_kmeans.ipynb`는 같은 분할에서 RGB와 학습 데이터로 구한 고정 7색 입력을 비교합니다.
`notebooks/W10_compare_hyperparameters.ipynb`는 기존 학습률, 낮춘 학습률, 장기 학습, 코사인 감소를 여러 학습 시드로 비교합니다.
맨 위 설정의 `STACK`, `FLIP_PROB`, `TRAIN_SEEDS`, `EXPERIMENTS`로 실험을 지정합니다.

하이퍼파라미터 비교의 검증은 원본과 고정 반전본을 각각 평가합니다.
모델 선택 점수는 두 검증본을 합친 전진·우회전·좌회전 재현율의 평균이며, 세 행동의 비중은 각각 ⅓입니다.
원본 정확도 최고와 합산 균형 정확도 최고 체크포인트를 각각 저장합니다.
결과 표에는 원본·반전본의 행동별 재현율과 시드별 점수·평균·표준편차가 나옵니다.

결과는 `analysis/hyperparameter_comparison_mirrored_val_stack{STACK}/`에 저장합니다.
저장된 `results.json`으로 결과 셀을 다시 실행할 수 있습니다.
`split.json`은 검증 바퀴를 기록하며, `history.json`은 진행 중인 에폭 기록입니다.
학습 체크포인트와 `history.json`은 로컬 생성물로 관리합니다.
