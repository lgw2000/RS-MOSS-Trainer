# RunPod · 4K · rank 512 (포크 추가분)

[원본 저장소](https://github.com/raspie10032/RS-MOSS-Trainer)의 4K 실험판(`experiments/uhd`)을 RTX PRO 6000(96GB) 한 장에서 장시간 학습할 수 있게 고친 브랜치입니다. 새 옵션을 지정하지 않으면 원작자 설정 그대로 동작합니다.

## 바뀐 점

| 파일 | 변경 |
|---|---|
| `experiments/uhd/train.py` | `--rank`(1~512, 기본 32), `--alpha`(기본 rank), `--grad-accum`(기본 1), `--save-every-n-steps` 추가 |
| `experiments/uhd/rs_moss/replay.py` | boost의 rank 32 고정 검사를 1~512로 완화. alpha = rank 조건은 유지 |
| `experiments/uhd/runpod/setup.sh` | venv, 원작자 버전 고정 설치, 커널 빌드, 모델 다운로드, 사전 검사 |
| `experiments/uhd/runpod/train.sh` | 타임아웃 없는 장시간 학습 실행기, 큰 GPU용 메모리 값 |
| `experiments/uhd/runpod/make_dataset.py` | 폴더 목록으로 4K bucket TOML 생성 |

`--ada-1k`는 rank 32 전용 커널이라 다른 rank, 누적과 함께 쓸 수 없게 막았습니다. 원작자는 rank 32만 검증했습니다. rank 512는 이 포크에서 계산 경로만 확인했고 GPU 실측은 아직 없습니다.

## 학습 설정

| 항목 | 원작자 | 이 포크 `runpod/train.sh` 기본값 |
|---|---|---|
| rank / alpha | 32 / 32 | 512 / 512 (`MOSS_RANK`) |
| LR, 스케줄러 | 1e-4, constant | 같음 (`MOSS_LR`) |
| 옵티마이저 | AdamW, 기본 인자 | 같음 |
| 배치 | 1 | 1 (변경 불가, 아래 참고) |
| 누적 | 1 | 1 (`--grad-accum N`으로 변경) |
| 정밀도 | BF16 | 같음 |
| 해상도 | 3840×2160 고정, bucket 끔 | 3840×2160 면적, bucket 켬, 확대 안 함 |
| VAE | 타일 1280 / 겹침 192 | 같음 |
| 블록 교체 `MOSS_SWAP` | 40 | 2 |
| 메모리 계획 `MOSS_LIMIT` | 13,600 MiB | GPU 전체 − 6,144 MiB |
| GPU에 둘 블록 입력 `MOSS_KEEP` | 4,096 MiB | 16,384 MiB |
| 저장 | 에포크마다, 상태 포함 | 같음 + 선택적 스텝 저장 |

배치 크기는 boost 커널과 메모리 계획 전체가 배치 1을 전제로 해서 바꿀 수 없습니다. 대신 `--grad-accum N`으로 N장의 기울기를 모아 한 번 업데이트합니다. 업데이트당 시간은 N배가 됩니다.

## 실행

데이터는 이미지와 같은 이름의 `.txt` 캡션을 넣은 폴더로 준비합니다. 기본 위치는 `/workspace/data`이고 하위 폴더를 모두 씁니다.

```bash
git clone -b runpod-4k-r512 https://github.com/lgw2000/RS-MOSS-Trainer.git /workspace/RS-MOSS-Trainer
cd /workspace/RS-MOSS-Trainer/experiments/uhd
bash runpod/setup.sh

# 1) 속도와 메모리 측정. LoRA를 저장하지 않고 끝납니다.
bash runpod/train.sh speed_check --audit 5

# 2) 본 학습
MOSS_EPOCHS=1 bash runpod/train.sh r512_v1 --save-every-n-steps 5000
```

폴더별 반복 횟수는 `MOSS_DATA="/workspace/data/bd2_out_2:2 /workspace/data/bd2_2ck"`처럼 지정합니다. 결과는 `/workspace/runs/<이름>/`, 로그는 `experiments/uhd/logs/<이름>.log`에 남습니다. 텍스트 캐시가 다 만들어진 뒤에는 `MOSS_CACHED=1`로 텍스트 인코더 로딩을 건너뛸 수 있습니다.

이어 학습은 에포크 끝에 저장한 상태에서만 되고, 데이터와 설정이 같아야 합니다. `MOSS_EPOCHS`에는 목표 총 에포크를 적습니다.

```bash
MOSS_EPOCHS=20 bash runpod/train.sh r512_v1b --resume /workspace/runs/r512_v1/moss_lora-state
```

## 환경 변수

| 변수 | 기본값 | 내용 |
|---|---|---|
| `MOSS_MODELS` | `/workspace/models` | 모델 폴더 (setup.sh가 내려받음) |
| `MOSS_DATA` | `/workspace/data` | 데이터 폴더 목록, 공백 구분 |
| `MOSS_DATASET` | 없음 | 직접 만든 TOML을 쓸 때 |
| `MOSS_RUNS` | `/workspace/runs` | 출력 폴더 |
| `MOSS_GPU` | 0 | GPU 번호 |
| `MOSS_RANK`, `MOSS_LR`, `MOSS_EPOCHS` | 512, 1e-4, 1 | 학습 기본값. 7만 장이면 1에포크가 7만 스텝 |

## 확인할 것

- PyTorch CUDA 13.0 빌드라 드라이버 580 이상이 필요합니다. setup.sh가 확인합니다.
- `nvcc`가 없으면 전용 어텐션 역전파 없이 PyTorch 역전파를 씁니다. 결과는 같고 속도만 다릅니다.
- 원작자는 rank 32에서 LR 1e-4를 썼습니다. alpha = rank이므로 rank 512에서는 같은 LR이 더 강하게 작동할 수 있습니다.
- rank 512 LoRA의 학습 상태(가중치·기울기·AdamW, FP32)는 약 19GB입니다.
