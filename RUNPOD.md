# RunPod · 4K · rank 512 (포크 추가분)

[원본 저장소](https://github.com/raspie10032/RS-MOSS-Trainer)의 4K 실험판(`experiments/uhd`)을 RTX PRO 6000(96GB) 한 장에서 장시간 학습할 수 있게 고친 브랜치입니다. `train.py`는 새 옵션을 지정하지 않으면 원작자 설정 그대로 동작합니다. `runpod/train.sh`는 아래 기본값을 켭니다.

## 바뀐 점

| 파일 | 변경 |
|---|---|
| `experiments/uhd/train.py` | `--rank`(1~512, 기본 32), `--alpha`(기본 rank), `--grad-accum`, `--save-every-n-steps`, `--step-states`, `--no-latent-cache`, `--loader-workers`, `--max-steps` 추가. 스텝 상태에서 에포크 중간 재개. torchrun으로 GPU 여러 장 학습 |
| `experiments/uhd/rs_moss/replay.py` | boost의 rank 32 고정 검사를 1~512로 완화. alpha = rank 조건은 유지 |
| `experiments/uhd/rs_moss/epoch_order.py` | 학습 순서를 (seed, 에포크)로만 정해 중간 재개 때 같은 배치를 건너뛰게 함. GPU 여러 장일 때도 모든 프로세스가 같은 순서를 나눠 가짐 |
| `experiments/uhd/runpod/setup.sh` | venv, 원작자 버전 고정 설치, 커널 빌드, 모델 다운로드, 사전 검사 |
| `experiments/uhd/runpod/train.sh` | 타임아웃 없는 장시간 학습 실행기, 큰 GPU용 메모리 값 |
| `experiments/uhd/runpod/make_dataset.py` | 폴더 목록으로 4K bucket TOML 생성 |

`--ada-1k`는 rank 32 전용 커널이라 다른 rank, 누적과 함께 쓸 수 없게 막았습니다. 원작자는 GPU 한 장, rank 32, 캐시 경로만 검증했습니다. rank 512, latent 즉석 인코딩, 중간 재개, GPU 여러 장은 이 포크에서 CPU 테스트까지만 했고 GPU 실측은 아직 없습니다.

## 학습 설정

| 항목 | 원작자 | 이 포크 `runpod/train.sh` 기본값 |
|---|---|---|
| rank / alpha | 32 / 32 | 512 / 512 (`MOSS_RANK`) |
| LR, 스케줄러 | 1e-4, constant | 같음 (`MOSS_LR`) |
| 옵티마이저 | AdamW, 기본 인자 | 같음 |
| 배치 / 누적 | 1 / 1 | 1 / 1 (배치는 변경 불가, 누적은 `--grad-accum N`) |
| 정밀도 | BF16 | 같음 |
| 해상도 | 3840×2160 고정, bucket 끔 | 3840×2160 면적, bucket 켬, 확대 안 함 |
| 캐시 | latent + 텍스트 | 텍스트만, latent는 스텝마다 인코딩 (`MOSS_LATENT_CACHE=1`이면 둘 다) |
| VAE | 타일 1280 / 겹침 192 (16GB용) | 전체 프레임 (`MOSS_TILE=1280`이면 원작자 방식) |
| 데이터 로더 worker | 0 | 4 (`MOSS_WORKERS`) |
| 블록 교체 `MOSS_SWAP` | 40 | 2 |
| 메모리 계획 `MOSS_LIMIT` | 13,600 MiB | GPU 전체 − 6,144 MiB |
| GPU에 둘 블록 입력 `MOSS_KEEP` | 4,096 MiB | 16,384 MiB |
| 저장 | 에포크마다, 상태 포함 | 같음 + 2,500 업데이트마다 LoRA와 재개용 상태 (상태는 최근 2개만) |

배치 크기는 boost 커널과 메모리 계획 전체가 배치 1을 전제로 해서 바꿀 수 없습니다. `--grad-accum N`은 N장의 기울기를 모아 한 번 업데이트합니다. 중간 재개는 누적 1에서만 됩니다.

## 실행

데이터는 이미지와 같은 이름의 `.txt` 캡션을 넣은 폴더로 준비합니다. 기본 위치는 `/workspace/data`이고 하위 폴더를 모두 씁니다.

```bash
git clone -b runpod-4k-r512 https://github.com/lgw2000/RS-MOSS-Trainer.git /workspace/RS-MOSS-Trainer
cd /workspace/RS-MOSS-Trainer/experiments/uhd
bash runpod/setup.sh

# 1) 속도와 메모리 측정. 텍스트 캐시를 만들고 몇 스텝 잰 뒤 LoRA를 저장하지 않고 끝납니다.
bash runpod/train.sh speed_check --audit 5

# 2) 본 학습. 텍스트 캐시가 이미 있으면 MOSS_CACHED=1로 텍스트 인코더 로딩을 건너뜁니다.
MOSS_CACHED=1 bash runpod/train.sh r512_v1
```

폴더별 반복 횟수는 `MOSS_DATA="/workspace/data/bd2_out_2:2 /workspace/data/bd2_2ck"`처럼 지정합니다. 결과는 `/workspace/runs/<이름>/`, 로그는 `experiments/uhd/logs/<이름>.log`에 남습니다.

## GPU 2장

`MOSS_GPUS=2`면 파드의 GPU 두 장에 프로세스를 하나씩 띄웁니다(torchrun). 두 장이 같은 순서의 배치를 번갈아 맡고, 업데이트마다 LoRA 기울기를 평균 내서 같은 가중치를 유지합니다.

```bash
# 속도 확인: 60 업데이트 후 끝납니다. 로그의 STEP_TIME 줄이 업데이트당 시간입니다(이미지 2장분).
MOSS_GPUS=2 bash runpod/train.sh speed2 --max-steps 60

# 본 학습
MOSS_GPUS=2 MOSS_CACHED=1 bash runpod/train.sh r512_2gpu
```

- 업데이트 한 번이 이미지 2장(배치 2)입니다. 7만 장 1에포크가 3만 5천 업데이트이고, `MOSS_SAVE_STEPS=2500`은 이미지 5,000장마다 저장입니다.
- LR은 원작자 값(1e-4)을 그대로 씁니다. 배치가 2배라 같은 LR에서 업데이트 크기가 달라질 수 있으니 첫 저장본을 확인하세요.
- 이어 학습은 같은 GPU 수로만 됩니다. 상태에 GPU 수를 기록하고 다르면 시작하지 않습니다.
- 프로세스마다 가용 RAM 28GB(2장이면 56GB)가 필요합니다. 학습 기울기를 맞추는 동기화 버퍼 때문에 GPU당 VRAM을 약 5GB 더 씁니다.
- 기울기 평균은 업데이트마다 약 4.75GB(rank 512, FP32)를 GPU끼리 주고받습니다. GPU 직결(P2P)이 막힌 서버면 호스트 메모리를 거쳐 느려집니다. 속도 확인 결과로 판단하세요.
- `--audit`와 `--ada-1k`는 한 장에서만 됩니다.

## 이어 학습

중간에 끊기면 마지막 스텝 상태에서 새 이름으로 다시 시작합니다. 데이터 폴더와 설정은 그대로 둡니다. 이미 학습한 배치는 건너뛰고 같은 순서로 이어갑니다.

```bash
ls -d /workspace/runs/r512_v1/moss_lora-step*-state      # 가장 큰 번호를 고릅니다
MOSS_CACHED=1 bash runpod/train.sh r512_v1b --resume /workspace/runs/r512_v1/moss_lora-step00012500-state
```

에포크 끝 상태(`moss_lora-state`, `moss_lora-000001-state`)에서도 이어갈 수 있습니다. 이때 `MOSS_EPOCHS`에는 목표 총 에포크를 적습니다.

## 환경 변수

| 변수 | 기본값 | 내용 |
|---|---|---|
| `MOSS_MODELS` | `/workspace/models` | 모델 폴더 (setup.sh가 내려받음) |
| `MOSS_DATA` | `/workspace/data` | 데이터 폴더 목록, 공백 구분 |
| `MOSS_DATASET` | 없음 | 직접 만든 TOML을 쓸 때 |
| `MOSS_RUNS` | `/workspace/runs` | 출력 폴더 |
| `MOSS_GPU` | 0 | GPU 번호 (여러 장이면 시작 번호) |
| `MOSS_GPUS` | 1 | 학습에 쓸 GPU 수 |
| `MOSS_RANK`, `MOSS_LR`, `MOSS_EPOCHS` | 512, 1e-4, 1 | 학습 기본값. 7만 장이면 1에포크가 7만 스텝 |
| `MOSS_SAVE_STEPS` | 2500 | LoRA와 재개용 상태를 저장하는 간격 |
| `MOSS_LATENT_CACHE` | 0 | 1이면 latent도 디스크에 캐시 (fp32, 4K 한 장에 16.6MB) |
| `MOSS_WORKERS` | 4 | 데이터 로더 worker 수 |
| `MOSS_TILE` | 비어 있음 | 1280이면 원작자의 타일 VAE 인코딩 |
| `MOSS_CACHED` | 비어 있음 | 1이면 텍스트 인코더를 올리지 않음 (텍스트 캐시가 모두 있어야 함) |

## 확인할 것

- PyTorch CUDA 13.0 빌드라 드라이버 580 이상이 필요합니다. setup.sh가 확인합니다.
- `nvcc`가 없으면 전용 어텐션 역전파 없이 PyTorch 역전파를 씁니다. 결과는 같고 속도만 다릅니다.
- 원작자는 rank 32에서 LR 1e-4를 썼습니다. alpha = rank이므로 rank 512에서는 같은 LR이 더 강하게 작동할 수 있습니다.
- rank 512 LoRA의 학습 상태(가중치·기울기·AdamW, FP32)는 약 19GB이고, 재개용 상태 하나가 디스크에서 약 14GB입니다.
- 재개용 상태를 쓰는 실행은 학습 순서를 `rs_moss/epoch_order.py`로 정합니다. 원작자 실행과 샘플 순서가 다르므로 원작자 결과와 비트 단위로 비교할 때는 `--step-states`를 빼세요.
