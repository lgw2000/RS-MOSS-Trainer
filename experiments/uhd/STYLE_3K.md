# 3072×3072 버킷으로 화풍 LoRA 학습하기 (이미지 1만 장)

[실행 준비](RUN.md) · [RTX 40 시리즈](ADA.md) · [RTX 50 시리즈](BLACKWELL.md) · [데이터 설정 예시](../../examples/style-3072.toml)

> 3072² 학습은 **실제 GPU에서 확인한 적이 없습니다.** 검증된 최대 입력은 3840×2160(32,415토큰)이고 3072²는 약 37,000토큰입니다. 아래 시간은 그 기록에서 계산한 추정치입니다. 먼저 `--audit 3`으로 확인하세요.

## 이 해상도에서 달라지는 점

- **이 폴더의 학습기를 쓰세요.** 저장소 루트의 `train.py` 부스트는 4,352토큰까지만 지원합니다.
- **`--gb206 linear8*`(MXFP8)는 쓸 수 없습니다.** 재계산 없이 중간값을 모두 보관해야 하는 모드라 활성값용 RAM만 약 100 GiB가 필요하고, 모자라면 중단됩니다. 일반 `--blackwell`과 `--ada-1k`는 자동으로 재계산 경로를 씁니다.
- **버킷 수는 줄일 필요가 없습니다.** 새 입력 길이마다 커널을 한 번 검사하지만 4K에서 약 2~4초이고 실행마다 길이별로 한 번입니다. `bucket_reso_steps`를 64로 키워도 이득은 거의 없고 잘리는 면적만 늘어납니다.
- **잠재값 캐시가 큽니다.** 3072² 한 장에 약 19 MB, 1만 장이면 약 190 GB입니다. 텍스트 캐시는 별도입니다.
- `bucket_no_upscale = true`를 유지하세요. 3072²보다 작은 그림을 늘리면 흐려진 질감을 화풍으로 배웁니다.

## VRAM에 맞는 경로 고르기

이 폴더에는 [어텐션과 FFN 역전파 분리 + 중간값 무손실 압축](SPLIT_REPLAY.md)과 [dQ 버퍼 분할](LOW_MEMORY.md)이 있습니다. 손실이 없어 학습 결과는 그대로입니다. 다만 이 옵션들은 **기본 `boost`에서만** 켤 수 있습니다. `--ada-1k`와 `--blackwell`은 스왑 18로 고정되어 함께 지정하면 오류가 납니다.

| 경로 | 4K 할당 피크 (실측) | 3072² 할당 피크 (추정) | 3072² 초/스텝 (추정, 4070 Ti SUPER) | 1K 속도 | 랭크 |
|---|---:|---:|---:|---|---|
| `--ada-1k`, `--blackwell` | 13.0 GB | **14.1~14.8 GB** | 32~37 | 가장 빠름 | 자유 |
| `boost 40` + 분리·압축 | 6.6 GB | **6.7~7.5 GB** | 36~41 | 더 느림 (미측정) | 32/32만 |
| 위 설정 + `MOSS_DQ_HEADS=4` | 6.0 GB | **6.0~6.8 GB** | 37~42 | 더 느림 (미측정) | 32/32만 |

실측은 모두 RTX 4070 Ti SUPER이고 GB는 1,000 MiB 단위로 적었습니다. 카드 전체 사용량은 여기에 0.6~0.8 GB쯤 더해집니다. `--blackwell`의 4K 피크는 측정된 적이 없어 같은 구조인 Ada 값을 썼습니다.

- **16GB**: `--ada-1k`나 `--blackwell`이 1K를 훨씬 빨리 처리하지만 3072²에서는 여유가 거의 없습니다. 화면 출력을 겸하면 특히 그렇습니다. 먼저 시험하고 메모리가 부족하면 분리·압축으로 바꾸세요.
- **10~12GB**: 처음부터 분리·압축을 쓰세요.
- **8GB**: 계산상 경계에 있고 실제 카드로 확인한 적이 없습니다.
- 줄어든 VRAM은 시스템 RAM으로 옮겨집니다. 3072²에서는 활성값만 약 14 GiB라 `MOSS_RAM=16384`가 필요합니다. 4K에서 이 설정의 프로세스 RAM은 최대 28.7 GiB였으므로 **시스템 RAM 48GB 이상**을 권합니다.

## 1만 장을 모두 3072²로 돌리지 않는 이유

| 1만 스텝 | RTX 4070 Ti SUPER | RTX 5060 Ti |
|---|---:|---:|
| 1K | 약 2.6시간 (실측 0.95초/스텝) | 약 10시간 (실측 3.57초/스텝) |
| 3072² | 약 3.7~4.5일 (추정 32~39초/스텝) | 약 9~13일 (추정 79~114초/스텝) |

화풍은 색·형태·구도와 붓질·질감이 섞여 있습니다. 앞의 것은 1K에서도 배울 수 있고, 뒤의 것만 원본 크기가 필요합니다. 그래서 **전체 1만 장은 1K로, 대표 이미지 약 1,000장은 3072²로** 섞는 구성을 권합니다. 1에포크가 4070 Ti SUPER 기준 약 11~14시간입니다. 이 비율은 경험적인 출발점이며 MOSS에서 비교한 결과는 아닙니다.

`selected_3k`에는 중복이 적고 화풍이 잘 드러나는 그림을 고르세요. 전체 폴더의 그림을 복사하거나 심볼릭 링크로 넣어도 됩니다.

## 순서

[예시 설정](../../examples/style-3072.toml)을 `$MOSS_RUNS/custom.toml`로 복사하고 경로를 바꾸세요. 아래는 RTX 50 시리즈용입니다. 40 시리즈는 `--blackwell`을 `--ada-1k`로 바꾸세요. 두 옵션 모두 스왑은 18로 고정입니다. VRAM이 부족하면 아래 분리·압축 명령을 쓰세요.

```bash
cd experiments/uhd
export MOSS_RUNS="$PWD/runs/style" MOSS_CACHED=0 MOSS_STATS=1

# 1. 3072 데이터셋만 남긴 설정으로 메모리와 속도 확인 (캐시도 이때 생성)
bash run.sh 0 custom boost 18 probe3k --blackwell --audit 3

# 2. 본 학습. 250스텝마다 LoRA와 재개용 상태를 저장
bash run.sh 0 custom boost 18 style1 --blackwell --rank 32 --epochs 2 \
  --noise-levels pretrain --save-every-steps 250 --save-state

# 3. 중단됐다면 가장 최근 상태에서 새 이름으로 재개
bash run.sh 0 custom boost 18 style2 --blackwell --rank 32 --epochs 2 \
  --noise-levels pretrain --save-every-steps 250 --save-state \
  --resume "$MOSS_RUNS/style1/moss_lora-step00000250-state"
```

**분리·압축으로 VRAM을 줄이려면** 새 터미널에서 다음을 설정하고 위 명령의 `boost 18`을 `boost 40`으로 바꾼 뒤 `--blackwell`/`--ada-1k`를 빼세요. 40 시리즈와 50 시리즈가 같습니다.

```bash
cd experiments/uhd
export MOSS_RUNS="$PWD/runs/style" MOSS_CACHED=0 MOSS_STATS=1
export MOSS_SPLIT_REPLAY=1 MOSS_ROUTE=a MOSS_CODEC=tile128 MOSS_KEEP=0 MOSS_BWD=wide MOSS_SITU=packet
export MOSS_RAM=16384 MOSS_LIMIT=9216   # 부족하면 MOSS_DQ_HEADS=4 추가

bash run.sh 0 custom boost 40 probe3k_low --audit 3
bash run.sh 0 custom boost 40 style1_low --epochs 2 \
  --noise-levels pretrain --save-every-steps 250 --save-state
```

`MOSS_LIMIT`는 PyTorch가 쓸 VRAM 상한(MiB)입니다. 첫 실행의 캐시 생성에도 적용되므로 거기서 메모리가 부족하면 첫 시험만 `MOSS_LIMIT`를 빼세요.

- `--audit` 실행은 1,700초 뒤 강제 종료됩니다. 1번에는 이미지 두세 장만 담은 폴더를 쓰세요.
- **노이즈 분포**: 화풍의 색과 구도는 노이즈가 많은 구간에서, 붓질은 적은 구간에서 주로 정해집니다. 해상도가 클수록 같은 노이즈에서도 큰 형태가 잘 보여 더 많은 노이즈가 필요하므로 `pretrain`을 먼저 권합니다. 붓질이 약하게 나오면 옵션을 빼고 비교하세요. [설명](../../docs/optimization-notes.md#디퓨전-학습-설정)
- 끝까지 기다리지 말고 1,000~3,000스텝의 LoRA부터 같은 프롬프트와 시드로 비교하세요. 화풍은 전체 데이터를 다 보기 전에 충분히 잡힐 수 있습니다.

## 에포크 중간 저장과 재개

`--save-every-steps N`은 N스텝마다 `moss_lora-step00000250.safetensors`(바로 쓸 수 있는 LoRA)와 `moss_lora-step00000250-state`(재개용)를 만듭니다. LoRA는 모두 남기고 상태 폴더는 최근 두 개만 남깁니다. 랭크 32에서 LoRA 약 150 MB, 상태 약 0.9 GB입니다. 상태는 다 쓴 뒤에 이름을 바꾸므로 저장 중 꺼진 폴더는 `.partial`로 남고 이전 상태는 유지됩니다.

재개하면 그 에포크에서 아직 안 본 이미지부터 같은 순서로 이어갑니다. 데이터와 설정, `--epochs`, `--noise-levels`는 같아야 합니다. 설정이 같은지는 이미지 수 외에는 검사하지 않습니다.

`python check_midrun.py`는 실제 sd-scripts 학습 루프에 작은 모델을 넣어, 여러 지점에서 재개한 실행이 끊기지 않은 실행과 이미지 순서·캡션·뒤집기·노이즈·최종 가중치까지 같은지 확인합니다. CPU에서 확인했으며 실제 MOSS 모델과 GPU로는 확인하지 않았습니다.
