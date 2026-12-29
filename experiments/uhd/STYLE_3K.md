# 3072×3072 버킷으로 화풍 LoRA 학습하기 (이미지 1만 장)

[실행 준비](RUN.md) · [RTX 40 시리즈](ADA.md) · [RTX 50 시리즈](BLACKWELL.md) · [데이터 설정 예시](../../examples/style-3072.toml)

> 3072² 학습은 **실제 GPU에서 확인한 적이 없습니다.** 검증된 최대 입력은 3840×2160(32,415토큰)이고 3072²는 약 37,000토큰입니다. 아래 시간은 그 기록에서 계산한 추정치입니다. 먼저 `--audit 3`으로 확인하세요.

## 이 해상도에서 달라지는 점

- **이 폴더의 학습기를 쓰세요.** 저장소 루트의 `train.py` 부스트는 4,352토큰까지만 지원합니다.
- **`--gb206 linear8*`(MXFP8)는 16GB 카드에서 쓸 수 없습니다.** 재계산 없이 중간값을 모두 보관해야 하는 모드라 활성값용 RAM만 약 100 GiB가 필요하고, 모자라면 중단됩니다. 96GB 카드에서는 계산상 들어가지만 손실이 있고 확인되지 않았습니다. 일반 `--blackwell`과 `--ada-1k`는 자동으로 재계산 경로를 씁니다.
- **버킷 수는 줄일 필요가 없습니다.** 새 입력 길이마다 커널을 한 번 검사하지만 4K에서 약 2~4초이고 실행마다 길이별로 한 번입니다. `bucket_reso_steps`를 64로 키워도 이득은 거의 없고 잘리는 면적만 늘어납니다.
- **잠재값 캐시가 큽니다.** 3072² 한 장에 약 19 MB, 1만 장이면 약 190 GB입니다. 텍스트 캐시는 별도입니다.
- `bucket_no_upscale = true`를 유지하세요. 3072²보다 작은 그림을 늘리면 흐려진 질감을 화풍으로 배웁니다.

## RTX PRO 6000 Blackwell (96GB)을 빌려서 학습하기

> 이 카드에서 실행한 기록은 없습니다. 아래는 코드의 메모리 계획과 커널 조건을 188 SM·96GB로 계산한 결과입니다. 전용 커널은 실행할 때 기본 연산과 비트 단위로 비교하고, 다르면 기본 연산으로 돌아갑니다.

**`--blackwell --big-vram --crop 2048`을 쓰세요.** VRAM 절약 옵션은 필요 없습니다.

| 옵션 | 하는 일 | 결과 |
|---|---|---|
| `--big-vram` | 활성값용 RAM 상한을 32,768 MiB로 올려 3072²의 재계산을 없앱니다. 스왑하던 18블록의 사본(3.8 GiB)을 VRAM에 두어 스텝마다 PCIe로 옮기던 가중치 8.2 GB를 없앱니다. 어텐션 역전파에서 동시에 처리할 헤드 수를 이 카드에서 재서 고릅니다. | **그대로**. 헤드 수는 기본 연산과 비트가 같은 후보 중에서만 고름 |
| `--crop 2048` | 그보다 큰 이미지의 75%(`--crop-rate`)를 2048² 크기의 무작위 창으로 학습합니다. 창에는 원본 3072² 안에서의 실제 좌표를 넣습니다. 나머지 25%는 통째로 학습합니다. | **바뀜** |
| `--gb206 linear8-dense` | 행렬곱을 8비트로 계산합니다([MXFP8](MXFP8.md)). 5060 Ti의 1K에서 24~31% 단축. 어텐션 비중이 큰 고해상도에서는 이득이 작습니다. | **바뀜** (손실) |

활성값용 RAM의 기본 상한(13,312 MiB)은 16GB 카드에 맞춘 값입니다. `--big-vram` 없이는 96GB 카드에서도 3072²를 재계산합니다.

| 입력 | 중간값 전체 | 기본값 | `--big-vram` |
|---|---:|---|---|
| 1K, 2K | 12, 45 GiB | 전부 VRAM, 재계산 없음 | 같음 |
| 3072² | 101 GiB | **재계산** | **재계산 없음** (VRAM 약 70% + RAM) |

### 빌릴 때 확인할 것

| 항목 | 조건 |
|---|---|
| GPU | RTX PRO 6000 **Blackwell** 1장. 이름이 비슷한 RTX 6000 Ada(48GB)는 `--ada-1k` 대상 |
| 시스템 RAM | 96GB 이상 권장, 최소 64GB. 컨테이너에 할당된 양 기준 |
| 디스크 | 원본 외에 잠재값 캐시 3072² 1,000장당 약 19GB, 모델과 저장 파일 약 60GB. 인스턴스를 지워도 남는 볼륨 |
| 소프트웨어 | Linux x86-64, Python 3.12, CUDA 13.0을 지원하는 드라이버, `nvcc`가 있는 CUDA Toolkit 13, g++ |

- 1K로만 쓸 이미지는 올리기 전에 긴 변 2,048px 정도로 줄이면 업로드 시간과 디스크가 크게 줄어듭니다. `selected_3k`는 원본 그대로 올리세요.
- 중단될 수 있는 저가(spot) 인스턴스라면 `--save-every-steps`가 특히 유용합니다. `MOSS_RUNS`를 영구 볼륨에 두세요.

### 실행

[설치](RUN.md#검증-환경과-설치) 후 커널을 두 번 빌드합니다. 소량으로 먼저 확인한 다음 전체 데이터를 돌리세요.

```bash
cd experiments/uhd
python build_kernel.py && python build_kernel.py --blackwell
export MOSS_RUNS=/영구볼륨/style MOSS_CACHED=0 MOSS_STATS=1

# 3072² 이미지 두세 장만 담은 custom.toml로 확인
bash run.sh 0 custom boost 18 probe3k --blackwell --big-vram --audit 6
bash run.sh 0 custom boost 18 probe3k_save --blackwell --big-vram --crop 2048 --epochs 1
grep -o '"rows": [0-9]*\|"local": [a-z0-9]*' "$MOSS_RUNS/probe3k_save/stream.jsonl" | tail -4

# 전체 custom.toml로 본 학습
bash run.sh 0 custom boost 18 style1 --blackwell --big-vram --crop 2048 --rank 32 --epochs 2 \
  --noise-levels pretrain --save-every-steps 250 --save-state
```

`--audit`은 원래 VRAM을 13,600 MiB로 제한합니다. `--big-vram`을 함께 주면 제한하지 않습니다. 이 옵션 없이 잰 시간은 96GB 카드의 속도가 아닙니다.

`local`이 숫자면 재계산 없는 빠른 경로이고 `null`이면 RAM이 모자라 재계산한 것입니다. 스텝 시간은 `results/probe3k.json`에서 확인하세요.

### 예상 시간

CUDA 코어 수(4070 Ti SUPER 8,448개, PRO 6000 24,064개)로 환산한 거친 추정치입니다. 전력 제한이 낮은 Max-Q는 더 느립니다. 요금은 위 측정값으로 다시 계산하세요.

| 구성 (1에포크) | 추정 시간 |
|---|---:|
| 1K 1만 장 | 약 1~1.5시간 |
| 1K 1만 장 + 3072² 1,000장 | 약 4~5시간 |
| 1K 1만 장 + 3072² 3,000장 | 약 9~12시간 |
| 위와 같음, `--crop 2048` | **약 4.5~6시간** |
| 3072² 1만 장 | 약 25~36시간 |
| 위와 같음, `--crop 2048` | **약 12~16시간** |

3072² 한 스텝은 약 9~13초, 2048² 창은 약 2.6~3.3초로 계산했습니다. `--big-vram`의 스왑 제거와 헤드 수 선택이 줄이는 시간은 카드에서 재기 전에는 알 수 없어 넣지 않았습니다. PCIe가 느린 서버의 1K 학습일수록 이득이 큽니다.

### 크롭 학습의 근거와 한계

- 어텐션 비용은 토큰 수의 제곱에 비례합니다. 2048² 창은 3072²의 44% 토큰이라 스텝이 약 4배 빨라집니다. 1K 이미지에는 영향이 없습니다.
- [Patch Diffusion](https://arxiv.org/abs/2304.12526)(NeurIPS 2023)은 무작위 크롭과 좌표 조건으로 학습 시간을 절반으로 줄이면서 품질을 유지했다고 보고했습니다. 처음부터 학습한 작은 모델의 결과이며 MOSS LoRA에서 확인한 것은 아닙니다.
- 창은 화면 전체의 구도와 창 밖의 내용을 보지 못합니다. 캡션도 전체 이미지의 것입니다. 붓질과 질감은 창으로, 구도는 1K 전체 이미지와 25%의 통째 3072²로 배우게 하는 구성입니다. 큰 화면에서 구도가 무너지면 `--crop-rate 0.5`로 낮추세요.
- `--crop 1536`은 더 빠르지만 문맥이 더 줄어듭니다.

시간에 캐시 생성은 제외했습니다. 이 카드에서는 3072² 비중을 늘릴 여유가 있으므로 **3072² 2,000~3,000장**을 권합니다. 전체를 3072²로 돌리는 것은 섞은 결과에서 질감이 부족할 때 고려하세요.

## VRAM에 맞는 경로 고르기 (6~16GB 카드)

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
