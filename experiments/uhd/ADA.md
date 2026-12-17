# Ada용 MOSS-Image Base LoRA · 혼합 1K

`--ada-1k`로 켜는 실험 경로입니다. 저장소 루트의 기본 학습기는 그대로입니다. 이 경로는 캡션을 포함한 입력 길이가 **4046, 4047, 4110, 4111**인 경우만 받습니다. 해상도가 같아도 캡션에 따라 길이가 달라집니다. 다른 길이는 학습 도중 명시적으로 중단하므로 일반 데이터셋에는 기본 학습기를 사용하세요.

## RTX 4070 Ti SUPER 16GB 실측

| 경로 | 스왑 블록 | 1회차 초/스텝 | 2회차 초/스텝 | 평균 초/스텝 | 할당 피크 MiB |
|---|---:|---:|---:|---:|---:|
| sd-scripts v0.12.2 순정 | 32 | 3.1399 | 3.1413 | 3.141 | 6,288 |
| Ada 부스트 | 18 | 0.9494 | 0.9528 | **0.951** | **13,123** |

두 실행의 평균 처리 시간 기준 **3.30배**입니다. Ada에서는 VRAM을 더 써서 가중치 교체를 줄이고 입력 캐시와 비동기 진행 기록도 함께 적용했습니다. 커널별 기여도는 분리하지 않았습니다.

| 항목 | 조건 또는 결과 |
|---|---|
| 해상도 | 1344×768, 768×1344, 1024×1024 |
| 설정 | BF16, 배치 1, rank/alpha 32/32, AdamW, 시드 42, 결정론 활성화 |
| 메모리 | PyTorch 할당 상한 13,600 MiB. 표의 피크는 PyTorch 할당량 |
| 시간 | 각 18스텝 중 예열 6스텝 제외, 해상도별 4스텝씩. 로딩·캐시 생성·LoRA 저장 제외 |
| 손실값과 기울기 노름 | 두 비교 모두 18/18스텝의 해시 일치 |
| 가중치·기울기·AdamW 상태 | 두 비교 모두 1~6, 18스텝에서 해시 일치 |
| 어텐션 역전파 | 각 실행에서 42블록 × 18스텝 모두 전용 경로 사용 |

초기 Python 난수 상태는 순정과 달랐습니다. 첫 배치에서 Python·NumPy 상태가 일치했고 기록된 일곱 시점의 호스트·Torch 난수 상태도 일치했습니다. 이 수치는 공개용으로 정리하기 전 실험 코드에서 얻었습니다. 공개본은 CPU 테스트와 오프라인 커널 컴파일로 검사했습니다. 다른 GPU, 다른 입력, 장기 학습에서의 동일성은 확인하지 않았습니다.

## 줄인 작업

- 순전파에서 보존한 활성값을 역전파에서 재사용합니다. 일부는 고정 RAM으로 옮기고 한 블록 앞서 GPU로 돌려보냅니다. 전송은 무압축입니다.
- 어텐션 역전파는 헤드 하나 크기의 dS 임시 공간을 dK·dV와 dQ 커널이 순서대로 공유합니다. 헤드마다 같은 공간을 재사용합니다.
- FFN의 상향 투영, LoRA 덧셈, SiTU 계산을 묶습니다. 역전파에서는 BF16 반올림과 V→K→Q 입력 기울기 누적 순서를 유지합니다.

## 실행

[설치와 모델 준비](RUN.md)를 따라 `experiments/uhd`에서 실행하세요. Linux, Python 3.12, Ada SM 8.9 GPU 한 장, PyTorch 2.14.0+cu130, Triton 3.8.0, CUDA Toolkit과 cuBLASLt 13이 필요합니다. 실행기는 시작 시 가용 RAM 28,000 MiB, 빈 VRAM 13,900 MiB 이상을 확인합니다.

```bash
python build_kernel.py
python build_kernel.py --ada-1k
python -m unittest discover -s . -p 'test_*.py'
```

두 빌드는 각각 `kv.so`, `ada_dstream.so`를 만듭니다. 오프라인 빌드는 양쪽에 같은 `--archive`를 지정하세요. 아래 예시는 GPU 0에서 실행합니다. 기본 입력은 `/usr/share/wallpapers/{Altai,Coast}/contents/images/5120x2880.png`입니다. 같은 폴더 구조가 있는 다른 디렉터리를 쓰려면 `MOSS_WALLPAPERS`에 상위 경로를 지정하세요. 두 이미지를 세 해상도로 구성합니다. 새 경로를 사용하고, 비교 중에는 입력과 캐시를 변경하지 마세요.

```bash
export MOSS_RUNS="$PWD/runs/ada1k"
export MOSS_LIMIT=13600
# 최초 한 번 순정으로 캐시 준비
bash run.sh 0 mix1k stock 32 prepare1k --epochs 1 --audit 6
# 같은 캐시로 측정
export MOSS_CACHED=1
bash run.sh 0 mix1k stock 32 stock1k --epochs 3 --audit 18 --audit-warmup 6
bash run.sh 0 mix1k boost 18 ada1k --ada-1k --epochs 3 --audit 18 --audit-warmup 6
python compare_ada_1k.py results/stock1k.json results/ada1k.json
```

비교기는 두 경로의 스왑 수를 각각 검사하고 `host_initial_equal`로 초기 호스트 상태의 차이를 알립니다. 첫 배치 난수, 기록된 학습 텐서, 해상도 분포와 커널 사용 횟수가 맞지 않으면 실패합니다. 원본 이미지와 캐시 파일은 비교기가 읽지 않습니다. 기존 `compare.py`는 스왑 수와 초기 상태까지 같은 실험에 사용합니다.

`--audit`는 검증 전용입니다. 같은 입력으로 LoRA를 저장하려면 새 실행 이름을 사용하세요.

```bash
bash run.sh 0 mix1k boost 18 ada1k_train --ada-1k --epochs 3
```
