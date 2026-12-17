# MOSS 4K 저메모리 학습에서 압축 입력을 직접 쓸 수 있는 범위

SiTU 순전파와 역전파에서 압축한 BF16 입력을 직접 읽었다. 이 연산을 위해 입력 전체를 별도 BF16 텐서로 복원할 필요가 없다. FFN의 앞뒤 행렬곱, 어텐션과 옵티마이저는 여전히 원래 수치 표현을 쓴다.

~~~text
BF16 행렬곱 + LoRA → 출력 버퍼에 덧셈 → [hidden, gate] 압축
                                             │
                      ┌──────────────────────┴─────────────┐
                      ↓                                    ↓
       순전파 커널에서 타일별 비트 복원       역전파 커널에서 타일별 비트 복원
                      ↓                                    ↓
               표 조회 → BF16 출력                  표 조회 → BF16 기울기
~~~

입력 BF16의 부호·가수·지수 비트를 복원해 표의 인덱스로 사용한다. 128개 값마다 기본 184바이트와 예외용 여유 24바이트를 확보한다. 예외 용량은 전체 버퍼에서 공유하고 용량을 넘으면 일반 BF16으로 처리한다. 압축 중에는 원본과 패킷이 동시에 필요하고 예외 개수 확인에 GPU 동기화가 들어간다.

## 같은 메모리 조건에서 Boost가 줄인 시간

RTX 4070 Ti SUPER 16GB, PyTorch 상한 7GiB, 활성값 RAM 풀 13GiB. 모든 행이 블록 42개를 분리하고 어텐션 출력 6개를 보관한다. 나머지 36개는 재계산한다. 가중치는 무압축으로 전송한다. 표에서 SiTU를 BF16으로 둔 행도 RAM으로 보내는 활성값은 무손실 압축한다.

| 경로 | 초/스텝 | 기준 대비 처리량 | PyTorch 할당 피크 MiB |
|---|---:|---:|---:|
| 순정 수식 + 저메모리 대조군 | 73.039 | 1.00배 | 6,600 |
| Boost + 기본 어텐션 역전파 | 62.760 | 1.16배 | 6,576 |
| Boost + 최적화 어텐션 역전파 | 33.425 | 2.19배 | 6,576 |
| 위 설정 + FFN 출력 버퍼 재사용 | 31.112 | 2.35배 | 6,576 |
| 위 설정 + 압축 SiTU 직접 읽기 | 31.247 | 2.34배 | 6,576 |

가장 큰 차이는 어텐션 역전파 구현을 바꾼 두 실행에서 관측한 29.335초다. 기본 역전파 행은 메모리 계획용 workspace 계수가 36이고 다른 행은 22다. 실제 보관·전송량, 분리 수, 어텐션 보관 수는 동일했다. 표는 각 실행의 전체 루프 시간 차이로 커널만의 시간 측정은 아니다.

순정 수식에 스트리밍과 분리 체크포인트만 추가한 실행은 SiTU에서 메모리 부족으로 중단됐다. 표의 기준은 sd-scripts v0.12.2의 수식에 동일한 스트리밍과 분리 체크포인트, RMSNorm 재계산, SiTU 분할 처리, LoRA 임시 버퍼 재사용을 적용했다. 이 변경이 없는 순정과의 속도비는 계산하지 않았다.

## 압축 SiTU를 켰을 때의 추가 효과

같은 행 안에서 바뀐 것은 SiTU 입력 표현뿐이다. 두 열 모두 FFN 버퍼 재사용을 켰다. 6GiB에서는 압축 → BF16 → BF16 → 압축 순서로 실행했다.

| PyTorch 한도와 dQ 처리 | BF16 초/스텝 | 압축 초/스텝 | 압축 시 시간 변화 | 두 경로의 할당 피크 MiB |
|---|---:|---:|---:|---:|
| 7GiB, 24헤드 | 31.112 | 31.247 | +0.43% | 6,576 |
| 6GiB, 4헤드씩, 첫 비교 | 33.484 | 32.289 | −3.57% | 5,966 |
| 6GiB, 4헤드씩, 역순 | 33.458 | 32.329 | −3.38% | 5,966 |
| 6GiB 두 실행 평균 | 33.471 | 32.309 | −3.47% | 5,966 |

SiTU 입력의 압축 데이터는 원본보다 26.66% 작고 예외용 여유 공간을 포함한 버퍼는 18.75% 작았다. 전체 피크는 두 경로가 같았다. 한도와 dQ 처리 단위가 함께 바뀌었으므로 행 사이의 차이를 한도만으로 설명할 수 없다. 단기 비교에서 관측한 시간 차이가 장기 학습에서도 유지되는지는 검증하지 않았다.

## 6GiB 한도에서의 실제 저장

7GiB 할당 추적에서 전체 피크를 만든 지점은 어텐션 역전파의 쿼리 기울기(dQ) 누산 버퍼였다. 헤드별 내부 합산 순서를 유지한 채 한 번에 처리하는 헤드를 줄였다. 같은 CUDA 스트림에서 현재 그룹의 합산이 끝난 다음 그룹이 버퍼를 덮어쓴다.

~~~text
기존   [                  24헤드 1,143MiB                  ]
분할   [4헤드 190.5MiB] → 합산 → 같은 버퍼로 다음 4헤드 처리
~~~

버퍼 크기는 할당 형상 기준이다. 6GiB 한도에서는 일반 SiTU와 압축 SiTU 모두 짧은 검증을 통과했다. 별도로 압축 SiTU를 켜고 이미지 두 장을 세 번씩 학습해 저장했다.

| 항목 | 값 |
|---|---:|
| 업데이트와 학습기 기록 시간 | 6회, 208.17초 |
| SiTU 직접 읽기 횟수, 재계산 포함 | 순전파 504, 역전파 252 |
| SiTU 일반 경로로 복귀 | 0회 |
| PyTorch 할당 / 예약 피크 | 5,966 / 6,144MiB |
| 카드 전체 사용량 관측 피크, 250ms 간격 | 6,566MiB |
| 프로세스 최대 RSS | 25.71GiB |
| 활성값 RAM 풀 | 13GiB |
| 무압축 기준 epoch_ref13_r0과 저장된 LoRA 비교 | 이름과 텐서 바이트 756/756 일치 |

시스템 RAM 전체와 활성값 RAM 풀은 구분해야 한다. 16GB 카드에 PyTorch 한도를 설정했으며 물리적인 6GB 카드의 용량을 초과했다. 별도의 6GiB 비부스트 기준 실행은 없다.

## 로컬 재현

실험 디렉터리에서 실행한다. 실행 이름은 매번 새로 지정한다. 이 PC에서 사용한 장치 번호는 0이다. 기본 설정이나 공개 학습기는 변경하지 않았다.

~~~bash
export MOSS_RAM=13312 MOSS_KEEP=0 MOSS_ROUTE=a MOSS_CODEC=tile128 MOSS_SPLIT_REPLAY=1
export MOSS_DEVICE_STATS=1 MOSS_BWD=wide
MOSS_LIMIT=7168 MOSS_STOCK_STREAM=1 MOSS_NORM_CONTROL=1 MOSS_SLICED_CONTROL=1 MOSS_INPLACE_CONTROL=1 \
  bash run.sh 0 uhd_tiled stock 40 repro_control --audit 3
MOSS_LIMIT=7168 MOSS_SITU=packet bash run.sh 0 uhd_tiled boost 40 repro_packet7 --audit 3
MOSS_LIMIT=6144 MOSS_DQ_HEADS=4 MOSS_SITU=reuse bash run.sh 0 uhd_tiled boost 40 repro_dense6 --audit 3
MOSS_LIMIT=6144 MOSS_DQ_HEADS=4 MOSS_SITU=packet bash run.sh 0 uhd_tiled boost 40 repro_packet6 --audit 3
MOSS_LIMIT=6144 MOSS_DQ_HEADS=4 MOSS_SITU=packet MOSS_STATS=1 \
  bash run.sh 0 uhd_tiled boost 40 repro_save6 --epochs 1
~~~

7GiB Boost 실행에서 `MOSS_SITU=reuse`는 버퍼 재사용, `base`는 기본 설정이며 기본 어텐션 역전파는 `base`에 `--native-backward`를 추가한다. 할당 추적은 `MOSS_AUDIT_ALLOC=1`로 별도 실행한다.

## 검증 조건

- MOSS-Image Base BF16, 3840×2160, Rank와 Alpha 32, AdamW, 배치 1, 시드 42, 블록 전송 40개. 기존 타일 VAE 캐시와 텍스트 캐시 사용. 각 비교는 첫 업데이트를 제외한 다음 두 업데이트의 루프 시간이다. 모델 적재와 캐시 생성 시간은 제외했다.
- 비교 실행마다 손실·기울기 노름과 학습률을 세 번 확인했다. 첫 업데이트와 마지막 업데이트의 가중치, 기울기, AdamW, 난수 상태를 비교했다. 초기 호스트 난수 상태는 경로별로 달랐고 첫 배치부터 비교 지점에서 일치했다. 각 실행 마지막 매개변수 504개의 원시 바이트도 대조했다.
- [저메모리 계산 대조군](rs_moss/low_control.py) · [압축 SiTU](rs_moss/ops/packet_situ.py) · [dQ 분할](rs_moss/query.py) · [할당 추적](rs_moss/alloc_peak.py)
- [7GiB 결과](low7.json) · [6GiB 결과](low6.json) · [검증 코드 7GiB](verify_low7.py) · [검증 코드 6GiB](verify_low6.py) · [커널 비교](verify_packet_situ.py)
