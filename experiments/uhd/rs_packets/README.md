# rs_packets

PyTorch CUDA 텐서용 임시 무손실 저장 모듈이다. 트레이너나 모델을 가져오지 않는다. 이 폴더의 상위 디렉터리를 Python 경로에 넣고 PyTorch와 Triton이 있는 환경에서 사용한다. 시험 환경은 Linux, PyTorch 2.14.0+cu130, Triton 3.8.0, NVIDIA CUDA다. 복원 커널에 PTX 명령이 들어 있다.

```python
import torch
from rs_packets import TensorStore, saved_tensors

store = TensorStore(workspace=16 << 20)
x = torch.randn(257, 3072, dtype=torch.bfloat16, device=store.device)
packet = store.pack(x, host=True)
y = store.unpack(packet)
assert torch.equal(x.view(torch.int16), y.view(torch.int16))
print(packet.nbytes, packet.stored)

x.requires_grad_()
with saved_tensors(store, budget=64 << 20, host=True) as stats:
    loss = x.square().float().mean()
loss.backward()
print(stats)
```

## 저장과 복원

```text
연속 텐서 값 → 작업 공간 단위 분할 → 128개씩 부호·가수 보존
                                      ├─ 지수 7단계 + 예외 원본
                                      └─ 크기 이득 없으면 원본
                 VRAM 또는 고정 RAM ← 바이트와 조각별 형식 정보
                                      ↓
                        같은 dtype과 shape의 새 연속 텐서
```

| 입력 | 처리 |
|---|---|
| BF16 | 타일당 184바이트 + 예외당 1바이트 |
| FP16 | 타일당 232바이트 + 예외당 1바이트 |
| 끝에 남은 128개 미만의 값, 그 외 지원되는 일반 dtype | 원본 바이트 복사 |
| 비연속 입력 | 논리값을 연속 배치로 복사. stride·뷰 공유·계산 그래프는 보존하지 않음 |

압축 이득은 작업 공간으로 나눈 조각 단위로 판정한다. 타일 위치가 실행마다 달라도 복원한 비트는 같다. 프로세스 내부 임시 버퍼이므로 파일 포맷으로 쓰지 않는다.

- 한 CUDA 스트림당 저장소 하나를 사용한다. 다른 스트림에서 복원하려면 같은 장치의 해당 스트림에서 별도 저장소를 만든다. 복원 시 준비 이벤트를 기다린다.
- `budget`은 한 번의 순전파에서 훅이 보관한 페이로드 상한이다. 작업 공간, 원본으로 통과한 텐서, 할당기 여유분, 복원 결과는 별도다. `TensorStore.pack`을 직접 호출할 때 총 보관량은 호출자가 관리한다.
- 훅은 변경하지 않는 연속 BF16·FP16 활성값의 1차 역전파용이다. 저장 훅은 PyTorch의 기본 변경 검사를 대체한다. 저장한 값에 제자리 연산을 하거나 다른 저장 훅·체크포인팅과 중첩하지 않는다. `select`로 상주 가중치 등을 제외할 수 있다.
- 공통 API는 압축 길이 확인 때 조각마다 동기화한다. MOSS는 같은 코덱과 `Chunk`를 직접 사용하며 전용 버퍼와 이벤트로 전송을 겹친다. MOSS의 체크포인트 경로에 일반 훅을 추가하지 않는다.

상위 폴더에서 GPU 하나만 보이도록 설정하고 `CUBLAS_WORKSPACE_CONFIG=:4096:8`로 `python verify_tensor.py /tmp/rs-snapshot.json`, `python verify_saved_tensors.py /tmp/rs-hooks.json`을 실행하면 모델 없이 검증할 수 있다.

## BF16 행렬곱 실험

[gemm.py](gemm.py)의 `Projection`은 동결 가중치의 순전파를 비교하는 실험 도구다. `Weight.pack`은 압축할 수 없는 가중치를 거부한다. `run`은 압축한 기본 투영값, 레이아웃, LoRA를 더한 값을 반환한다. 출력 압축에 실패하면 기본 투영값을 다시 계산해 원본 바이트와 `None`을 반환한다. 반환 버퍼는 다음 호출 전에 소비해야 한다. 자동 미분은 등록하지 않았다.

[실측과 실행법](../PROJECTION.md)에서 별도로 설명한 MOSS 학습 옵션은 기존 행렬곱과 후처리를 다른 CUDA 스트림에서 실행한다.
