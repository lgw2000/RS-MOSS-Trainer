# sd-scripts v0.13.1로 올리기 (선택)

기본 설치는 GPU 비트 일치를 확인한 **v0.12.2**를 그대로 사용합니다. 이 패치는 세 런타임(루트, `experiments/uhd`, `dual_gpu`)을 v0.13.1 (`88ff6b5`)로 바꿉니다. **GPU에서는 아직 실행하지 않았습니다.**

기존 `moss.patch`는 v0.13.1에도 오류 없이 적용되지만 실행하면 실패합니다.

- v0.12.3부터 `AttentionParams.seqlens`가 텐서에서 정수 리스트로 바뀌어 Boost의 첫 순전파가 중단됩니다.
- v0.13.0부터 블록 스왑 구현이 바뀌어 `Residency`를 만들 수 없고 `dual_gpu`의 두 패치도 적용되지 않습니다.

## 적용

저장소 루트에서 실행합니다. 설치기는 기존 `.runtime`을 덮어쓰지 않으므로 먼저 옮깁니다.

```bash
git switch -c sd-scripts-0.13.1
git apply experiments/sd-scripts-0.13.1/upgrade.patch
mv .runtime .runtime-0.12.2
python bootstrap.py
(cd experiments/uhd && mv .runtime .runtime-0.12.2 && python bootstrap.py)  # 사용하는 경우
(cd dual_gpu && mv .runtime .runtime-0.12.2 && python bootstrap.py)         # 사용하는 경우
```

## 확인한 것과 남은 것

| 항목 | 상태 |
|---|---|
| 세 런타임 설치와 패치 적용 | 확인 |
| CPU 테스트 (루트, UHD, 듀얼 GPU, 파인튜닝) | 통과 |
| 작은 MOSS 모델의 출력과 기울기, v0.12.2 패치본과 비교 | 48개 조건 모두 비트 일치 (CPU) |
| CUDA·Triton 경로, 비동기 블록 전송, 실제 학습 | **미확인** |

기본값으로 쓰기 전에 GPU에서 [순정과 가속 감사](../../docs/guide.md#내-데이터에서-비교)를 다시 실행하세요. UHD에서는 `stay`·`carry` 옵션을 켠 해시 비교도 필요합니다. 듀얼 GPU의 VAE 캐시는 sd-scripts 소스 해시를 키로 쓰므로 업그레이드 후 다시 만들어집니다.
