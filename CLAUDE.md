# RS-MOSS-Trainer: GPU 서버에서 화풍 LoRA 학습하기

사용자와는 한국어로 대화하세요. 목적은 이미지 1만 장 이상으로 MOSS-Image-Base 화풍 LoRA를 학습하는 것이고, 빌린 RTX PRO 6000 Blackwell(96GB) 한 장을 씁니다. 대여 비용이 시간당 나가므로 GPU를 놀리지 마세요.

이 저장소를 고치는 작업이 아니라 **학습을 준비하거나 돌려 달라는 요청**이면 아래 순서를 따르세요. 모든 명령은 `experiments/uhd`에서 실행합니다. 저장소 루트의 `train.py`는 1K 전용이라 쓰지 않습니다.

## 순서

1. **설치**: `bash setup.sh && source .venv/bin/activate`. 빠진 도구가 있으면 이름을 알려주고 멈춥니다. 여러 번 실행해도 됩니다.
2. **경로**: 인스턴스를 지워도 남는 볼륨에 두세요.
   ```bash
   export MOSS_RUNS=/영구볼륨/style MOSS_MODELS=/영구볼륨/models
   ```
   `MOSS_MODELS` 안에 필요한 파일:
   - `diffusion_models/moss_image_base_bf16.safetensors`
   - `text_encoders/qwen3.5_9b_int8_convrot.safetensors`
   - `vae/flux2-vae.safetensors`
   - `tokenizer/` (Hugging Face `OpenMOSS-Team/MOSS-Image-Base`의 `tokenizer` 폴더)

   앞의 세 개는 ComfyUI용 단일 파일입니다. 없으면 `.runtime/stock/docs/moss_image_train_network.md`의 다운로드 안내를 보세요. 출처가 불확실하면 사용자에게 확인하세요.
3. **데이터**: `examples/style-2560.toml`을 `$MOSS_RUNS/custom.toml`로 복사하고 `image_dir`를 고칩니다. 캐시가 이미지 폴더에 쌓이므로 쓰기 가능하고 여유가 있어야 합니다.
4. **점검**: 몇 분이면 끝납니다. ✗는 해결해야 하고, ⚠는 사용자에게 전하세요.
   ```bash
   python tune.py --schedule 2560:75%,3072:25% --rank 512 --check
   ```
5. **전체 테스트**: 같은 명령에서 `--check`만 뺍니다. 모델을 10번 넘게 불러오므로 오래 걸립니다. 백그라운드로 돌리고 끝나면 `report.md`를 읽으세요.
6. **보고**: 고른 설정, 1에포크 시간, 캐시 생성 시간, 예상 요금(시간당 요금은 사용자에게 확인), 8비트 행렬곱을 켜면 줄어드는 시간을 알려주세요.
7. **학습**: 사용자가 시작하라고 하면 `report.md`에 적힌 `train.sh`를 `tmux`나 `nohup`으로 돌립니다. 테스트 후 바로 시작해도 된다고 미리 허락했다면 5번에 `--go --max-hours <허용 시간>`을 붙이세요.

## 사용자가 정한 값은 고정

**아래 값은 사용자가 이미 정했습니다. 절대 바꾸지 마세요.** 느리거나, 메모리가 모자라거나, 테스트가 실패하거나, 더 나은 값이 있어 보여도 마찬가지입니다. 이유와 대안을 알리고 사용자가 정하게 하세요.

| 고정 값 | |
|---|---|
| 해상도 `--schedule` | `2560:75%,3072:25%` |
| 랭크 `--rank` | `512` |
| 모델, 데이터 | MOSS-Image-Base, 사용자가 준 이미지와 캡션 전부 |

- **최적화를 이유로 해상도를 낮추지 마세요.** 1024를 비롯해 2560, 3072가 아닌 해상도를 섞거나, 비율을 옮기거나, `--crop`을 켜거나, 이미지를 미리 줄이는 것 모두 안 됩니다. 문서에 있는 1024 혼합 예시는 이 사용자의 설정이 아닙니다.
- 최적화는 학습 결과가 순정과 같은 속도 설정(`--big-vram` 등)에서만 합니다. 그 선택은 `tune.py`가 합니다.
- 명령에 적은 학습 값은 `$MOSS_RUNS/fixed.json`에 저장되어 고정됩니다. 다른 값을 주면 `tune.py`가 멈춥니다. `--change-fixed`는 **사용자가 그 값을 바꾸라고 직접 말했을 때만** 쓰고, `fixed.json`을 손으로 고치거나 지우지 마세요.
- 사용자가 대화에서 다른 값(학습률, 알파, 에포크 등)을 말하면 명령에 추가해 함께 고정하세요. 말하지 않은 값은 명령에 적지 말고, 기본값을 썼다고 알려주세요.
- 학습은 `tune.py`가 만든 `train.sh`로만 시작하세요. 값을 바꾼 `run.sh` 명령을 따로 만들지 마세요.
- 이미지를 빼거나 크기를 바꾸거나 캡션을 고치지 마세요. 깨진 파일은 목록을 알리고 물어보세요.

아직 정하지 않은 값의 기본값:

| 값 | 기본값 | 참고 |
|---|---|---|
| `--epochs` | 1 | 끝난 뒤 재개해서 늘릴 수 있음 |
| `--lr`, `--alpha` | 0.0001, 랭크와 같음 | |
| `--noise-levels` | `pretrain` | MOSS 사전학습과 같은 노이즈 분포. 원래 학습기의 기본은 `sigmoid` |
| `--background` | 없음 | 점검에서 투명 이미지가 나오면 `white`를 권하고 사용자에게 확인 |
| `--allow-lossy` | 끔 | 8비트 행렬곱. 학습 결과가 달라짐 |

랭크 512는 시스템 RAM 128GB를 권하며, 이 학습기에서 랭크 64를 넘겨 확인한 기록은 없습니다. 실패하면 낮추지 말고 이유를 보고하세요.

## 학습 중

- 로그 `logs/<이름>.log`, 스텝별 기록 `$MOSS_RUNS/<이름>/stream.jsonl`, GPU `nvidia-smi dmon -s pu`
- `stream.jsonl`의 `local`이 `null`이면 RAM이 모자라 재계산하는 느린 경로입니다.
- 약 1시간마다 LoRA와 재개용 상태를 저장합니다. 끊기면 `train.sh`를 복사해 새 이름으로 바꾸고 `--resume <상태 폴더>`를 붙이세요. 상태 폴더는 `$MOSS_RUNS/<이름>/moss_lora-step########-state`이고 `--schedule`과 데이터는 같아야 합니다.
- 구간의 앞은 낮은 해상도이므로 에포크 끝의 LoRA로 품질을 판단하세요.

## 지킬 것

- 이미지, 모델, 캐시, 이전 실행을 지우기 전에는 내용을 보고 사용자에게 확인하세요. `$MOSS_RUNS/tune*`은 테스트가 만든 폴더라 보고 후 지워도 됩니다.
- 테스트가 실패하면 이유를 그대로 알리세요. 검사를 끄거나 건너뛰어 통과시키지 마세요.
- 이 카드에서 실행된 기록이 없습니다. 문서의 시간은 추정치이니 `report.md`의 측정값을 우선하세요.

자세한 설명: [experiments/uhd/STYLE_3K.md](experiments/uhd/STYLE_3K.md)
