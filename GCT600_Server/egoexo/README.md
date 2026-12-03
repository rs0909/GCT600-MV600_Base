# EgoExoMoCap 추론 서버 (포토부스 3단계)

찰칵 → `photobooth.app`이 Quest 머리 궤적(+카메라 프레임)을 이 서버로 보냄 → EgoExoMoCap이 전신 자세 추론
→ relay `photo` 채널 → Unity `PhotoPoseReceiver`가 MediaPipe 결과 옆에 나란히 표시.

```
photobooth.app (conda: mv600)  --HTTP-->  egoexo.server (conda: egoexomocap, GPU)
   찰칵 앞 2.9 s ~ 뒤 0.3 s 의              모델은 시작할 때 한 번만 GPU에 올림
   Quest 머리 + 웹캠 프레임
```

## 모델
- `options/test_egohumans_syn_tracker_1pt.yaml` (머리만 입력, 96프레임 = 30 fps에서 3.2초 창).
- "syn tracker" 모델을 쓰는 이유: 머리 입력이 SMPL-H 머리 관절의 좌표축(왼쪽·위·앞)으로 정의되어 있어 Quest
  머리 자세에서 그대로 만들 수 있음 (Aria 안경의 장치 좌표축은 Quest와 달라서 "real tracker" 모델은 맞추기 어려움).
- Exo(카메라) 부분은 선택: 카메라 위치 보정 + ViTPose + DINOv3가 모두 있어야 켜짐. 없으면 머리만으로 추론.

## 설치 (한 번)
저장소: `Desktop/MV600/EgoExoMoCap` (이 프로젝트 옆). conda 환경 `egoexomocap` (Python 3.10, PyTorch cu126).

직접 받아야 하는 파일 (라이선스 때문에 자동 다운로드 불가):

| 파일 | 받는 곳 | 놓을 곳 (저장소 기준) |
|---|---|---|
| **SMPL-H** (필수) | https://mano.is.tue.mpg.de 가입 → Downloads → "Extended SMPL+H model" | `third_party/body_models/smplh/neutral/model.npz` (male, female도 같은 구조) |
| **모델 가중치** (필수) | 저장소 README의 Google Drive | `model_zoo/egohumans_syn_tracker_1pt/model.pth` |
| DINOv3 ViT-B/16 (exo용) | https://github.com/facebookresearch/dinov3 의 다운로드 신청 (Meta 승인 메일) | `third_party/dinov3_repo/checkpoints/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth` |
| ViTPose (exo용) | 자동으로 받아 둠 | `third_party/vitpose_hf/vitpose-base-simple/` |

## 실행
```
# 터미널 1
python avatar_relay.py
# 터미널 2
conda activate egoexomocap
cd GCT600_Server
python -m egoexo.server            # "Listening on http://127.0.0.1:5070"
# 터미널 3
conda activate mv600
cd GCT600_Server
python -m photobooth.app
```
- Quest가 머리 자세를 `head-A`(두 번째 Quest는 `head-B`)로 보내고 있어야 함. 없으면 로그에
  "no Quest head samples in this shot"이 나오고 MediaPipe 결과만 표시됨.
- 서버를 다른 PC(GPU)에서 돌리려면 그 PC에서 `--host 0.0.0.0`, 부스의 `config.json` → `egoexomocap.url`을 그 주소로.

## 카메라 위치 보정 (exo를 쓸 때만)
```
python -m photobooth.calibrate_pose     # Quest 쓴 사람이 20초 동안 부스 안을 천천히 돌아다님
```
`camera.json`에 웹캠의 위치·방향(`pose_calibrated: true`)이 저장됨. 렌즈 값은 먼저 `calibrate_camera.py`로 재면 더 정확.

## 설정 (`photobooth/config.json`)
- `quest_window`: 찰칵 앞뒤로 모으는 시간 (앞 3.2 s, 뒤 0.4 s).
- `egoexomocap.after`: 모델 창이 찰칵 뒤 몇 초에서 끝나는지 (0.3 s). 
- `egoexomocap.floor_y`: 기준 공간의 바닥 높이 (Quest Floor 기준이면 0).
- `egoexomocap.label_slots`: 카메라 보정 없이 Quest가 두 대일 때 누가 어느 Quest를 썼는지 (`P0` = 화면 왼쪽).

## Unity
`PhotoPoseReceiver`
- `refinedDisplay = SideBySide`: EgoExoMoCap 결과(하늘색)가 MediaPipe 결과 옆(`refinedOffset`, 기본 오른쪽 1 m)에 섬.
- `Replace`: 예전처럼 덮어씀.
