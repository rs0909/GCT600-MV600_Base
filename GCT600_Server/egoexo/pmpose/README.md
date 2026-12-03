# 가림 아래 착용자 2D 관절점 다시 잡기 — EgoExoMoCap 의 `vitpose_kp` 를 대신하는 단계

## 1. 이 단계가 하는 일

EgoExoMoCap 의 EgoNet 이 머리 신호로 낸 거친 몸 22 관절을 관찰 카메라 그림에 비춘다.  
다른 사람의 더 가까운 뼈 둘레 캡슐 안에 비치는 착용자 관절은 프롬프트에서 뺀다.  
남은 점으로 SAM-pose2seg 가 착용자 마스크를 내고, PMPose-b 가 그림과 마스크로 COCO-17 점을 낸다.  
COCO-17 점을 EgoExoMoCap 의 13 점 차례로 바꿔, EgoExoMoCap 의 2D 입력 `vitpose_kp` 를 대신한다.  
EgoExoMoCap 의 가중치와 다른 입력은 그대로다.

![모식도](fig_pmpose_schematic.png)

[fig_pmpose_schematic.png](fig_pmpose_schematic.png) — 주황이 더한 단계, 회색이 그대로인 부분이다.

## 2. 파일

- [vitpose_kp_pmpose.py](vitpose_kp_pmpose.py) — 함수 `vitpose_kp_pmpose()` 와 모델을 만드는 `load_models()`
- [check_example.py](check_example.py) — 붙인 뒤 실험 값과 견주는 예제
- [example_frames.npz](example_frames.npz) — 예제 프레임 넷의 입력 배열과 실험이 낸 기대 출력
- [fig_pmpose_schematic.png](fig_pmpose_schematic.png) — 논문 Figure 3 모식도

## 3. 끼우는 자리

이 단계는 프레임마다 `vitpose_kp` 13 점 한 벌을 바꾼다.  
EgoExoMoCap 은 `vitpose_kp` 를 빛줄기 `exo_rays` 로 바꿔 모델에 넣는다.  
그래서 `_compute_exo_rays()` 를 부르기 전에 `vitpose_kp[t]` 를 이 함수의 출력으로 바꿔 넣으면 된다.

공개 EgoExoMoCap 의 자리 — 커밋 `99576ed5805d3b81b59e60ec26b809210364bafa`
- [data_loaders/dataset_nymeria.py 406줄](https://github.com/eth-siplab/EgoExoMoCap/blob/99576ed5805d3b81b59e60ec26b809210364bafa/data_loaders/dataset_nymeria.py#L406) — `vitpose_egonet.npz` 에서 `vitpose_kp` 를 읽는다.
- [같은 파일 418–423줄](https://github.com/eth-siplab/EgoExoMoCap/blob/99576ed5805d3b81b59e60ec26b809210364bafa/data_loaders/dataset_nymeria.py#L418-L423) — 그 값을 `_compute_exo_rays()` 에 넘긴다.
- [같은 파일 147–196줄](https://github.com/eth-siplab/EgoExoMoCap/blob/99576ed5805d3b81b59e60ec26b809210364bafa/data_loaders/dataset_nymeria.py#L147-L196) — `_compute_exo_rays()` 가 `vitpose_kp` 를 빛줄기로 바꾼다.
- [data_prep/shared/rerun_vitpose_dino_egonet_bbox.py 103–123줄](https://github.com/eth-siplab/EgoExoMoCap/blob/99576ed5805d3b81b59e60ec26b809210364bafa/data_prep/shared/rerun_vitpose_dino_egonet_bbox.py#L103-L123) — ViTPose 가 `bbox_xyxy` 상자로 잘라 `vitpose_kp` 를 내는 자리. 이 함수도 같은 상자로 자른다.

바꾸는 프레임은 `bbox_valid` 가 True 인 프레임 모두다.  
13 점을 모두 바꾼다.  
함수가 `flag` 를 돌려주면 `vitpose_kp` 를 그대로 둔다 — 실험이 그렇게 했다.

프레임 맞춤에 주의한다.  
EgoNet 출력의 줄 r 은 관찰 카메라 프레임 r + 1 이다.  
- [extract_egonet_bboxes.py 140–142줄](https://github.com/eth-siplab/EgoExoMoCap/blob/99576ed5805d3b81b59e60ec26b809210364bafa/data_prep/shared/extract_egonet_bboxes.py#L140-L142) 과 [179–183줄](https://github.com/eth-siplab/EgoExoMoCap/blob/99576ed5805d3b81b59e60ec26b809210364bafa/data_prep/shared/extract_egonet_bboxes.py#L179-L183) 이 이렇게 맞춘다.
- 실험도 프레임 t 에 EgoNet 줄 t − 1 을 썼다.

## 4. 입력과 출력

`vitpose_kp_pmpose(frame_rgb, wearer_joints, others_joints, K, T_dev_cam, head_pos, head_R, bbox_xyxy, vitpose_kp, models)`

입력 — 모두 같은 관찰 카메라 프레임 t 의 값

| 이름 | 모양 | 뜻 |
|---|---|---|
| `frame_rgb` | (H, W, 3) uint8 | 관찰 카메라 그림, RGB. ViTPose 에 넣는 그림과 같은 것 |
| `wearer_joints` | (22, 3) | 착용자 EgoNet 관절. 세계 좌표, m. SMPL-H 22 관절 차례 |
| `others_joints` | (22, 3) 의 목록 | 다른 방문자마다 EgoNet 관절. 같은 꼴 |
| `K` | (3, 3) | `observer_K` — 관찰 카메라 내부값, px |
| `T_dev_cam` | (4, 4) | `observer_T_dev_cam` — 관찰자 장치에서 카메라로 |
| `head_pos` | (3,) | `observer_head_pos[t]` — 관찰자 장치 자리, 세계 좌표 m |
| `head_R` | (3, 3) | `observer_head_R[t]` — 관찰자 장치 회전, 세계 좌표 |
| `bbox_xyxy` | (4,) | `bbox_egonet.npz` 의 `bbox_xyxy[t]`, px |
| `vitpose_kp` | (13, 2) | 그 프레임의 ViTPose 13 점, px |
| `models` | | `load_models()` 가 낸 것 |

세계 좌표는 관찰자 값 `observer_head_pos` 와 EgoNet 관절이 같은 좌표계여야 한다.  
카메라 자세는 `_compute_exo_rays()` 169–170줄과 같은 식이다 — `R_wc = head_R @ T_dev_cam[:3, :3]`, `t_wc = head_R @ T_dev_cam[:3, 3] + head_pos`.  
세계 점 X 는 `(X - t_wc) @ R_wc` 로 카메라 좌표가 되고, `K` 로 화면에 비춘다.  
화면 좌표는 x 가 오른쪽, y 가 아래, 단위 px 다.

출력 — dict

| 이름 | 모양 | 뜻 |
|---|---|---|
| `vitpose_kp` | (13, 2) | EgoExoMoCap 에 넣을 값. 입력 `vitpose_kp` 와 같은 dtype |
| `score13` | (13,) 또는 None | PMPose 점수. 실험은 EgoExoMoCap 에 넣지 않았다 |
| `flag` | None 또는 글자 | None 이면 바꿨다. 아래 셋이면 입력 `vitpose_kp` 를 그대로 돌려준다 |
| `keep22` | (22,) bool | 프롬프트로 남긴 착용자 관절 |

`flag` 의 값
- `no_prompt` — 모든 착용자 관절이 다른 사람 뒤라 프롬프트가 없다. 실험 26,596 프레임 가운데 274 프레임.
- `empty_mask` — 상자 안 SAM-pose2seg 마스크가 비었다. 실험에서 2 프레임.
- `degenerate_crop` — 화면 안으로 자른 상자가 1 px 이하다. ViTPose 도 건너뛰는 프레임이다. 실험에서 0 프레임.

13 점 차례와 COCO-17 대응 — EgoExoMoCap [vitpose_predictor.py 33–42줄](https://github.com/eth-siplab/EgoExoMoCap/blob/99576ed5805d3b81b59e60ec26b809210364bafa/data_prep/shared/vitpose_predictor.py#L33-L42) 의 `COCO_TO_PAPER13`

| 13 점 | 이름 | COCO-17 번호 | COCO 이름 |
|---|---|---|---|
| 0 | Head | 0 | nose |
| 1 | L_Shoulder | 5 | left_shoulder |
| 2 | R_Shoulder | 6 | right_shoulder |
| 3 | L_Elbow | 7 | left_elbow |
| 4 | R_Elbow | 8 | right_elbow |
| 5 | L_Wrist | 9 | left_wrist |
| 6 | R_Wrist | 10 | right_wrist |
| 7 | L_Hip | 11 | left_hip |
| 8 | R_Hip | 12 | right_hip |
| 9 | L_Knee | 13 | left_knee |
| 10 | R_Knee | 14 | right_knee |
| 11 | L_Ankle | 15 | left_ankle |
| 12 | R_Ankle | 16 | right_ankle |

PMPose 는 23 점을 내고, 앞 17 점이 COCO 차례다.

## 5. 설치

실험 환경에서 확인한 판이다.
- Python 3.10
- torch 2.1.2+cu121, torchvision 0.16.2+cu121
- mmcv 2.1.0, mmengine 0.10.7, mmdet 3.3.0
- numpy 1.25.1, opencv-python 4.9.0.80, pycocotools 2.0.11, PyYAML 6.0.4, hydra-core 1.3.8, iopath 0.1.10
- bbox-mask-pose 2.0.0 — [BBoxMaskPose](https://github.com/MiraPurkrabek/BBoxMaskPose) 커밋 `49a070a6f8396147323b1c4959474077dbe2ce8e` 를 받아 `pip install -e .` 로 깔았다.

`load_models()` 는 설치한 `bboxmaskpose` 패키지 폴더에서 `bboxmaskpose/configs/bmp_v2.yaml` 을 찾는다.  
`pip install -e` 가 아니면 `load_models(bmp_root=<BBoxMaskPose 폴더>)` 로 넘긴다.

가중치는 zip 에 없다.  
처음 부를 때 아래 공식 주소에서 torch hub 캐시로 저절로 받는다.
- SAM-pose2seg — https://huggingface.co/vrg-prague/BBoxMaskPose/resolve/main/SAM-pose2seg_hiera_b%2B.pt — `bmp_v2.yaml` 의 `sam2_checkpoint`
- PMPose-b — https://huggingface.co/vrg-prague/BBoxMaskPose/resolve/main/PMPose/PMPose-b-1.0.0.pth — `pmpose/api.py` 의 `PRETRAINED_URLS`

부를 때 `UserWarning: No module named 'sam2'` 와 「Skipping the post-processing step」 이 찍힌다.  
SAM 2 의 C 확장이 없어 마스크 뒤처리를 건너뛴다는 뜻이다.  
실험도 같은 경고를 내며 돌았으니, 실험과 같게 하려면 그대로 둔다.

## 6. 고려할 점

**다른 방문자의 몸이 있어야 가림을 다룬다.**  
프롬프트에서 빼는 일은 `others_joints` 가 있을 때만 일어난다.  
헤드셋 두 대가 함께 돌아야 효과가 있다.  
한 대면 가림 없는 프레임과 같아지고, 그때의 오차 차이는 측정에서 잡히지 않았다.  
부스 논문은 헤드셋 두 대 동시 사용을 partial 로 적었다.

**다른 방문자의 몸은 방문자마다 EgoNet 을 돌려 얻는다.**  
실험은 다른 사람마다 그 사람의 머리 신호로 one-point EgoNet 을 따로 돌렸다.  
착용자와 같은 모델, 같은 96 프레임 창이다.  
관찰자 자신의 몸은 넣지 않았다 — 부스에서는 벽 웹캠이라 해당 없다.

**EgoNet 몸의 머리를 어디에 맞추나.**  
실험은 EgoNet 이 낸 22 관절을 통째로 옮겨, 머리 관절 15 번을 정답 머리 관절 위치에 맞췄다.  
부스에는 정답이 없으니, Quest 머리 위치에 고정 오프셋을 더한 머리 관절 위치로 대신해야 한다.  
부스 논문의 오프셋은 눈에서 약 8 cm 아래, 8 cm 뒤이고 머리와 함께 돈다.  
이 대신하기는 시험하지 않았다.

**관찰 카메라가 달랐다.**  
실험의 관찰 카메라는 EgoHumans 의 Aria 안경이었다.  
부스 벽 웹캠으로는 시험하지 않았다.  
웹캠 값을 EgoExoMoCap 관찰자 꼴 `observer_K`, `observer_T_dev_cam`, `observer_head_pos`, `observer_head_R` 로 맞춰 넣어야 한다.  
고정 웹캠이면 `observer_head_pos` · `observer_head_R` 은 모든 프레임에서 같은 값이다.  
실험 데이터의 `observer_head_R` 에는 회전에 균일한 배율 약 1.017 이 곱해져 있었다.  
그래서 캡슐 반지름은 실제로는 약 0.10 / 1.017 m 로 계산됐다.  
웹캠을 순수 회전으로 넣으면 이 배율은 1 이다.

**시간이 든다.**  
실험은 RTX 4090 에서 프레임당 0.125 초가 들었다 — SAM-pose2seg 와 PMPose 를 합쳐서.  
96 프레임 창이면 한 사람당 약 12 초다.  
4090 에서도 지금 B 가 나오는 찍은 뒤 2.4–2.8 초보다 길다.  
부스의 TITAN Xp 에서는 재 보지 않았다.  
가림이 있는 프레임에만 돌리는 선택지도 있지만, 측정하지 않은 설정이다.  
측정한 설정은 `bbox_valid` 프레임 모두를 바꾸는 것이다.

**`CAPSULE_M = 0.10` 은 따로 맞추지 않은 값이다.**  
실험 그림 코드에서 정한 값을 그대로 썼고, 측정은 이 값으로 했다.  
값을 바꾸면 빠지는 관절 수가 크게 바뀐다.

**측정값.**  
EgoHumans 03_fencing, one-point EgoExoMoCap, 22 관절 MPJPE 의 개선 비율이다.
- 가림 프레임 1,686 개 — 11.114 cm 에서 10.681 cm, 3.89 %
- 모든 견줌 프레임 23,834 개 — 10.646 cm 에서 10.598 cm, 0.44 %. 차이의 95 % 구간은 시간 덩어리로 뽑으면 0 을 품지 않고, pair-seq 덩어리로 뽑으면 0 을 품는다.
- 가림 없는 프레임 22,148 개 — 10.610 cm 에서 10.592 cm, 0.17 %. 차이의 95 % 구간이 0 을 품어 차이가 잡히지 않았다.

**라이선스.**  
BBoxMaskPose 는 GPL-3.0 이다.  
이 zip 에는 그 코드를 한 줄도 넣지 않았고, 따로 설치한 패키지를 부르기만 한다.  
부스 코드에 넣어 나눠 줄 때의 조건은 팀이 확인한다.  
EgoExoMoCap 은 MIT 이다.

**그림 채널.**  
실험은 cv2 로 읽은 BGR 그림을 SAM-pose2seg 와 PMPose 에 그대로 넘겼다.  
이 함수는 RGB 를 받아 안에서 BGR 로 뒤집어 같은 그림을 넘긴다.  
BGR 를 가진 쪽이면 RGB 로 바꿔 넘긴다.

## 7. 붙인 뒤 확인

`example_frames.npz` 에 프레임 넷이 있다.  
모두 EgoHumans `03_fencing_001_fencing` 이다.

| 프레임 | 뜻 |
|---|---|
| `__waria01_oaria03:441` | 가림 프레임. 착용자 관절 8 개가 다른 사람 뒤. 남긴 관절 14 개 |
| `__waria01_oaria03:509` | 가림 프레임. 18 개가 다른 사람 뒤. 남긴 관절 4 개 |
| `__waria01_oaria03:300` | 가림 없는 프레임. 남긴 관절 22 개 |
| `__waria03_oaria01:110` | `no_prompt` 프레임. 남긴 관절 0 개 |

npz 의 열쇠는 `c<번호>:<이름>` 이다 — 입력은 위 4 절의 이름, 기대 출력은 `expected_vitpose_kp`, `expected_keep22`, `expected_flag`.  
관찰 카메라 그림은 넣지 않았다 — EgoHumans 의 재배포 조건을 찾지 못했다.

```bash
python check_example.py                                     # 기하만 — 그림과 모델 없이
python check_example.py --video-root <폴더> --device cuda   # 전부 — <폴더>/<pair>/observer_full.mp4
```

`--video-root` 는 EgoExoMoCap 이 EgoHumans 에서 뽑은 one-point 데이터 폴더다.

맞게 붙었으면
- 모든 프레임에서 「기하 같음 True」 다. 이 부분은 실험과 비트까지 같아야 한다.
- `flag` 가 기대와 같다.
- 「기대 출력과 px 차이」 가 아래 우리가 잰 값과 같은 크기다. 문턱은 따로 정하지 않았다.

우리가 CPU 로 잰 차이 — 실험은 GPU 로 돌았다
- 441 — 최대 0.075 px
- 509 — 최대 0.002 px
- 300 — 최대 0.035 px
- 110 — 0 px

이 값들은 바꾸기 전 `vitpose_kp` 와의 차이인 최대 147 px, 109 px, 4 px 에 견주면 아주 작다.
