"""관찰 카메라 한 프레임에서 착용자의 13 점을 SAM-pose2seg 마스크와 PMPose 로 다시 내어, EgoExoMoCap 의 2D 입력 vitpose_kp 한 프레임을 대신한다.

실험 MVE04-generalize-c 의 variant 2_vitpose_kp_pmpose_all 이 프레임마다 한 일을 그대로 옮겼다.
  1. 착용자와 다른 방문자의 EgoNet 관절 22 개를 관찰 카메라에 비춘다.
  2. 다른 방문자 뼈 마디 둘레 캡슐 안에 비치고 그 사람보다 먼 착용자 관절은 뺀다. 남은 점이 positive point 다.
  3. positive point 를 모두 label 1 로 SAM-pose2seg 에 넣어 착용자 마스크를 낸다.
  4. EgoExoMoCap 이 ViTPose 에 넣는 것과 같은 상자 bbox_xyxy 로 그림과 마스크를 잘라 PMPose-b 에 넣는다.
  5. PMPose 23 점의 앞 17 점 (COCO 차례) 에서 13 점을 고른다.
  - positive point 가 없으면 no_prompt, 상자 안 마스크가 비면 empty_mask, 잘린 상자가 1 px 이하면 degenerate_crop 이고,
    셋 다 vitpose_kp 를 그대로 돌려준다. 실험도 그 프레임은 vitpose_kp 를 그대로 두었다.

BBoxMaskPose (GPL-3.0) 의 코드는 이 파일에 없다. 따로 설치한 bboxmaskpose · pmpose 패키지를 import 해 부르기만 한다.
"""
from pathlib import Path

import numpy as np

# 캡슐 반지름 (m). 실험이 쓴 값 그대로다 — 실험 그림 코드 intermediate_fig.py 96줄, MVE04-generalize-c.py 23줄.
# 그 줄의 주석대로 따로 맞춘 값이 아니다. 측정은 이 값으로 했다.
CAPSULE_M = 0.10
# SMPL-H 첫 22 관절의 부모. 실험은 SMPLH_NEUTRAL.npz 의 kintree_table[0][:22] 를 읽었다 (MVE04-generalize-c.py 402줄).
# 그 파일을 넣지 않으려고 값을 옮겨 적었다. 0 번의 부모는 쓰지 않는다 — prompt_points() 는 1 번부터 돈다.
SMPLH_PARENTS22 = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
# EgoExoMoCap data_prep/shared/vitpose_predictor.py 33줄 COCO_TO_PAPER13 과 34–42줄 PAPER_KEYPOINT_NAMES.
COCO_TO_PAPER13 = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
KEYPOINT13 = ["Head", "L_Shoulder", "R_Shoulder", "L_Elbow", "R_Elbow", "L_Wrist", "R_Wrist",
              "L_Hip", "R_Hip", "L_Knee", "R_Knee", "L_Ankle", "R_Ankle"]


def camera(T_dev_cam, head_pos, head_R):
    """세계 → 관찰 카메라 R_wc · t_wc. 실험 intermediate_fig.py 173–177줄 camera() 의 식.

    EgoExoMoCap dataset_nymeria.py 169–170줄 _compute_exo_rays() 의 R_w_cam · t_w_cam 과 같은 식이다.
    """
    R_wc = np.asarray(head_R, np.float64) @ np.asarray(T_dev_cam, np.float64)[:3, :3]
    t_wc = np.asarray(head_R, np.float64) @ np.asarray(T_dev_cam, np.float64)[:3, 3] + np.asarray(head_pos, np.float64)
    return R_wc, t_wc


def project(X, K):
    """카메라 좌표 X (..., 3) → 화면 좌표 (..., 2). K 를 곱하고 셋째 값으로 나눈다 — 실험이 부른 occlusion.py project()."""
    p = X @ K.T
    return p[..., :2] / p[..., 2:3]


def prompt_points(uw, zw, uo, zo, parents, rad_m, f):
    """착용자 관절마다 남기나 — 실험 intermediate_fig.py 203–216줄 prompt_points() 그대로.

    uw (22, 2) · zw (22,) 착용자 화면 자리와 카메라 z, uo · zo 다른 방문자 한 명의 같은 값.
    다른 방문자 뼈 마디 (부모–자식 화면 선분) 둘레 캡슐 안에 비치고, 그 자리 다른 방문자 깊이보다 멀면 뺀다.
    캡슐 반지름 px = f · rad_m / 그 자리 깊이.
    """
    drop = np.zeros(len(uw), bool)
    for j in range(1, 22):
        a, b = parents[j], j
        d = uo[b] - uo[a]
        s = np.clip(((uw - uo[a]) @ d) / (d @ d), 0, 1)
        z = zo[a] + s * (zo[b] - zo[a])
        inside = np.linalg.norm(uw - (uo[a] + s[:, None] * d), axis=1) <= f * rad_m / z
        drop |= inside & (zw > z)
    return ~drop


def positive_points(wearer_joints, others_joints, K, T_dev_cam, head_pos, head_R):
    """착용자 EgoNet 관절을 비춘 화면 자리와 남길 관절 — 실험 MVE04-generalize-c.py 413–423줄 Geom.prompt() 의 식.

    돌려줌 — uw (22, 2) px, keep (22,) bool.
    """
    K = np.asarray(K, np.float64)
    f = float(np.abs(K[:2, :2]).max())                                   # MVE04-generalize-c.py 400줄
    R_wc, t_wc = camera(T_dev_cam, head_pos, head_R)
    Xw = (np.asarray(wearer_joints, np.float64) - t_wc) @ R_wc
    uw, zw = project(Xw, K), Xw[:, 2]
    keep = np.ones(22, bool)
    for E in others_joints:
        Xo = (np.asarray(E, np.float64) - t_wc) @ R_wc
        keep &= prompt_points(uw, zw, project(Xo, K), Xo[:, 2], SMPLH_PARENTS22, CAPSULE_M, f)
    return uw, keep


def load_models(bmp_root=None, device="cuda"):
    """SAM-pose2seg 와 PMPose-b 를 실험과 같은 설정으로 만든다 — MVE04-generalize-c.py 518–520줄.

    bmp_root — BBoxMaskPose 저장소를 받은 폴더. 없으면 설치한 bboxmaskpose 패키지 자리에서 찾는다 (pip install -e 로 깐 경우).
    device — PMPose 에 넘긴다. SAM-pose2seg 는 prepare_model() 이 GPU 가 보이면 GPU, 아니면 CPU 를 스스로 고른다.
    가중치는 bmp_v2.yaml 과 pmpose/api.py 가 적은 공식 주소에서 torch hub 캐시로 받는다.
    """
    import yaml
    import bboxmaskpose
    from bboxmaskpose.sam2_utils import prepare_model
    from pmpose import PMPose
    root = Path(bmp_root) if bmp_root else Path(bboxmaskpose.__file__).resolve().parents[1]
    cfg = yaml.safe_load(open(root / "bboxmaskpose/configs/bmp_v2.yaml"))["sam2"]
    sam = prepare_model(model_cfg=str(root / "bboxmaskpose/sam2" / cfg["sam2_config"]), model_checkpoint=cfg["sam2_checkpoint"])
    pose = PMPose(device=device, variant="PMPose-b", from_pretrained=True)
    return sam, pose


def vitpose_kp_pmpose(frame_rgb, wearer_joints, others_joints, K, T_dev_cam, head_pos, head_R, bbox_xyxy, vitpose_kp, models):
    """관찰 카메라 프레임 하나의 vitpose_kp (13, 2) 를 PMPose 13 점으로 바꾼 값을 낸다.

    입력 — 모두 같은 관찰 카메라 프레임 t 의 값이다. bbox_valid 가 True 인 프레임에만 부른다 (실험도 그 프레임만 돌렸다).
      frame_rgb      (H, W, 3) uint8 RGB. EgoExoMoCap 이 ViTPose 에 넣는 upright pinhole 그림과 같은 그림.
      wearer_joints  (22, 3) 착용자 EgoNet 관절, 세계 좌표 m, SMPL-H 22 관절 차례. 머리 관절 15 번을 머리 위치에 맞춘 값.
      others_joints  다른 방문자마다 (22, 3) 의 목록 — 같은 꼴. 비어 있으면 아무 관절도 빼지 않는다.
      K (3, 3) · T_dev_cam (4, 4) · head_pos (3,) · head_R (3, 3) — EgoExoMoCap observer.npz 의
        observer_K · observer_T_dev_cam · observer_head_pos[t] · observer_head_R[t].
      bbox_xyxy      (4,) EgoExoMoCap bbox_egonet.npz 의 bbox_xyxy[t] — ViTPose 를 돌린 그 상자.
      vitpose_kp     (13, 2) 그 프레임의 ViTPose 13 점 px. 바꾸지 못하면 그대로 돌려준다.
      models         load_models() 가 낸 (sam, pose).
    돌려줌 — dict
      vitpose_kp     (13, 2) vitpose_kp 와 같은 dtype. EgoExoMoCap 에 넣을 값.
      score13        (13,) PMPose 점수, 바꾸지 못하면 None. 실험은 이 값을 EgoExoMoCap 에 넣지 않았다.
      flag           None 이면 바꿨다. "no_prompt" · "empty_mask" · "degenerate_crop" 이면 vitpose_kp 를 그대로 돌려줬다.
      keep22         (22,) positive point 로 남긴 착용자 관절.
    """
    sam, pose = models
    vitpose_kp = np.asarray(vitpose_kp)
    out = dict(vitpose_kp=vitpose_kp.copy(), score13=None, flag=None, keep22=None)
    # 실험은 cv2 로 읽은 BGR 그림을 SAM-pose2seg 와 PMPose 에 넘겼다 (MVE04-generalize-c.py 552줄). 같은 그림이 되게 뒤집는다.
    bgr = np.ascontiguousarray(np.asarray(frame_rgb)[..., ::-1])
    Hh, Ww = bgr.shape[:2]
    uw, keep = positive_points(wearer_joints, others_joints, K, T_dev_cam, head_pos, head_R)
    out["keep22"] = keep
    prompt = uw[keep].astype(np.float32)                                 # 559줄
    if len(prompt) == 0:
        out["flag"] = "no_prompt"                                        # 560–562줄
        return out
    labels = np.ones(len(prompt), dtype=np.int64)                        # 563줄
    r = np.asarray(bbox_xyxy).astype(int)                                # 564–565줄 — rerun_vitpose_dino_egonet_bbox.py 106–108줄과 같은 자르기
    rx0, ry0, rx1, ry1 = max(0, r[0]), max(0, r[1]), min(Ww, r[2]), min(Hh, r[3])
    if rx1 <= rx0 + 1 or ry1 <= ry0 + 1:
        out["flag"] = "degenerate_crop"                                  # 566–568줄 — ViTPose 도 건너뛴 프레임
        return out
    sam.set_image(bgr)                                                   # 570–575줄
    masks, scores, _ = sam.predict(point_coords=prompt, point_labels=labels, box=None, multimask_output=False)
    m = masks[0] > 0.5
    crop = np.ascontiguousarray(bgr[ry0:ry1, rx0:rx1])                   # 576–578줄
    cbox = np.array([[0, 0, rx1 - rx0, ry1 - ry0]], dtype=np.float32)
    mc = m[ry0:ry1, rx0:rx1].astype(np.uint8)
    if int(mc.sum()) == 0:
        out["flag"] = "empty_mask"                                       # 580–582줄
        return out
    kp, _, _, _ = pose.predict(image=crop, bboxes=cbox, masks=mc[None], return_probmaps=False)   # 584–585줄
    kp = kp[0].astype(np.float64)                                        # 599–600줄
    kp[:, :2] += (rx0, ry0)
    c2p = np.array(COCO_TO_PAPER13)
    out["vitpose_kp"] = kp[:17][c2p, :2].astype(vitpose_kp.dtype)        # 611줄 kp13 · 684줄 kp1[fr] = kp13.astype(kp0.dtype)
    out["score13"] = kp[:17][c2p, 2]
    return out
