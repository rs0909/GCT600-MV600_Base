"""붙인 뒤 확인 — example_frames.npz 의 프레임마다 vitpose_kp_pmpose() 를 불러 실험이 저장한 값과 견준다.

견주는 것
  1. 남긴 관절 keep22 와 flag — 기하 계산이라 실험과 똑같아야 한다. 그림과 모델 없이 돈다.
  2. 바꾼 vitpose_kp — 관찰 카메라 그림이 있어야 돈다 (--video-root). 실험과의 px 차이를 프레임마다 찍는다.
     GPU 와 CPU, 판이 다른 torch 에서는 아주 조금 다를 수 있다. 문턱은 두지 않았다 — README 「붙인 뒤 확인」 에 우리가 잰 값을 적었다.
사용
  python check_example.py                                   # 1 만
  python check_example.py --video-root <폴더> [--device cpu] # 1 과 2. <폴더>/<pair>/observer_full.mp4 를 읽는다
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vitpose_kp_pmpose as V  # noqa: E402


def read_frame_rgb(video, t):
    """영상의 프레임 t 를 RGB 로 — 실험처럼 처음부터 차례로 읽는다 (MVE04-generalize-c.py 550–555줄)."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    for _ in range(t + 1):
        ok, bgr = cap.read()
        assert ok, (video, t)
    cap.release()
    return bgr[..., ::-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=str(HERE / "example_frames.npz"))
    ap.add_argument("--video-root", default=None)
    ap.add_argument("--bmp-root", default=None)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    z = np.load(a.npz)
    models = V.load_models(a.bmp_root, a.device) if a.video_root else None
    for i, name in enumerate(z["names"]):
        g = lambda k: z[f"c{i}:{k}"]
        n, t, kind = str(g("pair")), int(g("frame")), str(g("kind"))
        args = (g("wearer_joints"), list(g("others_joints")), g("K"), g("T_dev_cam"), g("head_pos"), g("head_R"))
        _, keep = V.positive_points(*args)
        exp_keep, exp_flag = g("expected_keep22"), str(g("expected_flag"))
        geo_ok = (not keep.any()) if exp_flag == "no_prompt" else np.array_equal(keep, exp_keep)
        line = f"{name} · {kind} · n_behind {int(g('n_behind'))} · 남긴 관절 {int(keep.sum())} · 기하 같음 {geo_ok}"
        if models is not None:
            rgb = read_frame_rgb(Path(a.video_root) / n / "observer_full.mp4", t)
            t0 = time.time()
            r = V.vitpose_kp_pmpose(rgb, *args, g("bbox_xyxy"), g("vitpose_kp_in"), models)
            sec = time.time() - t0
            d = np.linalg.norm(r["vitpose_kp"].astype(np.float64) - g("expected_vitpose_kp").astype(np.float64), axis=1)
            d_vit = np.linalg.norm(g("vitpose_kp_in").astype(np.float64) - g("expected_vitpose_kp").astype(np.float64), axis=1)
            line += (f" · flag {r['flag'] or '없음'} (기대 {exp_flag or '없음'}) · 기대 출력과 px 차이 최대 {d.max():.4f} · 평균 {d.mean():.4f}"
                     f" · 참고: 바꾸기 전 vitpose_kp 와 기대 출력의 차이 최대 {d_vit.max():.1f} px · {sec:.1f} 초")
        print(line, flush=True)


if __name__ == "__main__":
    main()
