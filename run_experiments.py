"""
Computer Vision task: test one video three ways
  1. Make it harder (darken / blur / noise)
  2. Compare yolo11n vs yolo11x
  3. Sweep confidence: 0.2, 0.4, 0.6, 0.8

Inference is run once per (condition, model) at the lowest confidence (0.2) and
the detections are stored with their scores. Higher thresholds are applied by
filtering afterwards - this gives identical results to re-running at each
threshold (NMS never removes a high-confidence box because of a lower one).
"""
import sys, time
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

VIDEO = sys.argv[1] if len(sys.argv) > 1 else "input.mp4"
FRAME_STEP = 6          # use every 6th frame
IMGSZ = 960
MIN_CONF = 0.2
MODELS = ["yolo11n.pt", "yolo11x.pt"]
rng = np.random.default_rng(0)


# ---------- degradations ----------
def original(f):
    return f

def dark(f):
    return np.clip(f.astype(np.float32) * 0.25, 0, 255).astype(np.uint8)

def blur(f):
    return cv2.GaussianBlur(f, (45, 45), 0)

def noise(f):
    n = rng.normal(0, 40, f.shape)
    return np.clip(f.astype(np.float32) + n, 0, 255).astype(np.uint8)

CONDITIONS = {"original": original, "dark": dark, "blur": blur, "noise": noise}


# ---------- load frames ----------
cap = cv2.VideoCapture(VIDEO)
frames, idxs, i = [], [], 0
while True:
    ok, f = cap.read()
    if not ok:
        break
    if i % FRAME_STEP == 0:
        frames.append(cv2.resize(f, (720, 1280)))   # 4K -> 720x1280 (keeps aspect)
        idxs.append(i)
    i += 1
cap.release()
print(f"{len(frames)} frames sampled from {i} total", flush=True)

# degraded versions (same noise for both models)
degraded = {c: [fn(f) for f in frames] for c, fn in CONDITIONS.items()}

# ---------- inference ----------
rows, timing = [], []
for mname in MODELS:
    model = YOLO(mname)
    model.predict(frames[0], imgsz=IMGSZ, verbose=False)  # warm-up
    for cond, imgs in degraded.items():
        t0 = time.time()
        for fi, img in zip(idxs, imgs):
            r = model.predict(img, imgsz=IMGSZ, conf=MIN_CONF, verbose=False)[0]
            names = r.names
            for b in r.boxes:
                rows.append(dict(model=mname.replace(".pt", ""), condition=cond, frame=fi,
                                 cls=names[int(b.cls)], conf=float(b.conf)))
        sec = (time.time() - t0) / len(imgs)
        timing.append(dict(model=mname.replace(".pt", ""), condition=cond, sec_per_frame=sec))
        print(f"{mname} {cond}: {sec:.2f}s/frame", flush=True)
        pd.DataFrame(rows).to_csv("detections_partial.csv", index=False)   # checkpoint

pd.DataFrame(rows).to_csv("detections.csv", index=False)
pd.DataFrame(timing).to_csv("timing.csv", index=False)
pd.DataFrame({"frame": idxs}).to_csv("frames_used.csv", index=False)

# ---------- sample visuals: one frame, all conditions, yolo11x @ 0.4 ----------
model = YOLO("yolo11x.pt")
k = len(frames) // 2
tiles = []
for cond in CONDITIONS:
    r = model.predict(degraded[cond][k], imgsz=IMGSZ, conf=0.4, verbose=False)[0]
    im = r.plot()
    cv2.putText(im, f"{cond}  ({len(r.boxes)} det)", (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 3)
    cv2.imwrite(f"sample_frames/{cond}_yolo11x_conf0.4.jpg", im)
    tiles.append(cv2.resize(im, (360, 640)))
cv2.imwrite("sample_frames/comparison_yolo11x_conf0.4.jpg", np.hstack(tiles))
print("done", flush=True)
