"""Reads detections.csv / timing.csv and produces the matplotlib charts + summary table."""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

det = pd.read_csv("detections.csv")
timing = pd.read_csv("timing.csv")
n_frames = len(pd.read_csv("frames_used.csv"))

MODELS = ["yolo11n", "yolo11x"]
CONDS = ["original", "dark", "blur", "noise"]
CONFS = [0.2, 0.4, 0.6, 0.8]
COL = {"yolo11n": "#f28e2b", "yolo11x": "#4e79a7"}

# ---- summary table ----
rows = []
for m in MODELS:
    for c in CONDS:
        for t in CONFS:
            d = det[(det.model == m) & (det.condition == c) & (det.conf >= t)]
            rows.append(dict(model=m, condition=c, conf_threshold=t,
                             avg_detections_per_frame=len(d) / n_frames,
                             avg_person_per_frame=(d.cls == "person").sum() / n_frames,
                             mean_confidence=d.conf.mean() if len(d) else np.nan))
S = pd.DataFrame(rows)
S.to_csv("results_summary.csv", index=False)
print(S.round(2).to_string(index=False))

def val(m, c, t, col="avg_detections_per_frame"):
    return S[(S.model == m) & (S.condition == c) & (S.conf_threshold == t)][col].iloc[0]

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

# ---- Fig 1: degradation effect (conf 0.4) ----
fig, ax = plt.subplots(figsize=(8, 5))
w = 0.38; x = np.arange(len(CONDS))
for i, m in enumerate(MODELS):
    v = [val(m, c, 0.4) for c in CONDS]
    b = ax.bar(x + (i - 0.5) * w, v, w, label=m, color=COL[m])
    ax.bar_label(b, fmt="%.1f", padding=2)
ax.set_xticks(x); ax.set_xticklabels(CONDS)
ax.set_ylabel("Avg detections per frame"); ax.set_title("Effect of video degradation (confidence = 0.4)")
ax.legend(); fig.tight_layout(); fig.savefig("charts/fig1_degradation_effect.png", dpi=150); plt.close(fig)

# ---- Fig 2: model comparison on original video (conf 0.4) ----
fig, axs = plt.subplots(1, 3, figsize=(12, 4.2))
items = [("Avg detections / frame", [val(m, "original", 0.4) for m in MODELS], "%.1f"),
         ("Mean confidence", [val(m, "original", 0.4, "mean_confidence") for m in MODELS], "%.2f"),
         ("Inference time (s / frame, CPU)",
          [timing[(timing.model == m) & (timing.condition == "original")].sec_per_frame.iloc[0] for m in MODELS], "%.2f")]
for ax, (t, v, f) in zip(axs, items):
    b = ax.bar(MODELS, v, color=[COL[m] for m in MODELS]); ax.bar_label(b, fmt=f, padding=2); ax.set_title(t)
fig.suptitle("yolo11n vs yolo11x on the original video (confidence = 0.4)")
fig.tight_layout(); fig.savefig("charts/fig2_model_comparison.png", dpi=150); plt.close(fig)

# ---- Fig 3: confidence sweep, one panel per condition ----
fig, axs = plt.subplots(2, 2, figsize=(10, 7), sharey=True)
for ax, c in zip(axs.ravel(), CONDS):
    for m in MODELS:
        ax.plot(CONFS, [val(m, c, t) for t in CONFS], marker="o", lw=2, label=m, color=COL[m])
    ax.set_title(c); ax.set_xticks(CONFS); ax.grid(alpha=.3)
for ax in axs[1]: ax.set_xlabel("Confidence threshold")
for ax in axs[:, 0]: ax.set_ylabel("Avg detections per frame")
axs[0, 0].legend(); fig.suptitle("Confidence sweep: 0.2 / 0.4 / 0.6 / 0.8")
fig.tight_layout(); fig.savefig("charts/fig3_confidence_sweep.png", dpi=150); plt.close(fig)

# ---- Fig 4: heatmap (model+condition x threshold) ----
labels = [f"{m} | {c}" for m in MODELS for c in CONDS]
M = np.array([[val(m, c, t) for t in CONFS] for m in MODELS for c in CONDS])
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(M, cmap="viridis", aspect="auto")
ax.set_xticks(range(4)); ax.set_xticklabels(CONFS); ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
ax.set_xlabel("Confidence threshold"); ax.set_title("Avg detections per frame")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M[i,j]:.1f}", ha="center", va="center", color="white" if M[i, j] < M.max() * .6 else "black")
fig.colorbar(im); fig.tight_layout(); fig.savefig("charts/fig4_heatmap.png", dpi=150); plt.close(fig)

# ---- Fig 5: % of detections retained vs original (conf 0.4) ----
fig, ax = plt.subplots(figsize=(8, 5))
cs = CONDS[1:]; x = np.arange(len(cs))
for i, m in enumerate(MODELS):
    base = val(m, "original", 0.4)
    v = [100 * val(m, c, 0.4) / base for c in cs]
    b = ax.bar(x + (i - 0.5) * w, v, w, label=m, color=COL[m]); ax.bar_label(b, fmt="%.0f%%", padding=2)
ax.axhline(100, color="gray", ls="--", lw=1)
ax.set_xticks(x); ax.set_xticklabels(cs); ax.set_ylabel("% of original detections kept")
ax.set_title("Robustness: detections kept vs original (confidence = 0.4)"); ax.legend()
fig.tight_layout(); fig.savefig("charts/fig5_robustness.png", dpi=150); plt.close(fig)
print("charts saved")
