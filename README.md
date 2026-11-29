# YOLO11 robustness test: degradation, model size, confidence sweep

One video (street scene, 4K portrait, 279 frames) tested three ways with Ultralytics YOLO11.

## Setup
- Every 6th frame used -> **47 frames**, resized from 2160x3840 to 720x1280, inference at `imgsz=960`, CPU only.
- **Degradations:** `original`, `dark` (brightness x0.25), `blur` (Gaussian 45x45), `noise` (Gaussian, sigma = 40).
- **Models:** `yolo11n` vs `yolo11x`.
- **Confidence sweep:** 0.2, 0.4, 0.6, 0.8. Inference runs once at 0.2 and the detections are filtered by score for higher thresholds (gives the same result as re-running, since NMS never drops a high-score box because of a lower-score one).
- **Metric:** average detections per frame, mean confidence, inference time. There is **no ground-truth labelling** for this video, so "more detections" is a proxy, not accuracy (it can include false positives, especially at low confidence).

## Charts (`charts/`)
| File | What it shows |
|---|---|
| `fig1_degradation_effect.png` | Avg detections/frame per degradation, both models (conf 0.4) |
| `fig2_model_comparison.png` | yolo11n vs yolo11x: detections, mean confidence, speed |
| `fig3_confidence_sweep.png` | Detections vs confidence threshold, one panel per condition |
| `fig4_heatmap.png` | Everything in one table (model+condition x threshold) |
| `fig5_robustness.png` | % of original detections kept after each degradation |

Annotated examples: `sample_frames/` (`comparison_yolo11x_conf0.4.jpg` shows all 4 conditions side by side).

## Findings (conf = 0.4)
| | original | dark | blur | noise |
|---|---|---|---|---|
| yolo11n (det/frame) | 10.9 | 9.5 (87%) | 5.5 (51%) | 7.8 (72%) |
| yolo11x (det/frame) | 15.3 | 14.5 (95%) | 6.9 (45%) | 14.1 (92%) |

- **Blur hurts most** for both models (roughly half of the detections lost). The large model does not help much here.
- **Noise and darkness:** yolo11x is very robust (>92% kept); yolo11n drops more, especially with noise.
- **Model size:** yolo11x finds ~40% more objects on the original video, but is ~19x slower on CPU (about 2.1 s vs 0.11 s per frame).
- **Confidence:** detections fall steadily as the threshold rises. At 0.8 both models keep only the very clear people (5.2 vs 7.1 per frame on the original). Low thresholds (0.2) add more borderline detections; 0.4-0.6 is a reasonable middle ground.
- Caveat: one video, one noise seed, no ground truth. Results show relative trends, not precise accuracy.

## Reproduce
```bash
pip install -r requirements.txt
python run_experiments.py input.mp4   # writes detections.csv, timing.csv, sample_frames/
python analyze.py                     # writes charts/ and results_summary.csv
```
