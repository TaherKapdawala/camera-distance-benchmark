# Camera distance benchmark

**How reliably can a single camera estimate the distance to a vehicle?** This independent benchmark compares raw box-width estimates, a hold-last baseline, and a Kalman tracker across 480 synthetic trajectories.

[**Open the interactive benchmark ↗**](https://taherkapdawala.github.io/camera-distance-benchmark/)

Scrub through a simulated approach and switch between steady motion, an occlusion, braking during the gap, and an incorrect vehicle width. On visible frames during a steady approach, mean error fell from **2.02 m to 0.76 m**. With the wrong vehicle width, the filtered estimate still missed by **8.32 m** on average.

![A sample braking trajectory through an occlusion, alongside distance error across four scenarios](benchmark.png)

## Reproduce the run

The benchmark uses Python 3.10+ and the standard library. The plot requires Matplotlib 3.6+.

```bash
python benchmark.py --seed 42 --trials 120
python -m pip install 'matplotlib>=3.6'
python plot_results.py
```

The benchmark writes aggregate metrics to `results/summary.json` and the first trajectory of each scenario to `results/trace.csv`. It also generates `results/demo-data.js`. Copy that file to the project root to refresh the data used by `index.html`. The repository includes the [reference results](reference-results.json) used by the demo. Timing varies by machine.

## Measurement and tracking

The generator projects a front-facing object into a pinhole camera with a focal length of 900 pixels. It perturbs the projected width with Gaussian noise and rounds it to the nearest pixel. The estimators receive only the noisy box widths and the frame interval. The width-based range estimate is `focal_px × assumed_width_m / box_width_px`.

| Estimator | Visible frames | Missing frames |
| --- | --- | --- |
| Raw | Estimate distance from the current width | No estimate |
| Hold last | Estimate distance from the current width | Repeat the last estimate |
| Kalman | Update distance and relative velocity | Predict using the last inferred relative velocity |

The Kalman filter scales observation variance with distance by propagating box-width noise through the range equation. The process noise allows changes in relative velocity. All estimators use the same nominal vehicle width of 1.8 m, including the stress case where the simulated vehicle is 1.55 m wide.

## Reference results

Each scenario runs 120 trajectories of 160 frames at 20 Hz with seed 42. Visible-frame MAE uses frames on which all methods have observations. The hold-last method matches the raw estimator on those frames.

| Scenario | Raw MAE on visible frames | Kalman MAE on visible frames | Hold-last MAE during occlusion | Kalman MAE during occlusion |
| --- | ---: | ---: | ---: | ---: |
| Steady approach | 2.02 m | 0.76 m | — | — |
| Occlusion | 2.01 m | 0.78 m | 2.76 m | 1.25 m |
| Braking during occlusion | 1.67 m | 0.68 m | 3.57 m | 1.42 m |
| Incorrect vehicle width | 8.88 m | 8.32 m | — | — |

Both occlusion scenarios include a 1.35-second gap. Raw estimates cover 83.1% of frames there. Hold-last and Kalman estimates cover 100% in this setup, which starts with a visible frame. Recovery is the start of the first run of three consecutive estimates within 2 m of the true distance, measured from the first visible frame after the gap. The JSON reports median recovery time for successful trials and the share that recovered within 1.5 seconds.

The range bias survives filtering. In the wrong-width scenario the Kalman estimates are smoother and still average 8.32 m of absolute error. This experiment simulates one object and assumes its detections are already associated with the same track. Camera capture, image-based detection, association, and real-world accuracy are outside its scope. Timing measures the Python estimator pass over in-memory inputs, including output assembly.

## References

- [OpenCV pinhole camera model](https://legacy-docs.opencv.org/4.x/d9/d0c/group__calib3d.html)
- [Welch and Bishop, An Introduction to the Kalman Filter](https://homepages.inf.ed.ac.uk/rbf/CVonline/LOCAL_COPIES/WELCH/kalman.html)
