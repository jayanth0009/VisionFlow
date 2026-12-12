# VisionFlow

A traffic-signal simulator with a Flask and Socket.IO dashboard. Two green-time strategies run against the same four-lane intersection and the dashboard reports what each one does: green time used, vehicles cleared, average wait.

## Team

Two-person team project.

- **Jayanth Kandala** ([github.com/jayanth0009](https://github.com/jayanth0009)) built the Flask and Socket.IO backend and the live dashboard: the two green-time strategies, lane priority, the state API, the MJPEG video routes and the dashboard page itself.
- **Akash Y** ([github.com/Akashy630](https://github.com/Akashy630)) built the YOLO vehicle-detection component: reading frames, counting vehicles, spotting an ambulance, and drawing the annotated video the dashboard shows.

## The two strategies

Both take the same inputs for a lane (vehicle count, average waiting time, ambulance present, upstream surge) and return a green time in seconds. Shared constants: 3 seconds per vehicle, minimum 10 s, maximum 60 s.

**VAC (Vehicle Actuated Control)** is the baseline. Green time is 3 s per vehicle, clamped to 10-60 s. Waiting time is ignored completely, for green time and for picking the next lane (priority score is `count / 20`, capped at 1).

**AWT (Adaptive Waiting Time)** is the comparison. Green time starts from the same 3 s per vehicle and adds a boost for how long the lane has been waiting: +15 s at 60 s average wait, +10 s at 40 s, +5 s at 20 s, then clamped to 10-60 s. Lane choice blends both signals: 60% waiting time and 40% count on the first cycle, 85% / 15% after that.

Both classes share the same overrides: an ambulance gives `max(20, min(3 x count, 60))` seconds, an upstream surge gives `max(30, ...)`, 18 or more vehicles forces 60 s, and an empty lane is skipped.

## What the dashboard shows

- Four lanes with a heatmap coloured by waiting time, and the rule trace for the decision that was made.
- Two MJPEG video feeds, `/video_feed_north` and `/video_feed_east_upstream`, with YOLO boxes drawn on them.
- REST endpoints: `/api/start`, `/api/stop`, `/api/toggle_algorithm`, `/api/update_lane`, `/api/test_ambulance`, `/api/upload_upstream`, `/api/state`.
- Socket.IO pushes `initial_state` on connect and `traffic_update` as the simulation runs.

## Running it

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install flask flask-socketio flask-cors opencv-python ultralytics numpy
python app.py
```

Then open http://localhost:5000.

The app renders `templates/integrated_dashboard.html`, so the dashboard has to sit in `templates/`. The YOLO weights are not committed; the app loads `yolov8n.pt` from the working directory and ultralytics downloads it on first run if it is missing.

## Limitations

1. It is a simulator, not a controller. Vehicle counts come from the dashboard's own lane counters and from uploaded images. Nothing is wired to a real signal head or a calibrated camera.
2. The comparison is two formulas running in one process over short runs, scored by counters the app keeps itself. Nothing here measures real intersection throughput, and the improvement figure on screen is AWT's own arithmetic, not an independent measurement.
3. Ambulance, surge and 18-vehicle overrides are identical in both classes, so the strategies only differ in the normal case. A run dominated by emergencies shows both doing the same thing.
4. YOLO runs on uploaded frames rather than a live calibrated feed, so counts depend on the frame you upload and the confidence threshold. The ambulance test is a button, not a detection.
5. The heatmap's `DULL_RED` band never appears: `dull_red_threshold` and `critical_wait_time` are both 60, so the first check always wins.
6. State lives in memory in a single process (`async_mode='threading'`) and is not persisted, so there is no history to compare across restarts.
7. `SECRET_KEY` is hardcoded and CORS is open. Fine for a local demo, not for anything reachable.
8. No tests.
