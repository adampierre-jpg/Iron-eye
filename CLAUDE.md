# Iron Eye - Kettlebell Snatch VBT App

A velocity-based training (VBT) application for tracking kettlebell snatch performance using computer vision.

## Overview

Iron Eye uses MediaPipe Pose Landmarker and RT-DETR object detection to track kettlebell movements in real-time, providing immediate feedback on velocity, power, and rep quality.

## Architecture

```
src/
├── routes/
│   ├── +page.svelte          # Main app UI and tracking loop
│   ├── +layout.svelte        # Root layout with CSS import
│   └── api/
│       └── notion/+server.ts # Notion integration endpoint
└── lib/
    ├── machines/
    │   └── SnatchStateMachine.ts  # Phase detection state machine
    ├── detection/
    │   └── BellDetector.ts        # RT-DETR ONNX kettlebell detector
    ├── filters/
    │   └── KalmanBellTracker.ts   # Kalman filter for smoothing
    ├── calibration/
    │   └── VideoCalibrationSystem.ts  # Height calibration
    └── pose/
        └── PoseProcessor.ts       # MediaPipe wrapper
```

## Snatch Phase Detection

The state machine detects these phases in order:

1. **IDLE** - Waiting for session start
2. **FOUNDATIONAL_START** - Bell on ground, ready position
3. **HIKE_PASS** - Bell passing between legs (backswing)
4. **ACCELERATION** - Explosive hip extension
5. **PUNCH_THROUGH** - Hand punching through handle
6. **LOCKOUT** - Full overhead position (rep counted here)
7. **DROP** - Bell descending from lockout
8. **BACKSWING** - Bell swinging behind
9. **REDIRECT** - Redirecting for next rep

Concentric phases (power tracked): HIKE_PASS → ACCELERATION → PUNCH_THROUGH → LOCKOUT

## Key Features

- **Real-time velocity tracking** using Kalman-filtered bell position
- **Power calculation** (watts) during concentric phases
- **Automatic rep counting** at lockout
- **Automatic set detection** (start when bell lifts, end when static)
- **Height calibration** from standing pose
- **Bell detection gating** - only runs when needed (battery saving)
- **Wrist fallback** - uses wrist position if bell detection fails
- **Bell path trail** visualization (optional)

## Physics Calculations

```
Velocity (m/s) = Δposition / Δtime * metersPerNormalized
Power (W) = mass * g * velocity (vertical only, concentric)
Work (J) = ∫ Power dt
```

## Setup

1. Install dependencies:
   ```bash
   npm install
   ```

2. Add RT-DETR model (optional):
   Place `rtdetr_kettlebell.onnx` in `static/models/`
   Without this, the app falls back to wrist tracking.

3. Configure Notion (optional):
   Copy `.env.example` to `.env` and add your Notion credentials.

4. Run development server:
   ```bash
   npm run dev
   ```

## Deployment

Deploy to Vercel:
```bash
vercel
```

The app is configured for Vercel Edge runtime with appropriate COOP/COEP headers for SharedArrayBuffer support (needed for ONNX Runtime).

## Performance Optimizations

- **Low-res video** (640x480) for faster processing
- **Bell detection throttled** to every 3-5 frames
- **Detection gated** by state machine (off during REDIRECT)
- **GPU-accelerated** pose detection via MediaPipe
- **WebGL ONNX** with WASM fallback

## Model Requirements

RT-DETR model for kettlebell detection:
- Input: [1, 3, 640, 640] normalized RGB
- Output: boxes [N, 4] (cx, cy, w, h) + scores [N]
- Single class (kettlebell)

Train your own or use the placeholder wrist fallback.

## Browser Support

- Chrome/Edge 90+ (recommended)
- Safari 15.4+ (WebGL backend)
- Firefox 90+ (WASM backend)

Requires:
- Camera access
- WebGL or WebAssembly
- ES2020+ JavaScript

## Troubleshooting

**Camera not working**: Check browser permissions, ensure HTTPS

**Slow performance**: Use a device with GPU, reduce resolution

**Bell not detected**: Ensure good lighting, bell visible in frame, or use wrist fallback

**Calibration failing**: Stand fully upright, ensure full body visible
