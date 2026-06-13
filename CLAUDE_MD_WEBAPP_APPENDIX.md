
## ━━━ Phase A: prolens.ai Webapp ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

### Architecture
- **Backend**: FastAPI (uvicorn, port 8000) at `~/vjepa2/prolens/backend/`
- **Frontend**: React + Vite (port 5173 dev, built to `frontend/dist/`)
- **Reverse Proxy**: Nginx → FastAPI for /api/*, static for everything else
- **Systemd**: `prolens.service` — auto-restart, runs under `vjepa2` conda env
- **Domain**: prolens.ai — SSL via certbot + Nginx

### Backend Structure
```
backend/
├── main.py              # FastAPI app, lifespan, CORS, SPA serving
├── models/schemas.py    # All Pydantic models (court, players, pipeline, results)
├── routers/
│   ├── upload.py        # POST /api/upload/video → job_id, GET thumbnail/frame
│   ├── court.py         # POST detect/correct/confirm, GET players
│   ├── players.py       # POST name assignment
│   ├── pipeline.py      # POST start, GET status, GET stream (SSE)
│   └── results.py       # GET results, rally clips, heatmaps
└── services/
    ├── job_manager.py        # In-memory + JSON persistence
    ├── court_detection.py    # YOLOv8 keypoint → homography
    ├── player_detection.py   # RT-DETR person detect → near/far classify
    └── pipeline_runner.py    # Orchestrates Phase 1-5 as subprocess calls
```

### API Flow
1. `POST /api/upload/video` → uploads file, extracts meta + thumbnail, returns `job_id`
2. `POST /api/court/{job_id}/detect` → runs YOLOv8 kp model, returns keypoints + homography
3. `POST /api/court/{job_id}/correct` or `/confirm` → user corrections recompute homography
4. `GET /api/court/{job_id}/players` → RT-DETR person detection, near/far classification
5. `POST /api/players/{job_id}/name` → assign player names
6. `POST /api/pipeline/{job_id}/start` → kicks off background pipeline
7. `GET /api/pipeline/{job_id}/stream` → SSE progress (phase_progress dict, 0.0-1.0 per phase)
8. `GET /api/results/{job_id}` → full MatchResults JSON

### Frontend Wizard Flow
Upload → Court Detection (canvas, drag keypoints, live yellow trapezoid) → Player Naming → Processing (SSE-driven phase bars) → Results Dashboard (overview, rallies table, player stats)

### Key Config Paths
- Court model: `~/vjepa2/prolens/models/court_kp_v6_merged/weights/best.pt`
- V-JEPA 2: `~/vjepa2/prolens/runs/serve_v2/best.pt`
- Uploads: `~/vjepa2/prolens/uploads/{job_id}/`
- Results: `~/vjepa2/prolens/results/{job_id}/`

### Pipeline Runner Phase Mapping
- Phase 1 → `phase1.player_tracker` (RT-DETR + BoT-SORT)
- Phase 2 → `rally_segmentation.py` (state machine + energy)
- Phase 3 → `phase3.shuttle_tracker` (TrackNetV3 + WASB ensemble)
- Phase 4A/B/C → `phase4.video_preprocessor` + `inference.py` (blob overlay, crops, V-JEPA 2)
- Phase 5 → `phase5.fusion` (rule + AI, temporal IoU for rallies, ±15 frame for shots)

### DEMO_MODE
Frontend has `DEMO_MODE = true` at top of App.jsx. Set to `false` once backend is live. Demo mode simulates upload progress, court detection, pipeline phases, and shows mock results.

### Deployment
```bash
cd ~/vjepa2/prolens
bash deploy/deploy.sh  # installs deps, builds frontend, configures nginx + systemd
# Then: sudo certbot --nginx -d prolens.ai -d www.prolens.ai
```

### Dev Workflow
```bash
# Terminal 1 — Backend
cd ~/vjepa2/prolens/backend
conda activate vjepa2
uvicorn main:app --reload --host 0.0.0.0 --port 8000

# Terminal 2 — Frontend
cd ~/vjepa2/prolens/frontend
npm run dev
# → http://localhost:5173 (proxies /api to :8000)
```
