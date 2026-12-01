# Voxure — AI vocal coach

Voxure is a multimodal vocal-coaching app built with [Flet](https://flet.dev). It analyses a
performance, recorded live or uploaded, **frame by frame** for posture, scores the voice for
**breath control, agility, phonation, resonance and stamina** (plus strain), and writes a
personalised critique. The critique draws on retrieved coaching knowledge, your profile and
your previous sessions. A progress journal tracks your improvement over time.

## App flow

```
Landing ─┬─ Create profile ──────────────┐
         └─ Pick an existing profile ─────┴─► Home ─┬─► Coaching & critique ─┬─► Live recording ──────┐
                                                    │                        └─► Pre-recorded video ──┤
                                                    │                     (critique, then back home) ◄┘
                                                    └─► Progress journal (trends + sessions)
```

## Quick start

Python **3.10+** is required (Flet 1.x).

```bash
# with uv
uv run flet run            # desktop app
uv run flet run --web      # in the browser

# or with pip
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
flet run                   # or: python src/main.py
```

The first analysis downloads MediaPipe's pose and face models (about 30 MB) into the app-data
folder, so an internet connection is needed once. To work fully offline, download
`pose_landmarker_full.task` / `face_landmarker.task` yourself and point `VOXURE_POSE_MODEL` /
`VOXURE_FACE_MODEL` at them.

### Platform notes
- **Linux:** the file picker needs `zenity` (`sudo apt install zenity`), and microphone capture
  needs PortAudio (`sudo apt install libportaudio2`).
- **macOS:** allow camera and microphone access for your terminal or the packaged app.

## Optional AI extras

Without these, Voxure still analyses posture and voice and writes a rule-based critique.

| Feature | Install | Notes |
|---|---|---|
| **Llama critique** | `uv sync --extra ai` or `pip install transformers accelerate sentence-transformers` | Default model: `meta-llama/Llama-3.2-3B-Instruct` on GPU, `-1B-Instruct` on CPU. The models are gated: accept the licence on Hugging Face and run `hf auth login`. Set `VOXURE_LLM_MODEL` to use another chat model. |
| Local GGUF model | `pip install llama-cpp-python` | Set `VOXURE_LLM_GGUF=/path/model.gguf`. |
| Semantic retrieval | included in the `ai` extra | Uses `sentence-transformers/all-MiniLM-L6-v2`; keyword matching is used otherwise. |
| **Spoken feedback** (Nari Dia 1.6B) | `pip install git+https://github.com/nari-labs/dia.git` | Turn on in *Coaching → Extras*. |
| **Sung demo** (DiffSinger) | clone DiffSinger next to the project | Set `VOXURE_DIFFSINGER_DIR` if it lives elsewhere. Turn on in *Coaching → Extras*. |
| Posture demo video (Deforum) | your own Deforum setup | Set `VOXURE_DEFORUM_SCRIPT`. |

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `VOXURE_LLM` | `auto` | `off` always uses the rule-based coach |
| `VOXURE_LLM_MODEL` | Llama 3.2 Instruct | Hugging Face chat model id |
| `VOXURE_LLM_GGUF` | – | Local GGUF file for llama-cpp |
| `VOXURE_SCRAPE_BLOGS` | `1` | Refresh coaching-blog articles weekly (`0` disables) |
| `VOXURE_POSE_MODEL` / `VOXURE_FACE_MODEL` | downloaded | Local MediaPipe `.task` files |
| `VOXURE_MODELS_DIR` | app-data `/models` | Where `.task` files are cached |
| `VOXURE_DIA_MODEL` | `nari-labs/Dia-1.6B-0626` | Dia checkpoint |
| `VOXURE_DIFFSINGER_DIR` | `../DiffSinger` | DiffSinger checkout |
| `VOXURE_DEFORUM_SCRIPT` | – | Deforum script for a posture video |

Profiles, the journal and session recordings are stored in Flet's app-data folder
(`FLET_APP_STORAGE_DATA`), or in `src/storage/data` when you run from source. Profiles from the
old `src/users.json` are migrated automatically.

## How the analysis works

1. **Voice.** The audio is split into ~2 s sung windows across the whole performance (silence is
   skipped). Each window becomes the 40×100 MFCC + 128×100 scattering features that
   `best_multilabel_audio_model.pth` was trained on. The strain head predicts a GRBAS rating
   (0 = normal … 3 = severe) and is shown as "vocal ease".
2. **Posture.** MediaPipe PoseLandmarker (BlazePose) finds 33 landmarks on frames sampled at
   about 4 fps. View-aware rules then flag forward head, leaning back, sway back, rounded
   shoulders, weak core support, bent knees, raised or uneven shoulders and head tilt. Side-on
   checks are only judged when the singer is filmed side-on.
3. **Retrieval.** A built-in coaching corpus, plus cached articles from vocal-coaching blogs, is
   ranked against the issues found, your genre and your goals.
4. **Critique.** Llama (or the rule-based coach) writes the feedback from the measurements,
   retrieved advice, your profile and your progress since previous sessions.

### About the bundled checkpoints
- `best_multilabel_audio_model.pth` is used as is.
- `best_posture_estimator_model.pth` loads, but it returns the same flags for every pose. It was
  trained on outputs from the BlazePose *detector* and labelled with the old, faulty rules, so
  the app reports its probabilities without letting them drive detections. Retrain it on
  MediaPipe landmarks with `models.train_posture_classifier(pose_dir=...)`, which now uses the
  corrected labels.
- `blazepose_mpii.pth` holds MediaPipePyTorch's person **detector** weights, not landmark
  weights, so the app does not use it.

## Training utilities

- `mpii_keyframes.py --base-dir /path/to/mpii_human_pose_v1` converts MPII annotations to
  per-image keypoint files.
- `src/models.py` provides `train_blazepose_on_mpii` (needs a MediaPipePyTorch checkout),
  `train_posture_classifier`, and `extract_pose_keypoints_from_videos_parallel` to build
  posture data from videos.

## Build

```bash
python build.py                 # flet build for the current OS
flet build windows|macos|linux  # or call flet directly
```

## Project structure

```
src/
  main.py               routing and window setup
  app/                  screens: splash, onboarding, home, coaching, live, upload, journal
                        ui.py (design system), state.py, data_manager.py, analysis_panel.py, results_view.py
  vocal_coaching_rag.py analysis + retrieval + critique pipeline
  pose_analysis.py      MediaPipe landmarks, posture rules, face/jaw tracking
  recording.py          live camera + microphone capture
  models.py             audio / posture models and training utilities
  knowledge_base.py     labels, live cues and the built-in coaching corpus
  assets/fonts/         Inter (SIL OFL). Drop Aptos*.ttf here to use Aptos instead.
```

## Credits

- MPII Human Pose Dataset © Max Planck Institute for Informatics (Simplified BSD; see
  `src/README.md` and `src/bsd.txt`).
- Inter typeface © The Inter Project Authors (SIL Open Font License; see
  `src/assets/fonts/Inter-OFL.txt`).
- Design system: the colours and typography of Madhuri Sharma's portfolio.
