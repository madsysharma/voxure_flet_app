"""
models.py — model definitions, inference helpers and training utilities.

Fixes vs. the previous version:
  * Dropped unused heavy imports (pandas, seaborn, matplotlib, torchvision,
    scikit-learn, scipy, moviepy, mediapipe, requests…).  scikit-learn was not
    even in requirements.txt, so ``import models`` failed on a clean install.
    librosa / kymatio are imported lazily inside the audio helpers.
  * ``load_audio_model`` / ``load_posture_model`` read the checkpoints and
    size the networks from them: the posture checkpoint takes 99 inputs
    (33 landmarks × [x, y, visibility]), not 66.
  * ``AudioFeatureExtractor`` reproduces the training features
    (40×100 MFCC + 128×100 scattering = 16 800 values) for windows across the
    whole recording instead of only the first ~2 s, and skips silence.
  * Posture labels come from the corrected, view-aware rules in
    pose_analysis.py (the old ``bent_knees`` rule fired on every standing
    pose, ``flat_back`` never fired, ``raised_chest`` measured asymmetry).
    Retraining with ``train_posture_classifier`` uses the corrected labels.
  * MPII → BlazePose: joints are now written into their BlazePose slots and
    rescaled with the image; the loss is computed only on mapped, visible
    joints.  Before, MPII joint *i* was stored in BlazePose row *i* while the
    loss read rows 11–28, i.e. it compared predictions with zero padding.
  * Training loops: autocast/GradScaler use the real device type (CPU runs
    no longer request CUDA autocast), no more ``del locals()[...]`` no-ops or
    per-batch ``empty_cache``, the test split is actually evaluated, and
    ``test_posture_classifier`` evaluates every batch without shuffling.
  * The posture dataset uses every distinct frame of each clip (it used to
    read only the first of the 16 saved frames), and labels a check that
    cannot be judged from a frame (e.g. a side-view check in a front-facing
    clip) as "unknown" so the loss ignores it, instead of training the model
    that those frames are fine.  Train/val/test splits keep each clip's frames
    together so near-identical frames don't leak into the test set.
  * The posture classifier trains without gradient accumulation, with a
    warm-up before checkpoint selection / early stopping and a patient
    learning-rate schedule.  Before, training stopped on an early checkpoint
    that answered "no" to everything.
  * Pose extraction for training data uses MediaPipe BlazePose landmarks
    (the same source as inference) in worker processes that build their own
    estimator, instead of pickling a torch model into every task.
"""

from __future__ import annotations

import glob
import os
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, random_split

from knowledge_base import AUDIO_HEADS, POSTURE_ISSUES
from pose_analysis import analyze_posture, assess_posture, normalize_pose_keypoints  # noqa: F401  (re-exported)

posture_issues = list(POSTURE_ISSUES)
num_labels = len(posture_issues)
frames_per_clip = 16


def _tqdm(iterable, **kwargs):
    try:
        from tqdm import tqdm

        return tqdm(iterable, **kwargs)
    except ImportError:
        return iterable


def _device_type(device: Any) -> str:
    return torch.device(device).type


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Audio model
# ─────────────────────────────────────────────────────────────────────────────
MFCC_SHAPE = (40, 100)
SCATTER_SHAPE = (128, 100)
AUDIO_SR = 24000
HOP = 512


def pad_or_trim_feat(feat: np.ndarray, target_shape: Tuple[int, int]) -> np.ndarray:
    out = np.zeros(target_shape, dtype=np.float32)
    n0 = min(target_shape[0], feat.shape[0])
    n1 = min(target_shape[1], feat.shape[1])
    out[:n0, :n1] = feat[:n0, :n1]
    return out


def score_to_label(score: float) -> str:
    if score < 0.25:
        return "Bad"
    if score < 0.50:
        return "Average"
    if score < 0.75:
        return "Good"
    return "Great"


def _scattering1d(J: int, shape: int, Q: int):
    """
    kymatio's ``kymatio.torch`` also imports its 3-D module, which needs
    ``scipy.special.sph_harm`` (removed in recent SciPy).  Import the 1-D
    torch front-end directly so audio features work with any SciPy.
    """
    try:
        from kymatio.scattering1d.frontend.torch_frontend import ScatteringTorch1D as Scattering1D
    except ImportError:
        from kymatio.torch import Scattering1D
    return Scattering1D(J=J, shape=shape, Q=Q)


def extract_audio_features(audio_path, out_npy_path, sr=AUDIO_SR, n_mfcc=40, hop_length=HOP,
                           use_scattering=False, scattering_J=6, scattering_Q=8,
                           augment_func=None, specaug=False):
    """Feature files used to train the audio model (one file per recording)."""
    import librosa

    y, _ = librosa.load(audio_path, sr=sr)
    if augment_func is not None:
        y = augment_func(y)
    if use_scattering:
        target_len = 2 ** scattering_J * scattering_Q
        y = np.pad(y, (0, max(0, target_len - len(y))))[:target_len]
        x = torch.from_numpy(y).float().unsqueeze(0)
        features = _scattering1d(scattering_J, x.shape[-1], scattering_Q)(x).squeeze(0).numpy()
    else:
        features = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, hop_length=hop_length)
    np.save(out_npy_path, features)


def prepare_features(features_dir: str) -> np.ndarray:
    mfcc_files = sorted(glob.glob(os.path.join(features_dir, "*_mfcc.npy")))
    features = []
    for mfcc_file in mfcc_files:
        base = os.path.basename(mfcc_file)[: -len("_mfcc.npy")]
        scatter_file = os.path.join(features_dir, f"{base}_scatter.npy")
        if not os.path.exists(scatter_file):
            continue
        mfcc_feat = pad_or_trim_feat(np.load(mfcc_file), MFCC_SHAPE)
        scatter_feat = pad_or_trim_feat(np.load(scatter_file), SCATTER_SHAPE)
        features.append(np.concatenate([mfcc_feat.flatten(), scatter_feat.flatten()]))
    if not features:
        raise ValueError("No features found. Check your features directory and file naming.")
    return np.stack(features)


class AudioFeatureExtractor:
    """
    Training-compatible features for windows across a whole recording.

    Each window is long enough for 100 MFCC frames (≈2.1 s at 24 kHz); the
    scattering transform uses the first 512 samples of the window, exactly as
    ``extract_audio_features`` did for a whole file.
    """

    WINDOW = MFCC_SHAPE[1] * HOP + 2048
    MAX_WINDOWS = 30

    def __init__(self, J: int = 6, Q: int = 8):
        self._scatter_len = 2 ** J * Q
        self._scattering = _scattering1d(J, self._scatter_len, Q)

    def windows_from_file(self, audio_path: str) -> Tuple[List[np.ndarray], List[float]]:
        import librosa

        y, _ = librosa.load(audio_path, sr=AUDIO_SR, mono=True)
        if len(y) < self.WINDOW:
            y = np.pad(y, (0, self.WINDOW - len(y)))
        hop = max(self.WINDOW // 2, (len(y) - self.WINDOW) // max(1, self.MAX_WINDOWS - 1))
        starts = list(range(0, len(y) - self.WINDOW + 1, hop)) or [0]
        # Frame-level loudness decides which windows contain singing: most of
        # the window must be voiced, including its start (the scattering
        # features only look at the first 512 samples).
        frame_rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP)[0]
        active = frame_rms >= max(1e-3, 0.1 * float(np.percentile(frame_rms, 95)))
        n_frames = MFCC_SHAPE[1]
        keep = []
        for s in starts:
            f0 = s // HOP
            seg = active[f0:f0 + n_frames]
            keep.append(bool(seg.size) and bool(seg[0]) and seg.mean() >= 0.6)
        windows = [y[s:s + self.WINDOW] for s, k in zip(starts, keep) if k]
        times = [s / AUDIO_SR for s, k in zip(starts, keep) if k]
        return windows, times

    def features(self, window: np.ndarray) -> np.ndarray:
        import librosa

        mfcc = librosa.feature.mfcc(y=window, sr=AUDIO_SR, n_mfcc=MFCC_SHAPE[0], hop_length=HOP)
        x = torch.from_numpy(np.ascontiguousarray(window[: self._scatter_len])).float().unsqueeze(0)
        with torch.no_grad():
            scatter = self._scattering(x).squeeze(0).numpy()
        return np.concatenate([
            pad_or_trim_feat(mfcc, MFCC_SHAPE).flatten(),
            pad_or_trim_feat(scatter, SCATTER_SHAPE).flatten(),
        ])


class MultiLabelAudioRegressor(nn.Module):
    def __init__(self, input_dim, num_tasks=6, dropout=0.5):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout),
        )
        self.heads = nn.ModuleList([nn.Linear(64, 1) for _ in range(num_tasks)])

    def forward(self, x):
        x = self.shared(x)
        return torch.cat([h(x) for h in self.heads], dim=1)


def _state_dict(checkpoint: Any) -> Dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    return checkpoint


def load_audio_model(path: str, device: str = "cpu") -> MultiLabelAudioRegressor:
    state = _state_dict(torch.load(path, map_location=device, weights_only=False))
    input_dim = state["shared.0.weight"].shape[1]
    num_tasks = len([k for k in state if k.startswith("heads.") and k.endswith(".weight")])
    model = MultiLabelAudioRegressor(input_dim=input_dim, num_tasks=num_tasks)
    model.load_state_dict(state)
    return model.to(device).eval()


def grbas_label(value: float) -> str:
    """GRBAS ratings run 0 (normal) to 3 (severe): higher is worse."""
    return ["Normal", "Slight", "Moderate", "Severe"][int(np.clip(np.rint(value), 0, 3))]


def strain_to_ease(strain_grbas: np.ndarray) -> np.ndarray:
    """Map the GRBAS strain head (0–3, higher = more strain) to 0–1 'vocal ease'."""
    return 1.0 - np.clip(np.asarray(strain_grbas, dtype=np.float32) / 3.0, 0.0, 1.0)


def get_predictions_regression(model, data, device, categories=AUDIO_HEADS):
    """
    Human-readable predictions, one string per input row.

    The strain head predicts a GRBAS rating (0–3, higher is worse); the old
    helper labelled e.g. 2.0 (moderate strain) as "Great".
    """
    model.eval()
    with torch.no_grad():
        preds = model(data.to(device)).cpu().numpy()
    return [
        ", ".join(
            f"{cat}: {grbas_label(p) if 'strain' in cat.lower() else score_to_label(p)} ({p:.2f})"
            for cat, p in zip(categories, row)
        )
        for row in preds
    ]


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Posture classifier
# ─────────────────────────────────────────────────────────────────────────────
class PostureMLP(nn.Module):
    def __init__(self, input_dim=99, num_labels=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, num_labels),
        )

    def forward(self, x):
        return self.net(x)


def load_posture_model(path: str, device: str = "cpu") -> PostureMLP:
    state = _state_dict(torch.load(path, map_location=device, weights_only=False))
    model = PostureMLP(input_dim=state["net.0.weight"].shape[1], num_labels=state["net.4.weight"].shape[0])
    model.load_state_dict(state)
    return model.to(device).eval()


def _to_33x3(frame: np.ndarray) -> np.ndarray:
    """Coerce one stored pose frame to 33 × 3 float32 (pad or trim)."""
    if frame.shape != (33, 3):
        padded = np.zeros((33, 3), dtype=np.float32)
        h, w = min(frame.shape[0], 33), min(frame.shape[1], 3)
        padded[:h, :w] = frame[:h, :w]
        frame = padded
    return frame.astype(np.float32)


def _pose_frames(data: np.ndarray) -> List[Tuple[int, np.ndarray]]:
    """
    Every distinct frame of a stored pose array (frames × 33 × C, or 33 × C)
    as (frame index, 33 × 3 pose).  Clips with fewer detections than
    ``frames_per_clip`` are padded by repeating their last pose; those repeats
    are dropped so they don't count as extra training samples.
    """
    frames = data if data.ndim == 3 else data[None]
    out: List[Tuple[int, np.ndarray]] = []
    for idx, frame in enumerate(frames):
        frame = _to_33x3(frame)
        if out and np.array_equal(frame, out[-1][1]):
            continue
        out.append((idx, frame))
    return out


class PostureIssueDataset(torch.utils.data.Dataset):
    """
    Every distinct frame of every ``*_pose.npy`` clip, labelled by the posture
    rules in pose_analysis.py.

    ``__getitem__`` returns ``(pose, target)``: ``pose`` is the flattened
    33 × 3 landmarks, and ``target`` has shape (2, n_issues) — row 0 holds the
    labels, row 1 a mask that is 0 where the rule could not judge the issue
    from that frame (joints hidden, or a side-view check in a front-facing
    clip).  Use ``masked_bce_loss`` so those entries are ignored.

    ``groups`` gives the clip of each sample and ``index`` its (file, frame),
    so splits can keep a clip's near-identical frames together.
    """

    def __init__(self, pose_dir=None):
        self.pose_dir = pose_dir or os.path.join(os.getcwd(), "pose_data")
        self.posture_issues = posture_issues
        self.pose_files = sorted(
            os.path.join(root, f)
            for root, _, files in os.walk(self.pose_dir)
            for f in files
            if f.endswith("_pose.npy")
        )
        if not self.pose_files:
            raise ValueError(f"No pose files found in {self.pose_dir}")

        poses, labels, masks = [], [], []
        self.groups: List[int] = []
        self.index: List[Tuple[str, int]] = []
        for clip, path in enumerate(_tqdm(self.pose_files, desc="Generating posture labels")):
            try:
                frames = _pose_frames(np.load(path))
            except Exception as e:
                print(f"Skipping {path}: {e}")
                continue
            for frame_idx, frame in frames:
                assessment = assess_posture(frame)
                labels.append([float(bool(assessment[k])) for k in self.posture_issues])
                masks.append([0.0 if assessment[k] is None else 1.0 for k in self.posture_issues])
                poses.append(frame.reshape(-1))
                self.groups.append(clip)
                self.index.append((path, frame_idx))
        if not poses:
            raise ValueError(f"No usable pose frames in {self.pose_dir}")

        self.poses = torch.tensor(np.stack(poses), dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)
        self.mask = torch.tensor(masks, dtype=torch.float32)
        self._print_summary()

    def _print_summary(self) -> None:
        n_clips = len(set(self.groups))
        print(f"{len(self.poses)} frames from {n_clips} clips")
        print(f"{'issue':20s} {'judged':>7s} {'flagged':>8s}")
        for k, issue in enumerate(self.posture_issues):
            judged = int(self.mask[:, k].sum())
            flagged = int((self.labels[:, k] * self.mask[:, k]).sum())
            rate = f"{flagged / judged:.0%}" if judged else "–"
            print(f"{issue:20s} {judged:7d} {rate:>8s}")

    def __len__(self):
        return len(self.poses)

    def __getitem__(self, idx):
        return self.poses[idx], torch.stack([self.labels[idx], self.mask[idx]])


def masked_bce_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Binary cross-entropy over the issues a rule could judge.

    ``target`` is (batch, 2, n_issues): labels and mask, as returned by
    PostureIssueDataset.  Entries with mask 0 ("can't tell from this frame")
    contribute nothing, rather than teaching the model that the posture is fine.
    """
    labels, mask = target[:, 0], target[:, 1]
    loss = nn.functional.binary_cross_entropy_with_logits(logits.float(), labels, reduction="none")
    return (loss * mask).sum() / mask.sum().clamp(min=1.0)


def test_posture_classifier(model, pose_dir, batch_size=8, device="cpu"):
    """
    Probabilities for every distinct frame in ``pose_dir`` (same order as
    ``PostureIssueDataset(pose_dir).index``, which gives each frame's file).
    """
    if isinstance(model, str):
        model = load_posture_model(model, device)
    dataset = PostureIssueDataset(pose_dir)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model.eval()
    results = []
    with torch.no_grad():
        for poses, _ in loader:
            probs = torch.sigmoid(model(poses.to(device))).cpu().numpy()
            for row in probs:
                results.append({
                    issue: {"prob": float(p), "detected": bool(p > 0.5)}
                    for issue, p in zip(posture_issues, row)
                })
    return results


# ─────────────────────────────────────────────────────────────────────────────
# 3.  BlazePose training on MPII (offline tooling)
# ─────────────────────────────────────────────────────────────────────────────
# MPII joint ids: 0 r ankle, 1 r knee, 2 r hip, 3 l hip, 4 l knee, 5 l ankle,
# 6 pelvis, 7 thorax, 8 upper neck, 9 head top, 10 r wrist, 11 r elbow,
# 12 r shoulder, 13 l shoulder, 14 l elbow, 15 l wrist.
# Only joints with a true BlazePose counterpart are mapped (pelvis, thorax,
# neck and head top have none; the old table sent three of them to the nose).
MPII_TO_BLAZEPOSE = {
    0: 28, 1: 26, 2: 24, 3: 23, 4: 25, 5: 27,
    10: 16, 11: 14, 12: 12, 13: 11, 14: 13, 15: 15,
}
MAPPED_INDICES = sorted(MPII_TO_BLAZEPOSE.values())
CROP_SIZE = 256  # BlazePose landmark model input


def mpii_to_blazepose(keypoints: np.ndarray, visibility: np.ndarray, x0: float, y0: float, size: float) -> np.ndarray:
    """MPII (16, 2) pixel joints → BlazePose (33, 3) [x, y, visibility] in a square crop, x/y in [0, 1]."""
    out = np.zeros((33, 3), dtype=np.float32)
    for mpii_idx, blaze_idx in MPII_TO_BLAZEPOSE.items():
        x = (keypoints[mpii_idx, 0] - x0) / size
        y = (keypoints[mpii_idx, 1] - y0) / size
        inside = 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0
        out[blaze_idx] = (x, y, float(visibility[mpii_idx] > 0 and inside))
    return out


class MPIIBlazePoseDataset(torch.utils.data.Dataset):
    """
    MPII images + keypoint files produced by ``mpii_keyframes.py``
    (16×2 joints, 16 visibility flags, scale, centre).

    Each sample is a square crop around the annotated person (MPII ``scale``
    is the person height / 200 px), resized to 256×256 as the BlazePose
    landmark model expects, with joints expressed in crop coordinates.
    """

    def __init__(self, images_dir, keypoints_dir):
        self.images_dir = os.path.abspath(images_dir)
        self.keypoints_dir = os.path.abspath(keypoints_dir)
        for d in (self.images_dir, self.keypoints_dir):
            if not os.path.isdir(d):
                raise ValueError(f"Directory does not exist: {d}")
        keypoint_set = {f for f in os.listdir(self.keypoints_dir) if f.endswith(".npy")}
        self.valid_pairs = [
            (f, os.path.splitext(f)[0] + ".npy")
            for f in sorted(os.listdir(self.images_dir))
            if f.lower().endswith(".jpg") and os.path.splitext(f)[0] + ".npy" in keypoint_set
        ]
        if not self.valid_pairs:
            raise ValueError("No valid image-keypoint pairs found.")

    def __len__(self):
        return len(self.valid_pairs)

    def __getitem__(self, idx):
        import cv2

        img_name, kp_name = self.valid_pairs[idx]
        img = cv2.imread(os.path.join(self.images_dir, img_name))
        if img is None:
            raise ValueError(f"Failed to load image: {img_name}")
        kp = np.load(os.path.join(self.keypoints_dir, kp_name))
        joints = kp[:32].reshape(16, 2)
        visibility = kp[32:48]
        scale = float(kp[48]) if kp.shape[0] > 48 and kp[48] > 0 else None
        if scale is not None and kp.shape[0] >= 51:
            cx, cy = float(kp[49]), float(kp[50])
            size = scale * 200 * 1.25  # a little context around the person
        else:  # no annotation: use the whole image
            h, w = img.shape[:2]
            cx, cy, size = w / 2, h / 2, float(max(h, w))
        x0, y0 = cx - size / 2, cy - size / 2
        # Affine crop handles boxes that extend past the image edge.
        m = np.array([[CROP_SIZE / size, 0, -x0 * CROP_SIZE / size],
                      [0, CROP_SIZE / size, -y0 * CROP_SIZE / size]], dtype=np.float32)
        crop = cv2.warpAffine(img, m, (CROP_SIZE, CROP_SIZE), borderValue=(0, 0, 0))
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        img_tensor = torch.from_numpy(crop).permute(2, 0, 1).float() / 255.0
        target = mpii_to_blazepose(joints, visibility, x0, y0, size)
        return img_tensor, torch.from_numpy(target)


def compute_loss(pred, target):
    """MSE on mapped, visible joints only.  pred/target: (B, 33, ≥2)."""
    if isinstance(pred, (list, tuple)):  # e.g. BlazePoseLandmark returns (flag, landmarks)
        candidates = [p for p in pred if torch.is_tensor(p) and p.dim() == 3 and p.shape[1] >= 33]
        pred = candidates[0] if candidates else pred[0]
    target = target.to(pred.device)
    if pred.dim() != 3 or pred.shape[1] < 33:
        raise ValueError(
            f"compute_loss expects (B, 33, C) landmarks, got {tuple(pred.shape)}. "
            "Note: MediaPipePyTorch's BlazePose is the person *detector*; train "
            "BlazePoseLandmark for 33-point landmarks."
        )
    idx = torch.tensor(MAPPED_INDICES, device=pred.device)
    p = pred[:, idx, :2]
    t = target[:, idx, :2]
    mask = (target[:, idx, 2:3] > 0).float()
    return ((p - t) ** 2 * mask).sum() / mask.sum().clamp(min=1.0) / 2


def _blazepose_class():
    import sys

    sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "MediaPipePyTorch"))
    try:
        from blazepose_landmark import BlazePoseLandmark  # type: ignore

        return BlazePoseLandmark
    except ImportError as exc:
        raise ImportError("Clone MediaPipePyTorch next to the project to train BlazePose.") from exc


def _run_epoch(model, loader, loss_fn, device, optimizer=None, scaler=None, accumulation_steps=1):
    training = optimizer is not None
    model.train(training)
    dev_type = _device_type(device)
    total, n = 0.0, 0
    if training:
        optimizer.zero_grad()
    with torch.set_grad_enabled(training):
        for step, (x, y) in enumerate(_tqdm(loader, desc="train" if training else "eval", leave=False)):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=dev_type, enabled=dev_type == "cuda"):
                out = model(x)
                loss = loss_fn(out, y)
            if training:
                scaler.scale(loss / accumulation_steps).backward()
                if (step + 1) % accumulation_steps == 0 or step + 1 == len(loader):
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
            total += loss.item() * x.size(0)
            n += x.size(0)
    return total / max(1, n)


def _split(dataset, train_frac: float = 0.7, val_frac: float = 0.15, seed: int = 0):
    """
    70/15/15 train/val/test split.  When the dataset has ``groups`` (one id per
    clip), whole clips go to one split, so frames from the same video never
    appear in both training and evaluation.
    """
    gen = torch.Generator().manual_seed(seed)
    groups = getattr(dataset, "groups", None)
    if groups is None:
        n = len(dataset)
        n_train, n_val = int(train_frac * n), int(val_frac * n)
        return random_split(dataset, [n_train, n_val, n - n_train - n_val], generator=gen)

    clips = sorted(set(groups))
    if len(clips) < 3:
        raise ValueError(f"Need pose data from at least 3 videos to split train/val/test; found {len(clips)}.")
    order = [clips[i] for i in torch.randperm(len(clips), generator=gen).tolist()]
    n_val = max(1, round(val_frac * len(order)))
    n_train = min(max(1, round(train_frac * len(order))), len(order) - n_val)
    split_of = {c: 0 for c in order[:n_train]}
    split_of.update({c: 1 for c in order[n_train:n_train + n_val]})
    indices: List[List[int]] = [[], [], []]
    for i, g in enumerate(groups):
        indices[split_of.get(g, 2)].append(i)
    print(f"Split by clip: {n_train} / {n_val} / {len(order) - n_train - n_val} clips "
          f"→ {len(indices[0])} / {len(indices[1])} / {len(indices[2])} frames (train / val / test)")
    return tuple(Subset(dataset, idx) for idx in indices)


def _fit(model, full_dataset, loss_fn, *, num_epochs, batch_size, lr, weight_decay, patience,
         device, save_path, extra_checkpoint=None, accumulation_steps=1, scheduler_patience=3,
         min_epochs=0):
    """
    Generic train / validate / test loop.  ``accumulation_steps`` > 1 is only
    useful when GPU memory limits the batch size (BlazePose images); for small
    models it just cuts the number of updates.  The learning rate is halved
    after ``scheduler_patience`` epochs without validation improvement.

    For the first ``min_epochs`` epochs no checkpoint is selected, the learning
    rate is not reduced and early stopping is off: a model that answers "no"
    to everything can have the lowest validation loss early on, and selecting
    it ends training before anything useful is learned.
    """
    train_ds, val_ds, test_ds = _split(full_dataset)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError("Not enough data for a training and a validation split; add more videos.")
    pin = _device_type(device) == "cuda"
    loaders = [
        DataLoader(ds, batch_size=batch_size, shuffle=(ds is train_ds), num_workers=2, pin_memory=pin)
        for ds in (train_ds, val_ds, test_ds)
    ]
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=scheduler_patience
    )
    scaler = torch.amp.GradScaler(_device_type(device), enabled=_device_type(device) == "cuda")

    best, bad_epochs = float("inf"), 0
    for epoch in range(num_epochs):
        train_loss = _run_epoch(model, loaders[0], loss_fn, device, optimizer, scaler, accumulation_steps)
        val_loss = _run_epoch(model, loaders[1], loss_fn, device)
        print(f"Epoch {epoch + 1}: train={train_loss:.6f}  val={val_loss:.6f}")
        if epoch + 1 < min_epochs:
            continue  # warm-up
        scheduler.step(val_loss)
        if val_loss < best:
            best, bad_epochs = val_loss, 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": best,
                **(extra_checkpoint or {}),
            }, save_path)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print("Early stopping triggered.")
                break

    if os.path.exists(save_path):
        model.load_state_dict(torch.load(save_path, map_location=device, weights_only=False)["model_state_dict"])
    if len(test_ds):
        print(f"Test loss: {_run_epoch(model, loaders[2], loss_fn, device):.6f}")
    return model


def train_blazepose_on_mpii(images_dir: str, keypoints_dir: str, num_epochs=20, batch_size=8, lr=1e-4,
                            weight_decay=1e-4, patience=5, device="cuda",
                            save_path: str = "blazepose_trained.pth"):
    model = _blazepose_class()()
    return _fit(model, MPIIBlazePoseDataset(images_dir, keypoints_dir), compute_loss,
                num_epochs=num_epochs, batch_size=batch_size, lr=lr, weight_decay=weight_decay,
                patience=patience, device=device, save_path=save_path, accumulation_steps=4)


def train_posture_classifier(num_epochs=150, batch_size=32, lr=1e-3, weight_decay=1e-4, patience=20,
                             device="cpu", pose_dir=None,
                             save_path: str = "best_posture_estimator_model.pth"):
    """
    Train PostureMLP on rule-labelled pose clips.

    The model is tiny, so the CPU is fine.  The first 60 epochs are a warm-up
    (no checkpoint selection, early stopping or learning-rate cuts).  With the
    old settings (gradient accumulation of 4, the learning rate halved after 2
    flat epochs and the best checkpoint picked from epoch 1) training stopped
    on a model that answered "no" to everything.
    """
    dataset = PostureIssueDataset(pose_dir)
    model = PostureMLP(input_dim=dataset.poses.shape[1], num_labels=len(dataset.posture_issues))
    return _fit(model, dataset, masked_bce_loss, num_epochs=num_epochs, batch_size=batch_size,
                lr=lr, weight_decay=weight_decay, patience=patience, device=device, save_path=save_path,
                extra_checkpoint={"posture_issues": dataset.posture_issues},
                scheduler_patience=max(3, patience // 3), min_epochs=min(60, num_epochs))


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Pose extraction for building training data
# ─────────────────────────────────────────────────────────────────────────────
def process_single_video(args):
    """(video_path, out_npy_path, fpc) → saves (fpc, 33, 3) normalised landmarks."""
    import cv2

    from pose_analysis import PoseEstimator, to_classifier_input

    video_path, out_npy_path, fpc = args[0], args[1], args[-1]
    estimator = PoseEstimator(video=False, accurate=True)
    cap = cv2.VideoCapture(video_path)
    try:
        if not cap.isOpened():
            print(f"Cannot open: {video_path}")
            return False
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        interval = max(1, total // fpc) if total > fpc else 1
        poses, frame_idx = [], 0
        while len(poses) < fpc:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % interval == 0:
                lm = estimator.detect(frame)
                if lm is not None:
                    poses.append(to_classifier_input(lm))
            frame_idx += 1
        if not poses:
            return False
        while len(poses) < fpc:
            poses.append(poses[-1])
        np.save(out_npy_path, np.stack(poses[:fpc]))
        return True
    except Exception as e:
        print(f"Error processing {video_path}: {e}")
        return False
    finally:
        cap.release()
        estimator.close()


def extract_pose_keypoints_from_videos_parallel(video_dir, out_dir, blazepose_model=None, device="cpu", num_workers=4):
    """
    Walk ``video_dir/<activity>/*.mp4|avi`` and write ``*_pose.npy`` files.
    ``blazepose_model`` / ``device`` are accepted for compatibility but unused:
    landmarks come from MediaPipe BlazePose in each worker.
    """
    import multiprocessing as mp_proc

    os.makedirs(out_dir, exist_ok=True)
    args_list = []
    for activity in sorted(os.listdir(video_dir)):
        activity_dir = os.path.join(video_dir, activity)
        if not os.path.isdir(activity_dir):
            continue
        act_out = os.path.join(out_dir, activity)
        os.makedirs(act_out, exist_ok=True)
        for f in sorted(os.listdir(activity_dir)):
            if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                args_list.append((
                    os.path.join(activity_dir, f),
                    os.path.join(act_out, os.path.splitext(f)[0] + "_pose.npy"),
                    frames_per_clip,
                ))
    if not args_list:
        print(f"No videos found in {video_dir}")
        return 0
    ctx = mp_proc.get_context("spawn")  # safe with torch / mediapipe threads
    with ctx.Pool(num_workers) as pool:
        done = sum(_tqdm(pool.imap(process_single_video, args_list), total=len(args_list),
                         desc="Extracting pose keypoints"))
    print(f"Processed {done}/{len(args_list)} videos.")
    return done


def normalize_poses_from_npy(npy_path, out_path=None):
    poses = np.load(npy_path)
    normalized = np.array([normalize_pose_keypoints(p) for p in poses])
    np.save(out_path or npy_path, normalized)
    return normalized


def normalize_poses_directory(input_dir, output_dir=None):
    """Normalisation is idempotent; kept for older pose files."""
    count = 0
    for activity in sorted(os.listdir(input_dir)):
        adir = os.path.join(input_dir, activity)
        if not os.path.isdir(adir):
            continue
        odir = os.path.join(output_dir, activity) if output_dir else None
        if odir:
            os.makedirs(odir, exist_ok=True)
        for f in os.listdir(adir):
            if f.endswith("_pose.npy"):
                normalize_poses_from_npy(os.path.join(adir, f), os.path.join(odir, f) if odir else None)
                count += 1
    print(f"Normalised {count} pose files.")
    return count
