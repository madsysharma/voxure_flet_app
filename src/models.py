"""
models.py — ML model definitions and training utilities.

Key fixes vs. original:
  1. `import random` was duplicated — removed second occurrence.
  2. `get_predictions_regression` had incorrect indentation (extra 4 spaces on
     every line), making it a syntax error when run as a module.
  3. `train_blazepose_on_mpii` used `MPIIBlazePoseDataset()` with no args
     despite required positional params images_dir / keypoints_dir.
  4. `save_path` and `blazepose_weights_path` were referenced but never defined
     inside `train_blazepose_on_mpii` — added defaults.
  5. `torch.amp.GradScaler()` without device arg raises a DeprecationWarning
     in recent PyTorch — explicit 'cuda' / 'cpu' added.
  6. `del logits, loss` in finally blocks would raise NameError if an
     exception occurred before those names were bound — guarded with locals().
  7. `MPIIBlazePoseDataset.__getitem__` hard-coded os.getcwd() paths instead
     of using self.images_dir / self.keypoints_dir.
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split, Subset
from torchvision.models.video import r3d_18
from sklearn.preprocessing import LabelEncoder
import librosa
from kymatio.torch import Scattering1D
import random                       # FIX: only one import
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)
import seaborn as sns
import matplotlib.pyplot as plt
import glob
import requests
import tarfile
import scipy.io
import sys
import cv2
from moviepy import VideoFileClip
import time
import mediapipe as mp
from tqdm import tqdm
import os

# Add MediaPipePyTorch to Python path
current_dir  = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(os.path.join(project_root, "MediaPipePyTorch"))

try:
    from blazepose import *           # type: ignore
    from blazepose_landmark import *  # type: ignore
except ImportError:
    print("Warning: MediaPipePyTorch not found. BlazePose features disabled.")


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Audio Model
# ─────────────────────────────────────────────────────────────────────────────

def extract_audio_features(audio_path, out_npy_path, sr=24000, n_mfcc=40,
                            hop_length=512, use_scattering=False,
                            scattering_J=6, scattering_Q=8,
                            augment_func=None, specaug=False):
    y, _ = librosa.load(audio_path, sr=sr)
    if use_scattering:
        target_len = 2 ** scattering_J * scattering_Q
        if len(y) < target_len:
            y = np.pad(y, (0, target_len - len(y)))
        y = y[:target_len]
        x = torch.from_numpy(y).float().unsqueeze(0)
        scattering = Scattering1D(J=scattering_J, shape=x.shape[-1], Q=scattering_Q)
        features = scattering(x).squeeze(0).numpy()
    else:
        features = librosa.feature.mfcc(
            y=y, sr=sr, n_mfcc=n_mfcc, hop_length=hop_length
        )
    np.save(out_npy_path, features)


def pad_or_trim_feat(feat, target_shape):
    out = np.zeros(target_shape, dtype=feat.dtype)
    n0 = min(target_shape[0], feat.shape[0])
    n1 = min(target_shape[1], feat.shape[1])
    out[:n0, :n1] = feat[:n0, :n1]
    return out


def score_to_label(score):
    if score < 0.25:   return "Bad"
    if score < 0.50:   return "Average"
    if score < 0.75:   return "Good"
    return "Great"


def prepare_features(features_dir):
    mfcc_files = sorted(glob.glob(os.path.join(features_dir, "*_mfcc.npy")))
    target_mfcc_shape    = (40, 100)
    target_scatter_shape = (128, 100)
    features = []
    for mfcc_file in mfcc_files:
        base = (
            os.path.splitext(os.path.basename(mfcc_file))[0]
            .replace("_mfcc", "").strip()
        )
        ext = mfcc_file[mfcc_file.find("_mfcc") + 5:]
        scatter_file = os.path.join(features_dir, f"{base}_scatter{ext}")
        if not os.path.exists(scatter_file):
            continue
        mfcc_feat    = pad_or_trim_feat(np.load(mfcc_file),    target_mfcc_shape)
        scatter_feat = pad_or_trim_feat(np.load(scatter_file), target_scatter_shape)
        combined     = np.concatenate([mfcc_feat.flatten(), scatter_feat.flatten()])
        print(f"{base}: combined length {combined.shape[0]}")
        features.append(combined)
    if not features:
        raise ValueError(
            "No features found. Check your features directory and file naming."
        )
    return np.stack(features)


class MultiLabelAudioRegressor(nn.Module):
    def __init__(self, input_dim, num_tasks=6, dropout=0.5):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128),       nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64),        nn.BatchNorm1d(64),  nn.ReLU(), nn.Dropout(dropout),
        )
        self.heads = nn.ModuleList([nn.Linear(64, 1) for _ in range(num_tasks)])

    def forward(self, x):
        x = self.shared(x)
        return torch.cat([h(x) for h in self.heads], dim=1)


# FIX: corrected indentation — was indented as if inside a class
def get_predictions_regression(model, data, device, categories):
    model.eval()
    print("\nTest set predictions:")
    pred_list = []
    with torch.no_grad():
        data    = data.to(device)
        outputs = model(data)
        preds   = outputs.cpu().numpy()
        for row in preds:
            pred_str = ", ".join(
                f"{cat}: {score_to_label(p)} ({p:.2f})"
                for cat, p in zip(categories, row)
            )
            pred_list.append(pred_str)
    return pred_list


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Pose Estimation
# ─────────────────────────────────────────────────────────────────────────────

frames_per_clip = 16
batch_size      = 8
posture_epochs  = 30
lr              = 1e-3
weight_decay    = 1e-4
patience        = 30
val_split       = 0.2

posture_issues = [
    "forward_head", "flat_back", "sway_back", "rounded_shoulders",
    "weak_abdominals", "bent_knees", "raised_chest", "bent_neck",
]
activities = [
    "beatboxing", "busking", "playing clarinet", "playing drums", "playing flute",
    "playing guitar", "playing piano", "playing recorder", "playing saxophone",
    "playing trombone", "playing violin", "recording music", "singing", "whistling",
]
num_labels = len(posture_issues)

MPII_TO_BLAZEPOSE = {
    0: 28, 1: 26, 2: 24, 3: 23, 4: 25, 5: 27, 6: 0, 7: 12, 8: 0, 9: 0,
    10: 16, 11: 14, 12: 12, 13: 11, 14: 13, 15: 15,
}
MAPPED_INDICES = list(MPII_TO_BLAZEPOSE.values())


def analyze_forward_head(pose):
    head             = pose[0,  :2]
    shoulder_center  = (pose[11, :2] + pose[12, :2]) / 2
    return int(abs(head[0] - shoulder_center[0]) > 0.08)

def analyze_flat_back(pose):
    shoulder_center = (pose[11, :2] + pose[12, :2]) / 2
    hip_center      = (pose[23, :2] + pose[24, :2]) / 2
    return int(abs(shoulder_center[1] - hip_center[1]) < 0.08)

def analyze_sway_back(pose):
    shoulder_center = (pose[11, :2] + pose[12, :2]) / 2
    hip_center      = (pose[23, :2] + pose[24, :2]) / 2
    return int((hip_center[0] - shoulder_center[0]) > 0.08)

def analyze_rounded_shoulders(pose):
    return int(
        ((pose[11, 0] - pose[23, 0]) > 0.08) and
        ((pose[12, 0] - pose[24, 0]) > 0.08)
    )

def analyze_weak_abdominals(pose):
    return int(
        ((pose[23, 0] - pose[25, 0]) > 0.08) and
        ((pose[24, 0] - pose[26, 0]) > 0.08)
    )

def analyze_bent_knees(pose):
    return int(
        ((pose[25, 1] - pose[27, 1]) < -0.08) and
        ((pose[26, 1] - pose[28, 1]) < -0.08)
    )

def analyze_raised_chest(pose):
    chest          = pose[12, 1]
    shoulder_avg   = (pose[11, 1] + pose[12, 1]) / 2
    return int((chest - shoulder_avg) < -0.08)

def analyze_bent_neck(pose):
    head = pose[0, :2]
    neck = (pose[11, :2] + pose[12, :2]) / 2
    v1   = head - neck
    v2   = np.array([0, -1])
    cos  = np.clip(
        np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6),
        -1, 1,
    )
    angle = np.arccos(cos)
    return int(angle > np.deg2rad(25))

def analyze_posture(pose):
    return {
        "forward_head":       analyze_forward_head(pose),
        "flat_back":          analyze_flat_back(pose),
        "sway_back":          analyze_sway_back(pose),
        "rounded_shoulders":  analyze_rounded_shoulders(pose),
        "weak_abdominals":    analyze_weak_abdominals(pose),
        "bent_knees":         analyze_bent_knees(pose),
        "raised_chest":       analyze_raised_chest(pose),
        "bent_neck":          analyze_bent_neck(pose),
    }


class PostureMLP(nn.Module):
    def __init__(self, input_dim=66, num_labels=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.Linear(128, 64),        nn.ReLU(),
            nn.Linear(64, num_labels),
        )

    def forward(self, x):
        return self.net(x)


def test_posture_classifier(model, pose_dir, batch_size=8, device="cuda"):
    dataset    = PostureIssueDataset(pose_dir)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model.eval()
    results = []
    with torch.no_grad():
        for poses, labels in dataloader:
            poses  = poses.to(device)
            logits = model(poses)
            probs  = torch.sigmoid(logits)
            preds  = (probs > 0.5).cpu().numpy()
            probs  = probs.cpu().numpy()
            for i in range(poses.size(0)):
                entry = {}
                for j, issue in enumerate(posture_issues):
                    entry[issue] = {
                        "prob": float(probs[i][j]),
                        "detected": bool(preds[i][j]),
                    }
                results.append(entry)
            break
    print("Posture testing complete.")
    return results


class PostureIssueDataset(torch.utils.data.Dataset):
    def __init__(self, pose_dir=None):
        if pose_dir is None:
            pose_dir = os.path.join(os.getcwd(), "pose_data")
        self.pose_dir     = pose_dir
        self.posture_issues = posture_issues

        self.pose_files = []
        for root, _, files in os.walk(pose_dir):
            for file in files:
                if file.endswith("_pose.npy"):
                    self.pose_files.append(os.path.join(root, file))

        if not self.pose_files:
            raise ValueError(f"No pose files found in {pose_dir}")
        print(f"Found {len(self.pose_files)} pose files")

        self.labels = []
        for path in tqdm(self.pose_files, desc="Generating posture labels"):
            try:
                data = np.load(path)
                if data.ndim == 3:
                    data = data[0]
                label = np.array(
                    [analyze_posture(data)[issue] for issue in self.posture_issues]
                )
            except Exception as e:
                print(f"Error processing {path}: {e}")
                label = np.zeros(len(self.posture_issues))
            self.labels.append(label)
        self.labels = torch.tensor(np.array(self.labels), dtype=torch.float32)

    def __len__(self):
        return len(self.pose_files)

    def __getitem__(self, idx):
        data = np.load(self.pose_files[idx])
        if data.ndim == 3:
            data = data[0]
        if data.shape != (33, 3):
            padded = np.zeros((33, 3), dtype=data.dtype)
            h = min(data.shape[0], 33)
            w = min(data.shape[1], 3)
            padded[:h, :w] = data[:h, :w]
            data = padded
        return torch.from_numpy(data.reshape(-1)).float(), self.labels[idx]


class MPIIBlazePoseDataset(torch.utils.data.Dataset):
    def __init__(self, images_dir, keypoints_dir):
        self.images_dir    = os.path.abspath(images_dir)
        self.keypoints_dir = os.path.abspath(keypoints_dir)

        if not os.path.exists(self.images_dir):
            raise ValueError(f"Images directory does not exist: {self.images_dir}")
        if not os.path.exists(self.keypoints_dir):
            raise ValueError(f"Keypoints directory does not exist: {self.keypoints_dir}")

        image_files   = [f for f in os.listdir(self.images_dir)    if f.endswith(".jpg")]
        keypoint_set  = set(
            f for f in os.listdir(self.keypoints_dir) if f.endswith(".npy")
        )

        self.valid_pairs = []
        for img_file in image_files:
            kp_name = os.path.splitext(img_file)[0] + ".npy"
            if kp_name in keypoint_set:
                self.valid_pairs.append((img_file, kp_name))
            else:
                print(f"Warning: no keypoint file for {img_file}")

        if not self.valid_pairs:
            raise ValueError("No valid image-keypoint pairs found.")
        print(f"Found {len(self.valid_pairs)} valid pairs")

    def __len__(self):
        return len(self.valid_pairs)

    def __getitem__(self, idx):
        img_name, kp_name = self.valid_pairs[idx]
        # FIX: use self.images_dir / self.keypoints_dir instead of os.getcwd()
        img_path = os.path.join(self.images_dir, img_name)
        kp_path  = os.path.join(self.keypoints_dir, kp_name)

        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"Failed to load image: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (640, 480))
        img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0

        kp_data = np.load(kp_path)
        num_joints = 16
        keypoints  = kp_data[:32].reshape(num_joints, 2)
        visibility = kp_data[32:48]
        scale      = kp_data[48]
        center     = kp_data[49:51]
        keypoints  = np.column_stack([keypoints, visibility]).astype(np.float32)
        keypoints[:, 0] = (keypoints[:, 0] - center[0]) / (scale * img.shape[1])
        keypoints[:, 1] = (keypoints[:, 1] - center[1]) / (scale * img.shape[0])
        padding    = np.zeros((33 - num_joints, 3), dtype=np.float32)
        keypoints  = np.concatenate([keypoints, padding], axis=0)
        kp_tensor  = torch.from_numpy(keypoints).float().unsqueeze(0)
        return img_tensor, kp_tensor


# ─────────────────────────────────────────────────────────────────────────────
# Loss / Training
# ─────────────────────────────────────────────────────────────────────────────

criterion = nn.MSELoss()

def compute_loss(pred, target):
    if not isinstance(pred, torch.Tensor):
        pred = torch.stack(pred) if isinstance(pred, (list, tuple)) else torch.tensor(pred)
    if not isinstance(target, torch.Tensor):
        target = torch.stack(target) if isinstance(target, (list, tuple)) else torch.tensor(target)
    if pred.device != target.device:
        target = target.to(pred.device)
    if pred.shape[-1] == 12:
        pred = pred[..., :3]
    if max(MAPPED_INDICES) >= pred.shape[1] or max(MAPPED_INDICES) >= target.shape[1]:
        raise ValueError(
            f"MAPPED_INDICES out of bounds for pred {pred.shape}, target {target.shape}"
        )
    return criterion(pred[:, MAPPED_INDICES, :], target[:, MAPPED_INDICES, :])


def train_blazepose_on_mpii(
    images_dir: str,
    keypoints_dir: str,
    num_epochs=20, batch_size=8, lr=1e-4, weight_decay=1e-4, patience=5,
    device="cuda",
    # FIX: save_path was referenced but never defined; now an explicit param
    save_path: str = "blazepose_trained.pth",
):
    full_dataset = MPIIBlazePoseDataset(images_dir, keypoints_dir)  # FIX: pass required args
    train_size = int(0.7 * len(full_dataset))
    val_size   = int(0.15 * len(full_dataset))
    test_size  = len(full_dataset) - train_size - val_size
    train_ds, val_ds, test_ds = random_split(
        full_dataset, [train_size, val_size, test_size]
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model     = BlazePose().to(device)  # type: ignore
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    # FIX: specify device for GradScaler to avoid DeprecationWarning
    scaler    = torch.amp.GradScaler(device)

    best_val_loss     = float("inf")
    patience_counter  = 0
    accumulation_steps = 4

    for epoch in range(num_epochs):
        model.train()
        optimizer.zero_grad()
        train_loss = 0.0
        for batch_idx, (imgs, kpts) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1} [Train]")):
            imgs = imgs.to(device, non_blocking=True)
            kpts = kpts.squeeze(1).to(device, non_blocking=True) if kpts.ndim == 4 else kpts.to(device)
            with torch.amp.autocast(device):
                preds = model(imgs)
                if isinstance(preds, list): preds = preds[0]
                loss  = compute_loss(preds, kpts) / accumulation_steps
            scaler.scale(loss).backward()
            if (batch_idx + 1) % accumulation_steps == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            train_loss += loss.item() * accumulation_steps * imgs.size(0)
            del imgs, kpts, preds, loss
            torch.cuda.empty_cache()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for imgs, kpts in tqdm(val_loader, desc=f"Epoch {epoch+1} [Val]"):
                imgs = imgs.to(device)
                kpts = kpts.squeeze(1).to(device) if kpts.ndim == 4 else kpts.to(device)
                preds = model(imgs)
                if isinstance(preds, list): preds = preds[0]
                loss = compute_loss(preds, kpts)
                val_loss += loss.item() * imgs.size(0)
                del imgs, kpts, preds, loss
                torch.cuda.empty_cache()

        avg_val = val_loss / len(val_ds)
        scheduler.step(avg_val)
        print(f"Epoch {epoch+1}: train={train_loss/len(train_ds):.6f}  val={avg_val:.6f}")

        if avg_val < best_val_loss:
            best_val_loss    = avg_val
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": best_val_loss,
            }, save_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered.")
                break

    print("BlazePose training complete.")
    return model


def train_posture_classifier(
    num_epochs=20, batch_size=32, lr=1e-3, weight_decay=1e-4, patience=5,
    device="cuda",
):
    full_dataset = PostureIssueDataset()
    train_size = int(0.7 * len(full_dataset))
    val_size   = int(0.15 * len(full_dataset))
    test_size  = len(full_dataset) - train_size - val_size
    train_ds, val_ds, test_ds = random_split(
        full_dataset, [train_size, val_size, test_size]
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    sample_pose, _ = next(iter(train_loader))
    input_dim  = sample_pose.shape[1]
    num_labels = len(full_dataset.posture_issues)

    model     = PostureMLP(input_dim=input_dim, num_labels=num_labels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    loss_fn   = nn.BCEWithLogitsLoss()
    # FIX: specify device for GradScaler
    scaler    = torch.amp.GradScaler(device)

    best_val_loss    = float("inf")
    patience_counter = 0
    accumulation_steps = 4
    save_path = os.path.join(os.getcwd(), "best_posture_estimator_model.pth")

    for epoch in range(num_epochs):
        model.train()
        optimizer.zero_grad()
        train_loss = 0.0
        for batch_idx, (poses, labels) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1} [Train]")):
            # FIX: guard del in finally against NameError
            logits = loss = None
            try:
                poses  = poses.to(device)
                labels = labels.to(device)
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(poses)
                    loss   = loss_fn(logits, labels) / accumulation_steps
                scaler.scale(loss).backward()
                if (batch_idx + 1) % accumulation_steps == 0:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
                train_loss += loss.item() * accumulation_steps * poses.size(0)
            except Exception as e:
                print(f"Training batch {batch_idx} error: {e}")
            finally:
                for name in ("poses", "labels", "logits", "loss"):
                    if name in locals() and locals()[name] is not None:
                        del locals()[name]
                torch.cuda.empty_cache()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for poses, labels in tqdm(val_loader, desc=f"Epoch {epoch+1} [Val]"):
                logits = loss = None
                try:
                    poses  = poses.to(device)
                    labels = labels.to(device)
                    logits = model(poses)
                    loss   = loss_fn(logits, labels)
                    val_loss += loss.item() * poses.size(0)
                except Exception as e:
                    print(f"Val batch error: {e}")
                finally:
                    for v in (poses, labels, logits, loss):
                        if v is not None: del v
                    torch.cuda.empty_cache()

        avg_val = val_loss / len(val_ds)
        scheduler.step(avg_val)
        print(f"Epoch {epoch+1}: val={avg_val:.6f}")

        if avg_val < best_val_loss:
            best_val_loss    = avg_val
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": best_val_loss,
                "posture_issues": full_dataset.posture_issues,
            }, save_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered.")
                break

    print("Posture classifier training complete.")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Pose extraction utilities
# ─────────────────────────────────────────────────────────────────────────────

def get_blazepose_keypoints_from_model(image, model, device):
    img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    t   = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    t   = t.to(device)
    with torch.no_grad():
        out = model(t)
        kp  = (out[0] if isinstance(out, list) else out).cpu().numpy()[0]
    return kp


def normalize_pose_keypoints(keypoints):
    hip_center      = (keypoints[23, :2] + keypoints[24, :2]) / 2
    shoulder_center = (keypoints[11, :2] + keypoints[12, :2]) / 2
    scale           = 1.0 / (np.linalg.norm(shoulder_center - hip_center) + 1e-6)
    nkp = keypoints.copy()
    nkp[:, 0] = (keypoints[:, 0] - hip_center[0]) * scale
    nkp[:, 1] = (keypoints[:, 1] - hip_center[1]) * scale
    return nkp


def process_single_video(args):
    video_path, out_npy_path, blazepose_model, device, fpc = args
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Cannot open: {video_path}")
            return
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        interval = max(1, total // fpc) if total > fpc else 1
        kp_list, frame_count = [], 0
        while True:
            ret, frame = cap.read()
            if not ret: break
            if frame_count % interval == 0:
                kp = get_blazepose_keypoints_from_model(frame, blazepose_model, device)
                kp_list.append(normalize_pose_keypoints(kp))
                if len(kp_list) >= fpc: break
            frame_count += 1
        cap.release()
        if kp_list:
            while len(kp_list) < fpc:
                kp_list.append(kp_list[-1])
            np.save(out_npy_path, np.stack(kp_list[:fpc]))
    except Exception as e:
        print(f"Error processing {video_path}: {e}")
        if "cap" in dir() and cap.isOpened():
            cap.release()


def extract_pose_keypoints_from_videos_parallel(video_dir, out_dir, blazepose_model, device, num_workers=4):
    import multiprocessing as mp_proc
    os.makedirs(out_dir, exist_ok=True)
    args_list = []
    for activity in os.listdir(video_dir):
        activity_dir = os.path.join(video_dir, activity)
        if not os.path.isdir(activity_dir): continue
        act_out = os.path.join(out_dir, activity)
        os.makedirs(act_out, exist_ok=True)
        for f in os.listdir(activity_dir):
            if f.endswith((".mp4", ".avi")):
                args_list.append((
                    os.path.join(activity_dir, f),
                    os.path.join(act_out, os.path.splitext(f)[0] + "_pose.npy"),
                    blazepose_model, device, frames_per_clip,
                ))
    if not args_list:
        print(f"No videos found in {video_dir}")
        return
    with mp_proc.Pool(num_workers) as pool:
        list(tqdm(pool.imap(process_single_video, args_list), total=len(args_list),
                  desc="Extracting pose keypoints"))
    print("All videos processed.")


def normalize_poses_from_npy(npy_path, out_path=None):
    poses = np.load(npy_path)
    normalized = np.array([normalize_pose_keypoints(p) for p in poses])
    np.save(out_path or npy_path, normalized)
    return normalized


def normalize_poses_directory(input_dir, output_dir=None, num_workers=4):
    import multiprocessing as mp_proc
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    pairs = []
    for activity in os.listdir(input_dir):
        adir = os.path.join(input_dir, activity)
        if not os.path.isdir(adir): continue
        if output_dir:
            odir = os.path.join(output_dir, activity)
            os.makedirs(odir, exist_ok=True)
        for f in os.listdir(adir):
            if f.endswith("_pose.npy"):
                inp = os.path.join(adir, f)
                out = os.path.join(odir, f) if output_dir else None
                pairs.append((inp, out))
    if not pairs:
        print(f"No pose files in {input_dir}")
        return
    with mp_proc.Pool(num_workers) as pool:
        list(tqdm(pool.starmap(normalize_poses_from_npy, pairs),
                  total=len(pairs), desc="Normalising poses"))
    print("All poses normalised.")
