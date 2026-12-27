#!/usr/bin/env python3
"""
Two-video movement comparison using MediaPipe Pose Landmarker.

Features
--------
- MediaPipe Tasks Pose Landmarker (33 landmarks)
- Fixed-rate frame sampling
- Optional audio-envelope synchronization through FFmpeg + SciPy
- Manual synchronization offset
- 3D joint-angle features from world landmarks
- Visibility filtering
- Optional Dynamic Time Warping (DTW)
- Side-by-side annotated MP4 output
- Per-frame CSV metrics

Important:
The similarity score is an experimental algorithmic indicator, NOT a validated
measure of dance skill, PE proficiency, or correctness.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from scipy.io import wavfile
from scipy.signal import correlate, correlation_lags


# MediaPipe landmark indices (33-point BlazePose topology).
LANDMARKS = {
    "nose": 0,
    "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16,
    "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26,
    "left_ankle": 27, "right_ankle": 28,
    "left_heel": 29, "right_heel": 30,
    "left_foot_index": 31, "right_foot_index": 32,
}

# Each angle is calculated at the middle landmark: A--B--C.
JOINTS = {
    "left_shoulder": ("left_elbow", "left_shoulder", "left_hip"),
    "right_shoulder": ("right_elbow", "right_shoulder", "right_hip"),
    "left_elbow": ("left_shoulder", "left_elbow", "left_wrist"),
    "right_elbow": ("right_shoulder", "right_elbow", "right_wrist"),
    "left_hip": ("left_shoulder", "left_hip", "left_knee"),
    "right_hip": ("right_shoulder", "right_hip", "right_knee"),
    "left_knee": ("left_hip", "left_knee", "left_ankle"),
    "right_knee": ("right_hip", "right_knee", "right_ankle"),
}

# Connections used to draw the skeleton.
CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31),
    (24, 26), (26, 28), (28, 30), (30, 32),
]


@dataclass
class VideoData:
    frames: list[np.ndarray]
    timestamps: np.ndarray
    angles: np.ndarray          # shape: frames x joints
    angle_valid: np.ndarray    # shape: frames x joints
    image_landmarks: list[Optional[np.ndarray]]
    fps: float
    width: int
    height: int


def require_ffmpeg() -> str:
    executable = shutil.which("ffmpeg")
    if not executable:
        raise RuntimeError(
            "FFmpeg was not found. Install FFmpeg and make sure 'ffmpeg' "
            "is available from your terminal."
        )
    return executable


def run_ffmpeg_audio(video_path: Path, ffmpeg: str, sample_rate: int = 8000) -> np.ndarray:
    """Decode audio as mono 8 kHz signed 16-bit PCM."""
    command = [
        ffmpeg, "-v", "error", "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", str(sample_rate),
        "-f", "s16le", "pipe:1",
    ]
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode != 0 or not result.stdout:
        raise RuntimeError(f"Could not extract audio from {video_path}")
    return np.frombuffer(result.stdout, dtype="<i2").astype(np.float32) / 32768.0


def audio_envelope(audio: np.ndarray, sample_rate: int, hop_seconds: float = 0.10) -> np.ndarray:
    """Create a smoothed RMS envelope to make audio matching less sample-sensitive."""
    hop = max(1, int(sample_rate * hop_seconds))
    usable = (len(audio) // hop) * hop
    if usable < hop * 5:
        raise RuntimeError("Audio is too short for automatic synchronization.")
    chunks = audio[:usable].reshape(-1, hop)
    envelope = np.sqrt(np.mean(chunks * chunks, axis=1) + 1e-12)
    envelope -= envelope.mean()
    std = envelope.std()
    if std > 1e-8:
        envelope /= std
    return envelope


def estimate_audio_offset(reference: Path, comparison: Path, max_lag_seconds: float) -> float:
    """
    Estimate comparison start time relative to reference start.
    Positive offset means comparison starts later than reference.
    This is approximate and can be ambiguous for repetitive music.
    """
    ffmpeg = require_ffmpeg()
    sample_rate = 8000
    ref_audio = run_ffmpeg_audio(reference, ffmpeg, sample_rate)
    comp_audio = run_ffmpeg_audio(comparison, ffmpeg, sample_rate)
    hop_seconds = 0.10
    ref_env = audio_envelope(ref_audio, sample_rate, hop_seconds)
    comp_env = audio_envelope(comp_audio, sample_rate, hop_seconds)

    corr = correlate(ref_env, comp_env, mode="full", method="fft")
    lags = correlation_lags(len(ref_env), len(comp_env), mode="full")
    max_lag = int(max_lag_seconds / hop_seconds)
    keep = np.abs(lags) <= max_lag
    if not np.any(keep):
        raise RuntimeError("No valid audio synchronization range.")
    best_lag = int(lags[keep][np.argmax(corr[keep])])

    # For correlate(reference, comparison), positive lag means reference is
    # later, so comparison's start relative to reference is negative.
    return -best_lag * hop_seconds


def angle_degrees(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> Optional[float]:
    """Return the 3D angle ABC in degrees, or None for degenerate vectors."""
    ba = a - b
    bc = c - b
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denom < 1e-8:
        return None
    cosine = float(np.dot(ba, bc) / denom)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def extract_video(
    video_path: Path,
    model_path: Path,
    sample_fps: float,
    visibility_threshold: float,
    max_seconds: Optional[float],
) -> VideoData:
    """Sample a video at a fixed rate and extract MediaPipe pose landmarks."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    source_fps = capture.get(cv2.CAP_PROP_FPS)
    if not source_fps or not math.isfinite(source_fps) or source_fps <= 0:
        capture.release()
        raise RuntimeError(f"Could not determine FPS for: {video_path}")

    source_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = source_frames / source_fps if source_frames > 0 else None
    if max_seconds is not None:
        duration = min(duration, max_seconds) if duration is not None else max_seconds

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError(f"Invalid video dimensions: {video_path}")

    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False,
    )

    frames: list[np.ndarray] = []
    timestamps: list[float] = []
    angle_rows: list[list[float]] = []
    valid_rows: list[list[bool]] = []
    image_landmarks: list[Optional[np.ndarray]] = []

    step = 1.0 / sample_fps
    target_time = 0.0
    frame_index = 0

    try:
        with PoseLandmarker.create_from_options(options) as landmarker:
            while duration is None or target_time < duration:
                capture.set(cv2.CAP_PROP_POS_MSEC, target_time * 1000.0)
                ok, frame = capture.read()
                if not ok:
                    break

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = int(round(target_time * 1000.0))
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                row = [np.nan] * len(JOINTS)
                valid = [False] * len(JOINTS)
                draw_points = None

                if result.pose_world_landmarks and result.pose_landmarks:
                    world = result.pose_world_landmarks[0]
                    image_pose = result.pose_landmarks[0]
                    world_xyz = np.array([[p.x, p.y, p.z] for p in world], dtype=np.float32)
                    visibility = np.array(
                        [getattr(p, "visibility", 1.0) for p in image_pose],
                        dtype=np.float32,
                    )
                    draw_points = np.array(
                        [[p.x, p.y] for p in image_pose], dtype=np.float32
                    )

                    for j, (_, triplet) in enumerate(JOINTS.items()):
                        names = triplet
                        indices = [LANDMARKS[name] for name in names]
                        if min(visibility[i] for i in indices) < visibility_threshold:
                            continue
                        value = angle_degrees(
                            world_xyz[indices[0]],
                            world_xyz[indices[1]],
                            world_xyz[indices[2]],
                        )
                        if value is not None:
                            row[j] = value
                            valid[j] = True

                frames.append(frame)
                timestamps.append(target_time)
                angle_rows.append(row)
                valid_rows.append(valid)
                image_landmarks.append(draw_points)

                frame_index += 1
                target_time = frame_index * step
    finally:
        capture.release()

    if not frames:
        raise RuntimeError(f"No frames were processed from {video_path}")

    return VideoData(
        frames=frames,
        timestamps=np.asarray(timestamps, dtype=np.float32),
        angles=np.asarray(angle_rows, dtype=np.float32),
        angle_valid=np.asarray(valid_rows, dtype=bool),
        image_landmarks=image_landmarks,
        fps=sample_fps,
        width=width,
        height=height,
    )


def circular_angle_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Shortest angular distance, in degrees."""
    return np.abs((a - b + 180.0) % 360.0 - 180.0)


def frame_distance(
    ref_angles: np.ndarray,
    comp_angles: np.ndarray,
    ref_valid: np.ndarray,
    comp_valid: np.ndarray,
) -> float:
    valid = ref_valid & comp_valid & np.isfinite(ref_angles) & np.isfinite(comp_angles)
    if valid.sum() < 3:
        return float("nan")
    differences = circular_angle_difference(ref_angles[valid], comp_angles[valid])
    return float(np.mean(differences))


def dtw_alignment(
    reference: VideoData,
    comparison: VideoData,
    window: int,
) -> list[tuple[int, int]]:
    """
    Constrained DTW on joint-angle features.
    Returns pairs of (reference frame index, comparison frame index).
    """
    n, m = len(reference.angles), len(comparison.angles)
    if n == 0 or m == 0:
        raise RuntimeError("Cannot align empty feature sequences.")

    window = max(window, abs(n - m))
    costs = np.full((n + 1, m + 1), np.inf, dtype=np.float32)
    costs[0, 0] = 0.0
    directions = np.zeros((n + 1, m + 1), dtype=np.uint8)

    for i in range(1, n + 1):
        j_start = max(1, i - window)
        j_end = min(m, i + window)
        for j in range(j_start, j_end + 1):
            distance = frame_distance(
                reference.angles[i - 1],
                comparison.angles[j - 1],
                reference.angle_valid[i - 1],
                comparison.angle_valid[j - 1],
            )
            if not math.isfinite(distance):
                distance = 90.0  # Explicit penalty for insufficient pose data.
            up, left, diagonal = costs[i - 1, j], costs[i, j - 1], costs[i - 1, j - 1]
            best = min(up, left, diagonal)
            costs[i, j] = distance + best
            directions[i, j] = 1 if best == up else (2 if best == left else 3)

    if not math.isfinite(float(costs[n, m])):
        raise RuntimeError("DTW could not find a valid path. Increase the DTW window.")

    path: list[tuple[int, int]] = []
    i, j = n, m
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        direction = directions[i, j]
        if direction == 1:
            i -= 1
        elif direction == 2:
            j -= 1
        else:
            i -= 1
            j -= 1
    path.reverse()
    return path


def linear_alignment(reference: VideoData, comparison: VideoData) -> list[tuple[int, int]]:
    """Pair frames by normalized progress when DTW is disabled."""
    count = max(len(reference.frames), len(comparison.frames))
    pairs = []
    for k in range(count):
        ri = min(round(k * (len(reference.frames) - 1) / max(1, count - 1)),
                 len(reference.frames) - 1)
        ci = min(round(k * (len(comparison.frames) - 1) / max(1, count - 1)),
                 len(comparison.frames) - 1)
        pairs.append((ri, ci))
    return pairs


def draw_pose(frame: np.ndarray, points: Optional[np.ndarray]) -> np.ndarray:
    output = frame.copy()
    if points is None:
        cv2.putText(output, "POSE NOT DETECTED", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return output

    h, w = output.shape[:2]
    pixel_points = [(int(x * w), int(y * h)) for x, y in points]
    for a, b in CONNECTIONS:
        if a < len(pixel_points) and b < len(pixel_points):
            cv2.line(output, pixel_points[a], pixel_points[b], (70, 220, 70), 2)
    for x, y in pixel_points:
        cv2.circle(output, (x, y), 3, (0, 180, 255), -1)
    return output


def resize_to_height(frame: np.ndarray, target_height: int) -> np.ndarray:
    scale = target_height / frame.shape[0]
    width = max(1, int(round(frame.shape[1] * scale)))
    return cv2.resize(frame, (width, target_height), interpolation=cv2.INTER_AREA)


def write_outputs(
    reference: VideoData,
    comparison: VideoData,
    path: list[tuple[int, int]],
    output_dir: Path,
    output_fps: float,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    video_path = output_dir / "comparison_output.mp4"
    csv_path = output_dir / "frame_metrics.csv"
    json_path = output_dir / "summary.json"

    target_height = min(max(reference.height, comparison.height), 1080)
    first_ref = resize_to_height(reference.frames[path[0][0]], target_height)
    first_comp = resize_to_height(comparison.frames[path[0][1]], target_height)
    output_width = first_ref.shape[1] + first_comp.shape[1]

    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        output_fps,
        (output_width, target_height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video: {video_path}")

    distances: list[float] = []
    rows = []
    try:
        for output_index, (ri, ci) in enumerate(path):
            ref_frame = draw_pose(reference.frames[ri], reference.image_landmarks[ri])
            comp_frame = draw_pose(comparison.frames[ci], comparison.image_landmarks[ci])
            ref_frame = resize_to_height(ref_frame, target_height)
            comp_frame = resize_to_height(comp_frame, target_height)
            display = np.concatenate([ref_frame, comp_frame], axis=1)

            diff = frame_distance(
                reference.angles[ri], comparison.angles[ci],
                reference.angle_valid[ri], comparison.angle_valid[ci],
            )
            if math.isfinite(diff):
                distances.append(diff)
                label = f"Mean joint-angle difference: {diff:.1f} deg"
            else:
                label = "Insufficient reliable landmarks"

            cv2.putText(display, "REFERENCE", (20, target_height - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(display, "COMPARISON", (ref_frame.shape[1] + 20, target_height - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(display, label, (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
            writer.write(display)

            rows.append({
                "output_frame": output_index,
                "reference_time_seconds": float(reference.timestamps[ri]),
                "comparison_time_seconds": float(comparison.timestamps[ci]),
                "mean_joint_angle_difference_degrees": (
                    round(diff, 3) if math.isfinite(diff) else ""
                ),
                "reference_valid_joint_count": int(reference.angle_valid[ri].sum()),
                "comparison_valid_joint_count": int(comparison.angle_valid[ci].sum()),
            })
    finally:
        writer.release()

    mean_difference = float(np.mean(distances)) if distances else None
    # This is an unvalidated descriptive index, not a proficiency grade.
    similarity_index = (
        max(0.0, 100.0 * (1.0 - mean_difference / 180.0))
        if mean_difference is not None else None
    )

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        fieldnames = list(rows[0].keys()) if rows else []
        if fieldnames:
            csv_writer = csv.DictWriter(file, fieldnames=fieldnames)
            csv_writer.writeheader()
            csv_writer.writerows(rows)

    summary = {
        "matched_frame_pairs": len(path),
        "mean_joint_angle_difference_degrees": mean_difference,
        "experimental_similarity_index": similarity_index,
        "interpretation": (
            "Experimental comparison indicator only. Not validated as a measure "
            "of dance skill, PE proficiency, or movement correctness."
        ),
        "video_output": str(video_path),
        "metrics_csv": str(csv_path),
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare movement in a reference video and a performance video."
    )
    parser.add_argument("reference", type=Path, help="Reference/model video")
    parser.add_argument("comparison", type=Path, help="Student/performance video")
    parser.add_argument("--model", type=Path, default=Path("pose_landmarker_full.task"),
                        help="MediaPipe .task model file")
    parser.add_argument("--output", type=Path, default=Path("output"),
                        help="Output directory")
    parser.add_argument("--fps", type=float, default=12.0,
                        help="Analysis sampling FPS (default: 12)")
    parser.add_argument("--visibility", type=float, default=0.55,
                        help="Minimum landmark visibility (default: 0.55)")
    parser.add_argument("--offset", type=float, default=0.0,
                        help="Manual comparison start offset in seconds. "
                             "Positive means comparison starts later.")
    parser.add_argument("--auto-audio-sync", action="store_true",
                        help="Estimate offset from audio using FFmpeg + SciPy")
    parser.add_argument("--max-audio-lag", type=float, default=30.0,
                        help="Maximum audio lag to search in seconds")
    parser.add_argument("--no-dtw", action="store_true",
                        help="Disable DTW and compare by normalized video progress")
    parser.add_argument("--dtw-window", type=int, default=60,
                        help="DTW search window in sampled frames (default: 60)")
    parser.add_argument("--max-seconds", type=float, default=None,
                        help="Optional maximum duration per input video")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    for path in (args.reference, args.comparison, args.model):
        if not path.exists():
            print(f"ERROR: File not found: {path}", file=sys.stderr)
            return 2
    if args.fps <= 0:
        print("ERROR: --fps must be greater than zero.", file=sys.stderr)
        return 2
    if not 0.0 <= args.visibility <= 1.0:
        print("ERROR: --visibility must be between 0 and 1.", file=sys.stderr)
        return 2

    offset = args.offset
    try:
        if args.auto_audio_sync:
            offset = estimate_audio_offset(
                args.reference, args.comparison, args.max_audio_lag
            )
            print(f"Estimated comparison offset: {offset:+.2f} seconds")

        # A positive offset means comparison starts later; trim the beginning
        # of the reference by that amount. A negative offset does the reverse.
        ref_start = max(0.0, offset)
        comp_start = max(0.0, -offset)

        print("Extracting reference poses...")
        reference = extract_video(
            args.reference, args.model, args.fps, args.visibility, args.max_seconds
        )
        print("Extracting comparison poses...")
        comparison = extract_video(
            args.comparison, args.model, args.fps, args.visibility, args.max_seconds
        )

        def trim_data(data: VideoData, start: float) -> VideoData:
            keep = np.where(data.timestamps >= start)[0]
            if len(keep) == 0:
                raise RuntimeError("Synchronization offset removes the entire video.")
            return VideoData(
                frames=[data.frames[i] for i in keep],
                timestamps=data.timestamps[keep] - start,
                angles=data.angles[keep],
                angle_valid=data.angle_valid[keep],
                image_landmarks=[data.image_landmarks[i] for i in keep],
                fps=data.fps,
                width=data.width,
                height=data.height,
            )

        reference = trim_data(reference, ref_start)
        comparison = trim_data(comparison, comp_start)

        print("Aligning movement sequences...")
        if args.no_dtw:
            alignment = linear_alignment(reference, comparison)
        else:
            alignment = dtw_alignment(reference, comparison, args.dtw_window)

        print("Rendering comparison video and metrics...")
        summary = write_outputs(
            reference, comparison, alignment, args.output, args.fps
        )

        print("\nFinished.")
        print(json.dumps(summary, indent=2))
        return 0

    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
