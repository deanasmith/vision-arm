"""Dedicated MediaPipe Hands ROI tracker for crisp 3D wrist roll and hand open/close."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import cv2
import numpy as np

from stereo.filters import OneEuro1D
from stereo.geometry import RigFrame, StereoCalibration, triangulate_with_diagnostics
from stereo.kinematics import calculate_3d_angle

# MediaPipe Hand landmark indices
HAND_WRIST = 0
THUMB_TIP = 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_MCP, RING_PIP, RING_TIP = 13, 14, 16
PINKY_MCP, PINKY_PIP, PINKY_TIP = 17, 18, 20

_FINGERS = (
    (INDEX_MCP, INDEX_PIP, INDEX_TIP),
    (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP),
    (RING_MCP, RING_PIP, RING_TIP),
    (PINKY_MCP, PINKY_PIP, PINKY_TIP),
)

_PALM_STEREO_INDICES = (HAND_WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)

# MediaPipe Pose indices used to locate the active hand ROI
_POSE_ARM_INDICES = {
    "left": (13, 15, 19, 17, 21),   # elbow, wrist, index, pinky, thumb
    "right": (14, 16, 20, 18, 22),
}

HAND_SKELETON_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
)


@dataclass(frozen=True)
class HandObservation:
    camera_num: int  # 1 (cam0) or 2 (cam1)
    world_pts: np.ndarray  # (21, 3) meters in camera-aligned frame (+X right, +Y down, +Z away)
    image_xy: np.ndarray   # (21, 2) full-frame pixel coordinates
    score: float
    handedness_label: str | None = None
    handedness_match: bool | None = None


@dataclass(frozen=True)
class HandMetrics:
    wrist_roll_deg: float | None = None
    hand_open_deg: float | None = None
    cam0_xy: np.ndarray | None = None
    cam1_xy: np.ndarray | None = None
    source: str = "none"  # "hands-stereo", "hands-2", "hands-1", "hold", or "none"


def _wrap_deg_180(angle_deg: float) -> float:
    return ((float(angle_deg) + 180.0) % 360.0) - 180.0


def _compute_hand_roi_params(
    pose_obs: dict[int, tuple[float, float, float]],
    frame_shape: tuple[int, int],
    *,
    arm: str = "right",
    min_vis: float = 0.25,
) -> tuple[float, float, float] | None:
    """Return target (cx, cy, half_size) in pixels for the active hand ROI."""
    h, w = frame_shape
    el_idx, wr_idx, idx_idx, pnk_idx, thm_idx = _POSE_ARM_INDICES["left" if arm == "left" else "right"]
    wr = pose_obs.get(wr_idx)
    if wr is None or wr[2] < min_vis:
        return None
    wx, wy = float(wr[0]), float(wr[1])
    if not (0.0 <= wx <= w and 0.0 <= wy <= h):
        return None

    tip_pts = [
        (float(pose_obs[i][0]), float(pose_obs[i][1]))
        for i in (idx_idx, pnk_idx, thm_idx)
        if i in pose_obs and pose_obs[i][2] >= min_vis
    ]
    el = pose_obs.get(el_idx)
    forearm_px = 0.0
    if el is not None and el[2] >= min_vis:
        forearm_px = math.hypot(wx - float(el[0]), wy - float(el[1]))

    palm_px = 0.0
    if tip_pts:
        mx = float(np.mean([p[0] for p in tip_pts]))
        my = float(np.mean([p[1] for p in tip_pts]))
        cx = 0.35 * wx + 0.65 * mx
        cy = 0.35 * wy + 0.65 * my
        palm_px = max(math.hypot(p[0] - wx, p[1] - wy) for p in tip_pts)
    elif el is not None and el[2] >= min_vis and forearm_px >= 20.0:
        cx = wx + 0.28 * (wx - float(el[0]))
        cy = wy + 0.28 * (wy - float(el[1]))
    else:
        cx, cy = wx, wy

    half = max(105.0, 0.58 * forearm_px, 2.35 * palm_px)
    half = float(np.clip(half, 105.0, 235.0))
    return (cx, cy, half)


def _roi_box_from_params(
    cx: float, cy: float, half: float, frame_shape: tuple[int, int]
) -> tuple[int, int, int, int] | None:
    h, w = frame_shape
    half_i = int(round(half))
    x0 = max(0, int(round(cx)) - half_i)
    y0 = max(0, int(round(cy)) - half_i)
    x1 = min(w, int(round(cx)) + half_i)
    y1 = min(h, int(round(cy)) + half_i)
    if (x1 - x0) < 48 or (y1 - y0) < 48:
        return None
    return (x0, y0, x1, y1)


def compute_hand_roi(
    pose_obs: dict[int, tuple[float, float, float]],
    frame_shape: tuple[int, int],
    *,
    arm: str = "right",
    min_vis: float = 0.25,
) -> tuple[int, int, int, int] | None:
    """Compute a padded square pixel crop (x0, y0, x1, y1) around the active hand."""
    params = _compute_hand_roi_params(pose_obs, frame_shape, arm=arm, min_vis=min_vis)
    if params is None:
        return None
    return _roi_box_from_params(*params, frame_shape)


class StabilizedHandROI:
    """Hysteresis-stabilized crop box so MediaPipe Hands temporal tracking stays locked."""

    def __init__(
        self,
        *,
        deadband_frac: float = 0.18,
        snap_frac: float = 0.70,
        alpha: float = 0.35,
        hold_max_s: float = 0.45,
    ) -> None:
        self._deadband_frac = float(deadband_frac)
        self._snap_frac = float(snap_frac)
        self._alpha = float(alpha)
        self._hold_max_s = float(hold_max_s)
        self._cx: float | None = None
        self._cy: float | None = None
        self._half: float | None = None
        self._box: tuple[int, int, int, int] | None = None
        self._last_ts: float = -1e9

    def reset(self) -> None:
        self._cx = None
        self._cy = None
        self._half = None
        self._box = None
        self._last_ts = -1e9

    def update(
        self,
        pose_obs: dict[int, tuple[float, float, float]],
        frame_shape: tuple[int, int],
        timestamp: float,
        *,
        arm: str = "right",
        min_vis: float = 0.25,
    ) -> tuple[int, int, int, int] | None:
        params = _compute_hand_roi_params(pose_obs, frame_shape, arm=arm, min_vis=min_vis)
        if params is None:
            if self._box is not None and (timestamp - self._last_ts) <= self._hold_max_s:
                return self._box
            self.reset()
            return None

        cx_t, cy_t, half_t = params
        if self._cx is None or (timestamp - self._last_ts) > self._hold_max_s:
            self._cx, self._cy, self._half = cx_t, cy_t, half_t
            self._box = _roi_box_from_params(self._cx, self._cy, self._half, frame_shape)
        else:
            assert self._cy is not None and self._half is not None
            shift = math.hypot(cx_t - self._cx, cy_t - self._cy)
            size_diff = abs(half_t - self._half)
            if shift > self._snap_frac * self._half:
                self._cx, self._cy, self._half = cx_t, cy_t, half_t
                self._box = _roi_box_from_params(self._cx, self._cy, self._half, frame_shape)
            elif shift > self._deadband_frac * self._half or size_diff > 0.15 * self._half:
                a = self._alpha
                self._cx = (1.0 - a) * self._cx + a * cx_t
                self._cy = (1.0 - a) * self._cy + a * cy_t
                self._half = (1.0 - a) * self._half + a * half_t
                self._box = _roi_box_from_params(self._cx, self._cy, self._half, frame_shape)
        self._last_ts = timestamp
        return self._box


def _expected_mp_handedness(arm: str, *, mirrored: bool = False) -> str:
    # MediaPipe Hands assumes a mirrored (selfie) image, so on raw unflipped camera frames
    # an anatomical right hand is classified as "Left" and an anatomical left hand as "Right".
    if mirrored:
        return "Left" if arm == "left" else "Right"
    return "Right" if arm == "left" else "Left"


def extract_hand_in_roi(
    hands_model: Any,
    frame_bgr: np.ndarray,
    roi: tuple[int, int, int, int] | None,
    camera_num: int,
    *,
    pose_wrist_xy: tuple[float, float] | None = None,
    max_wrist_dist_px: float | None = None,
    expected_arm: str | None = None,
    mirrored: bool = False,
) -> HandObservation | None:
    """Run MediaPipe Hands on a cropped ROI and map landmarks back to full-frame pixels."""
    if roi is None:
        return None
    x0, y0, x1, y1 = roi
    crop = frame_bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return None

    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    res = hands_model.process(rgb)
    if not res.multi_hand_landmarks or not res.multi_hand_world_landmarks:
        return None

    cw = float(x1 - x0)
    ch = float(y1 - y0)
    dist_limit = (
        float(max_wrist_dist_px)
        if max_wrist_dist_px is not None
        else max(75.0, 0.45 * max(cw, ch))
    )
    expected_label = (
        _expected_mp_handedness(expected_arm, mirrored=mirrored)
        if expected_arm is not None
        else None
    )

    best_obs: HandObservation | None = None
    best_rank = float("inf")
    n_hands = min(len(res.multi_hand_landmarks), len(res.multi_hand_world_landmarks))
    for k in range(n_hands):
        img_lms = res.multi_hand_landmarks[k].landmark
        wld_lms = res.multi_hand_world_landmarks[k].landmark
        image_xy = np.array(
            [[x0 + float(lm.x) * cw, y0 + float(lm.y) * ch] for lm in img_lms],
            dtype=np.float64,
        )
        wrist_dist = 0.0
        if pose_wrist_xy is not None:
            wrist_dist = math.hypot(
                float(image_xy[HAND_WRIST, 0]) - float(pose_wrist_xy[0]),
                float(image_xy[HAND_WRIST, 1]) - float(pose_wrist_xy[1]),
            )
            if wrist_dist > dist_limit:
                continue

        world_pts = np.array(
            [[float(lm.x), float(lm.y), float(lm.z)] for lm in wld_lms],
            dtype=np.float64,
        )
        conf = 1.0
        label: str | None = None
        if res.multi_handedness and k < len(res.multi_handedness):
            try:
                cls = res.multi_handedness[k].classification[0]
                conf = float(cls.score)
                raw_label = getattr(cls, "label", None)
                if isinstance(raw_label, str) and raw_label:
                    label = raw_label
            except Exception:
                conf = 1.0
                label = None

        handedness_match: bool | None = None
        if expected_label is not None and label is not None:
            handedness_match = label.lower() == expected_label.lower()

        palm_span_px = float(np.linalg.norm(image_xy[MIDDLE_MCP] - image_xy[HAND_WRIST]))
        score = max(0.05, conf * min(2.0, palm_span_px / 60.0))
        if handedness_match is False:
            score *= 0.30

        # Strongly prefer a hand matching expected handedness when two hands appear in the ROI.
        rank = wrist_dist + (120.0 if handedness_match is False else 0.0)
        if rank < best_rank:
            best_rank = rank
            best_obs = HandObservation(
                camera_num=camera_num,
                world_pts=world_pts,
                image_xy=image_xy,
                score=score,
                handedness_label=label,
                handedness_match=handedness_match,
            )

    return best_obs


def compute_hand_open_deg(world_pts: np.ndarray) -> float:
    """Map 21 3D hand world landmarks to gripper openness: 0 deg closed -> 180 deg wide open."""
    wrist = world_pts[HAND_WRIST]
    finger_scores: list[float] = []
    for mcp_i, pip_i, tip_i in _FINGERS:
        mcp = world_pts[mcp_i]
        pip = world_pts[pip_i]
        tip = world_pts[tip_i]
        mcp_d = max(float(np.linalg.norm(mcp - wrist)), 0.03)
        tip_d = float(np.linalg.norm(tip - wrist))
        ratio = tip_d / mcp_d
        # Relaxed open fingers sit near ratio ~1.60-1.65 and PIP ~145-155 deg;
        # saturate there so the gripper opens fully without hyper-extending fingers.
        ext = float(np.clip((ratio - 1.05) / 0.58, 0.0, 1.0))

        pip_deg = calculate_3d_angle(mcp, pip, tip)
        ang = float(np.clip((pip_deg - 80.0) / 70.0, 0.0, 1.0))
        finger_scores.append(0.55 * ext + 0.45 * ang)

    four_finger = float(np.median(finger_scores))

    palm_scale = max(float(np.linalg.norm(world_pts[MIDDLE_MCP] - wrist)), 0.04)
    pinch_ratio = float(np.linalg.norm(world_pts[THUMB_TIP] - world_pts[INDEX_TIP])) / palm_scale
    pinch_open = float(np.clip((pinch_ratio - 0.30) / 0.65, 0.0, 1.0))

    # Both a full fist and a deliberate thumb-index pinch close smoothly to 0 deg;
    # opening the hand biases toward full 180 deg travel for the mechanical gripper.
    base = min(four_finger, 0.75 * four_finger + 0.25 * pinch_open)
    w_pinch = float(np.clip((0.40 - pinch_open) / 0.25, 0.0, 1.0))
    raw_open = (1.0 - w_pinch) * base + w_pinch * min(base, pinch_open)
    rescaled = float(np.clip((raw_open - 0.05) / 0.78, 0.0, 1.0)) ** 0.75
    return float(np.clip(rescaled * 180.0, 0.0, 180.0))


def _forearm_roll_basis(
    u_forearm: np.ndarray,
    *,
    side_sign: float,
    shoulder_line_rig: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Build a gimbal-lock-free, continuous (u_inward, u_plane_up) basis perpendicular to u_forearm."""
    world_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)

    u_sh_left = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if shoulder_line_rig is not None:
        sh_h = np.array([float(shoulder_line_rig[0]), 0.0, float(shoulder_line_rig[2])], dtype=np.float64)
        sh_n = float(np.linalg.norm(sh_h))
        if sh_n >= 0.12:
            u_sh_left = sh_h / sh_n

    u_sh_inward = -side_sign * u_sh_left
    u_torso_fwd = np.cross(u_sh_left, world_up)
    tf_n = float(np.linalg.norm(u_torso_fwd))
    if tf_n > 1e-6:
        u_torso_fwd /= tf_n

    t_proj = u_sh_inward - float(np.dot(u_sh_inward, u_forearm)) * u_forearm
    t_norm = float(np.linalg.norm(t_proj))
    u_in_torso = (t_proj / t_norm) if t_norm > 0.10 else None

    w_raw = -side_sign * np.cross(world_up, u_forearm)
    w_norm = float(np.linalg.norm(w_raw))
    u_in_world = (w_raw / w_norm) if w_norm > 0.10 else None

    if u_in_torso is None and u_in_world is None:
        return None

    if u_in_torso is None:
        u_inward = u_in_world
    elif u_in_world is None:
        u_inward = u_in_torso
    else:
        w_horiz = float(np.clip((0.75 - abs(float(u_forearm[1]))) / 0.35, 0.0, 1.0))
        fwd_dot = float(np.dot(u_forearm, u_torso_fwd))
        w_fwd = float(np.clip((fwd_dot + 0.15) / 0.35, 0.0, 1.0))
        # Smooth ramps avoid any step discontinuity when reaching sideways or behind the torso.
        w_side = float(np.clip((0.45 - t_norm) / 0.25, 0.0, 1.0))
        hemi_dot = float(np.dot(u_in_world, u_in_torso))
        w_hemi = float(np.clip((hemi_dot + 0.10) / 0.30, 0.0, 1.0))

        if t_norm < 0.20:
            w_world = 1.0
        else:
            w_world = max(w_side, w_horiz * w_fwd) * w_hemi

        blended = w_world * u_in_world + (1.0 - w_world) * u_in_torso
        bn = float(np.linalg.norm(blended))
        u_inward = u_in_torso if bn < 1e-6 else (blended / bn)

    u_plane_up = -side_sign * np.cross(u_forearm, u_inward)
    un = float(np.linalg.norm(u_plane_up))
    if un < 1e-6:
        return None
    u_plane_up /= un
    return u_inward, u_plane_up


def _align_palm_knuckle_to_forearm(
    v_knuckle_rig: np.ndarray,
    v_palm_rig: np.ndarray | None,
    u_forearm: np.ndarray,
) -> np.ndarray:
    """Apply minimum-angle swing alignment from palm axis onto forearm axis.

    Removes wrist flexion/extension and radial/ulnar deviation before measuring axial
    pronation/supination roll; reduces identically to orthogonal projection when the
    wrist is straight.
    """
    if v_palm_rig is None:
        return v_knuckle_rig
    pn = float(np.linalg.norm(v_palm_rig))
    if pn < 0.02:
        return v_knuckle_rig
    e_palm = v_palm_rig / pn
    c = float(np.dot(e_palm, u_forearm))
    if c < 0.30:
        return v_knuckle_rig

    k_palm = v_knuckle_rig - float(np.dot(v_knuckle_rig, e_palm)) * e_palm
    kn = float(np.linalg.norm(k_palm))
    if kn < 0.01:
        return v_knuckle_rig
    e_k = k_palm / kn

    if c >= 0.9999:
        return e_k * kn

    axis = np.cross(e_palm, u_forearm)
    s = float(np.linalg.norm(axis))
    if s < 1e-6:
        return e_k * kn
    a = axis / s
    k_rot = e_k * c + np.cross(a, e_k) * s + a * float(np.dot(a, e_k)) * (1.0 - c)
    return k_rot * kn


def _knuckle_vector_to_roll_rel_deg(
    v_knuckle_rig: np.ndarray,
    u_forearm: np.ndarray,
    *,
    side_sign: float,
    shoulder_line_rig: np.ndarray | None = None,
) -> float | None:
    """Return signed roll offset rel in (-180, 180] deg around neutral thumb-up (0 deg).

    Mapping to servo [0, 180] deg is `90 + rel`:
    - rel = -90 deg -> 0 deg (palm down / pronated)
    - rel =   0 deg -> 90 deg (thumb up / neutral)
    - rel = +90 deg -> 180 deg (palm up / supinated)
    """
    k_perp = v_knuckle_rig - float(np.dot(v_knuckle_rig, u_forearm)) * u_forearm
    kn = float(np.linalg.norm(k_perp))
    if kn < 0.01:
        return None
    k_hat = k_perp / kn

    basis = _forearm_roll_basis(
        u_forearm,
        side_sign=side_sign,
        shoulder_line_rig=shoulder_line_rig,
    )
    if basis is None:
        return None
    u_inward, u_plane_up = basis

    cos_r = float(np.dot(k_hat, u_inward))
    sin_r = float(np.dot(k_hat, u_plane_up))
    theta_deg = float(np.degrees(math.atan2(sin_r, cos_r)))
    return _wrap_deg_180(theta_deg - 90.0)


def _knuckle_vec_from_palm_pts(
    index_mcp: np.ndarray,
    middle_mcp: np.ndarray | None,
    ring_mcp: np.ndarray | None,
    pinky_mcp: np.ndarray,
) -> np.ndarray:
    """Fit a low-noise knuckle direction from pinky MCP toward index MCP."""
    v_outer = index_mcp - pinky_mcp
    if middle_mcp is not None and ring_mcp is not None:
        # OLS slope across evenly spaced knuckles [1.5, 0.5, -0.5, -1.5]
        return 0.75 * v_outer + 0.25 * (middle_mcp - ring_mcp)
    return v_outer


def compute_wrist_roll_rel_deg(
    world_pts: np.ndarray,
    R_cam_to_rig: np.ndarray,
    *,
    forearm_dir_rig: np.ndarray | None,
    side_sign: float,
    shoulder_line_rig: np.ndarray | None = None,
) -> float | None:
    """Compute signed wrist roll relative to neutral thumb-up (0 deg) from one camera's world_pts."""
    pts_rig = world_pts @ R_cam_to_rig.T
    v_knuckle = _knuckle_vec_from_palm_pts(
        pts_rig[INDEX_MCP],
        pts_rig[MIDDLE_MCP],
        pts_rig[RING_MCP],
        pts_rig[PINKY_MCP],
    )
    if float(np.linalg.norm(v_knuckle)) < 0.015:
        return None

    v_palm = 0.5 * (pts_rig[MIDDLE_MCP] + pts_rig[RING_MCP]) - pts_rig[HAND_WRIST]
    if forearm_dir_rig is not None and float(np.linalg.norm(forearm_dir_rig)) >= 0.05:
        u_forearm = forearm_dir_rig / float(np.linalg.norm(forearm_dir_rig))
        v_knuckle = _align_palm_knuckle_to_forearm(v_knuckle, v_palm, u_forearm)
    else:
        vn = float(np.linalg.norm(v_palm))
        if vn < 0.02:
            return None
        u_forearm = v_palm / vn

    return _knuckle_vector_to_roll_rel_deg(
        v_knuckle,
        u_forearm,
        side_sign=side_sign,
        shoulder_line_rig=shoulder_line_rig,
    )


def compute_wrist_roll_deg(
    world_pts: np.ndarray,
    R_cam_to_rig: np.ndarray,
    *,
    forearm_dir_rig: np.ndarray | None,
    side_sign: float,
    shoulder_line_rig: np.ndarray | None = None,
) -> float | None:
    """Compute wrist pronation/supination roll around the forearm axis in [0, 180] deg.

    Uses the rigid knuckle line (pinky MCP -> index MCP) with swing-twist alignment so
    neither finger curl nor wrist flexion/deviation couples into wrist roll.

    Convention (symmetric for both arms):
    - 0 deg: palm facing down / pronated
    - 90 deg: thumb facing up / neutral handshake
    - 180 deg: palm facing up / supinated
    """
    rel = compute_wrist_roll_rel_deg(
        world_pts,
        R_cam_to_rig,
        forearm_dir_rig=forearm_dir_rig,
        side_sign=side_sign,
        shoulder_line_rig=shoulder_line_rig,
    )
    if rel is None:
        return None
    return float(np.clip(90.0 + rel, 0.0, 180.0))


def _compute_stereo_wrist_roll_with_sigma(
    calib: StereoCalibration,
    rig: RigFrame,
    obs_cam0: HandObservation,
    obs_cam1: HandObservation,
    *,
    forearm_dir_rig: np.ndarray | None,
    side_sign: float,
    shoulder_line_rig: np.ndarray | None = None,
    max_sampson_px: float = 15.0,
    max_roll_sigma_deg: float = 16.0,
) -> tuple[float, float] | None:
    """Triangulate rigid MCP knuckles and return (roll_rel_deg, sigma_deg) if well-conditioned.

    Uses exact 3D anisotropic Cramér-Rao error propagation: when the forearm points toward
    the cameras, roll lies in the XY image plane (tiny ~3-6 deg error even on a 21 cm
    baseline). When the forearm hangs down or sideways, roll depends on Z-depth error
    (~50-85 deg on a 21 cm baseline at >2 m) and is automatically gated out.
    """
    pts1 = np.asarray([obs_cam0.image_xy[i] for i in _PALM_STEREO_INDICES], dtype=np.float64)
    pts2 = np.asarray([obs_cam1.image_xy[i] for i in _PALM_STEREO_INDICES], dtype=np.float64)
    if float(np.linalg.norm(pts1[1] - pts1[4])) < 5.0 or float(np.linalg.norm(pts2[1] - pts2[4])) < 5.0:
        return None

    tri = triangulate_with_diagnostics(calib, pts1, pts2)
    pts_rig = rig.to_rig(tri.xyz_cam1)

    # Indices inside _PALM_STEREO_INDICES: 0=WRIST, 1=INDEX_MCP, 2=MIDDLE_MCP, 3=RING_MCP, 4=PINKY_MCP
    def _ok(k: int) -> bool:
        return (
            bool(tri.in_front[k])
            and float(tri.sampson_px[k]) <= max_sampson_px
            and 0.30 <= float(pts_rig[k, 2]) <= 3.20
        )

    if not (_ok(1) and _ok(4)):
        return None

    span_m = float(np.linalg.norm(pts_rig[1] - pts_rig[4]))
    # Real adult knuckle span (index MCP -> pinky MCP) is ~6-9 cm; gate out bad matches.
    if not (0.035 <= span_m <= 0.135):
        return None

    mid_pt = pts_rig[2] if _ok(2) else None
    ring_pt = pts_rig[3] if _ok(3) else None
    v_knuckle = _knuckle_vec_from_palm_pts(pts_rig[1], mid_pt, ring_pt, pts_rig[4])

    if forearm_dir_rig is not None and float(np.linalg.norm(forearm_dir_rig)) >= 0.05:
        u_forearm = forearm_dir_rig / float(np.linalg.norm(forearm_dir_rig))
    elif _ok(0) and _ok(2):
        v_palm = pts_rig[2] - pts_rig[0]
        vn = float(np.linalg.norm(v_palm))
        if vn < 0.03:
            return None
        u_forearm = v_palm / vn
    else:
        return None

    k_perp = v_knuckle - float(np.dot(v_knuckle, u_forearm)) * u_forearm
    kn = float(np.linalg.norm(k_perp))
    if kn < 0.015:
        return None
    k_hat = k_perp / kn

    # Exact linearized Cramér-Rao roll uncertainty projected onto tangent t_hat = u_forearm x k_hat.
    t_hat = np.cross(u_forearm, k_hat)
    tn = float(np.linalg.norm(t_hat))
    if tn < 1e-6:
        return None
    t_z = float(t_hat[2] / tn)

    f_px = 0.5 * (float(calib.K1[0, 0]) + float(calib.K2[0, 0]))
    z_m = max(0.30, 0.5 * (float(pts_rig[1, 2]) + float(pts_rig[4, 2])))
    baseline_m = max(0.05, float(calib.baseline_m))
    sampson_max = max(float(tri.sampson_px[1]), float(tri.sampson_px[4]))
    sigma_px = math.hypot(2.5, 0.5 * sampson_max)
    sigma_xy = (z_m / max(1.0, f_px)) * sigma_px
    sigma_z = ((z_m ** 2) / max(1e-3, f_px * baseline_m)) * sigma_px
    sigma_tangent = math.sqrt(2.0) * math.sqrt(
        (sigma_xy ** 2) * max(0.0, 1.0 - t_z * t_z) + (sigma_z ** 2) * (t_z * t_z)
    )
    sigma_roll_deg = max(2.0, float(np.degrees(sigma_tangent / max(0.02, kn))))
    if sigma_roll_deg > max_roll_sigma_deg:
        return None

    rel = _knuckle_vector_to_roll_rel_deg(
        v_knuckle,
        u_forearm,
        side_sign=side_sign,
        shoulder_line_rig=shoulder_line_rig,
    )
    if rel is None:
        return None
    return rel, sigma_roll_deg


def compute_stereo_wrist_roll_rel_deg(
    calib: StereoCalibration,
    rig: RigFrame,
    obs_cam0: HandObservation,
    obs_cam1: HandObservation,
    *,
    forearm_dir_rig: np.ndarray | None,
    side_sign: float,
    shoulder_line_rig: np.ndarray | None = None,
    max_sampson_px: float = 15.0,
    max_roll_sigma_deg: float = 16.0,
) -> float | None:
    """Triangulate the rigid MCP knuckles in true stereo 3D when geometrically well-conditioned."""
    res = _compute_stereo_wrist_roll_with_sigma(
        calib,
        rig,
        obs_cam0,
        obs_cam1,
        forearm_dir_rig=forearm_dir_rig,
        side_sign=side_sign,
        shoulder_line_rig=shoulder_line_rig,
        max_sampson_px=max_sampson_px,
        max_roll_sigma_deg=max_roll_sigma_deg,
    )
    return None if res is None else res[0]


def fuse_forearm_dir_rig(
    calib: StereoCalibration,
    rig: RigFrame,
    *,
    stereo_el_rig: np.ndarray | None,
    stereo_wr_rig: np.ndarray | None,
    world_cam0: np.ndarray | None,
    world_cam1: np.ndarray | None,
    obs_cam0: dict[int, tuple[float, float, float]],
    obs_cam1: dict[int, tuple[float, float, float]],
    arm: str = "right",
    right_swapped: bool = False,
) -> np.ndarray | None:
    """Inverse-variance fuse stereo and dual-camera Pose world forearm directions in rig frame."""
    el_idx, wr_idx = (13, 15) if arm == "left" else (14, 16)
    opp_el, opp_wr = (14, 16) if arm == "left" else (13, 15)
    R1 = np.asarray(rig.R_cam1_to_rig, dtype=np.float64)
    R2 = R1 @ np.asarray(calib.R, dtype=np.float64).T

    candidates: list[tuple[np.ndarray, float]] = []

    # Dual-camera Pose world forearm vectors (immune to narrow-baseline Z blowup).
    for w_arr, obs, Rc, sw in ((world_cam0, obs_cam0, R1, False), (world_cam1, obs_cam1, R2, right_swapped)):
        if w_arr is None or w_arr.shape[0] <= max(el_idx, wr_idx, opp_el, opp_wr):
            continue
        e_i, w_i = (opp_el, opp_wr) if sw else (el_idx, wr_idx)
        if not (np.all(np.isfinite(w_arr[e_i])) and np.all(np.isfinite(w_arr[w_i]))):
            continue
        oe, ow = obs.get(el_idx), obs.get(wr_idx)
        vis_min = min(float(oe[2]), float(ow[2])) if (oe is not None and ow is not None) else 0.0
        if vis_min < 0.35:
            continue
        v = Rc @ (w_arr[w_i] - w_arr[e_i])
        vn = float(np.linalg.norm(v))
        if vn >= 0.05:
            candidates.append((v / vn, vis_min / (10.0 ** 2)))

    # Stereo forearm vector weighted by its Cramér-Rao depth angular uncertainty.
    if stereo_el_rig is not None and stereo_wr_rig is not None:
        v_s = np.asarray(stereo_wr_rig, dtype=np.float64) - np.asarray(stereo_el_rig, dtype=np.float64)
        sn = float(np.linalg.norm(v_s))
        if 0.12 <= sn <= 0.45:
            f_px = 0.5 * (float(calib.K1[0, 0]) + float(calib.K2[0, 0]))
            z_m = max(0.35, 0.5 * (float(stereo_el_rig[2]) + float(stereo_wr_rig[2])))
            B = max(0.05, float(calib.baseline_m))
            sigma_deg = max(
                3.0,
                float(np.degrees(math.sqrt(2.0) * (z_m ** 2) * 4.0 / max(1e-3, f_px * B * sn))),
            )
            candidates.append((v_s / sn, 1.0 / (sigma_deg ** 2)))

    if not candidates:
        return None
    v_sum = sum(u * w for u, w in candidates)
    vn = float(np.linalg.norm(v_sum))
    if vn < 1e-6:
        return None
    return v_sum / vn


def _circular_weighted_mean_deg(samples: list[tuple[float, float]]) -> float | None:
    if not samples:
        return None
    s = sum(w * math.sin(math.radians(v)) for v, w in samples)
    c = sum(w * math.cos(math.radians(v)) for v, w in samples)
    if math.hypot(s, c) < 1e-6:
        return None
    return float(np.degrees(math.atan2(s, c)))


class StereoHandTracker:
    """Fuses stereo/monocular MediaPipe Hands detections with smooth, flip-safe filtering."""

    def __init__(
        self,
        calib: StereoCalibration,
        rig: RigFrame,
        *,
        hold_max_s: float = 0.50,
        wrist_sign: float = 1.0,
    ) -> None:
        self.calib = calib
        self.rig = rig
        self.R_cam1_to_rig = np.asarray(rig.R_cam1_to_rig, dtype=np.float64)
        self.R_cam2_to_rig = self.R_cam1_to_rig @ np.asarray(calib.R, dtype=np.float64).T
        self.hold_max_s = float(hold_max_s)
        self._wrist_sign = float(wrist_sign)

        self._roll_filter = OneEuro1D(min_cutoff=1.4, beta=0.03, d_cutoff=1.0, max_jump=120.0, max_gap_s=0.6)
        self._open_filter = OneEuro1D(min_cutoff=2.2, beta=0.08, d_cutoff=1.2)
        self._last_rel_roll: float | None = None
        self._roll_spike_streak: int = 0
        self._last_roll: float | None = None
        self._last_open: float | None = None
        self._last_ts: float = -1e9
        self._last_forearm_dir: np.ndarray | None = None
        self._last_forearm_ts: float = -1e9
        self._last_shoulder_line: np.ndarray | None = None
        self._last_shoulder_ts: float = -1e9

    def _stabilize_axis(
        self,
        raw_vec: np.ndarray | None,
        prev_vec: np.ndarray | None,
        prev_ts: float,
        timestamp: float,
        *,
        min_norm: float,
        hold_s: float,
        alpha: float,
        use_filter: bool,
    ) -> tuple[np.ndarray | None, float]:
        if raw_vec is not None:
            v = np.asarray(raw_vec, dtype=np.float64)
            n = float(np.linalg.norm(v))
            if n >= min_norm:
                u = v / n
                if (
                    use_filter
                    and prev_vec is not None
                    and (timestamp - prev_ts) <= hold_s
                    and float(np.dot(prev_vec, u)) > 0.2
                ):
                    blended = (1.0 - alpha) * prev_vec + alpha * u
                    bn = float(np.linalg.norm(blended))
                    if bn > 1e-6:
                        u = blended / bn
                return u, timestamp
        if prev_vec is not None and (timestamp - prev_ts) <= hold_s:
            return prev_vec, prev_ts
        return None, prev_ts

    def _bound_anatomical_roll(self, raw_rel: float) -> float:
        """Keep relative roll inside [-115, +115] deg without whipping across the +-180 deg cut."""
        wrapped = _wrap_deg_180(raw_rel)
        if abs(wrapped) <= 115.0:
            return wrapped
        if self._last_rel_roll is not None:
            # Pin to whichever anatomical end-stop (-115 or +115) is closer to current state.
            return 115.0 if self._last_rel_roll >= 0.0 else -115.0
        return math.copysign(115.0, wrapped)

    def update(
        self,
        obs_cam0: HandObservation | None,
        obs_cam1: HandObservation | None,
        *,
        forearm_dir_rig: np.ndarray | None,
        arm: str,
        timestamp: float,
        shoulder_line_rig: np.ndarray | None = None,
        use_filter: bool = True,
    ) -> HandMetrics:
        side_sign = 1.0 if arm == "left" else -1.0

        u_forearm, self._last_forearm_ts = self._stabilize_axis(
            forearm_dir_rig,
            self._last_forearm_dir,
            self._last_forearm_ts,
            timestamp,
            min_norm=0.05,
            hold_s=0.60,
            alpha=0.40,
            use_filter=use_filter,
        )
        self._last_forearm_dir = u_forearm

        u_shoulder, self._last_shoulder_ts = self._stabilize_axis(
            shoulder_line_rig,
            self._last_shoulder_line,
            self._last_shoulder_ts,
            timestamp,
            min_norm=0.12,
            hold_s=1.00,
            alpha=0.30,
            use_filter=use_filter,
        )
        self._last_shoulder_line = u_shoulder

        opens: list[tuple[float, float]] = []
        for obs in (obs_cam0, obs_cam1):
            if obs is not None:
                opens.append((compute_hand_open_deg(obs.world_pts), obs.score))

        n_views = (1 if obs_cam0 is not None else 0) + (1 if obs_cam1 is not None else 0)
        if n_views > 0:
            source = "hands-2" if n_views == 2 else "hands-1"
            has_recent_roll = (
                self._last_rel_roll is not None and (timestamp - self._last_ts) <= 0.60
            )

            # 1. Per-camera MediaPipe Hands 3D world roll with cross-view & handedness check.
            world_entries: list[tuple[float, HandObservation]] = []
            for obs, R_c2r in ((obs_cam0, self.R_cam1_to_rig), (obs_cam1, self.R_cam2_to_rig)):
                if obs is None:
                    continue
                r_rel = compute_wrist_roll_rel_deg(
                    obs.world_pts,
                    R_c2r,
                    forearm_dir_rig=u_forearm,
                    side_sign=side_sign,
                    shoulder_line_rig=u_shoulder,
                )
                if r_rel is not None:
                    world_entries.append((r_rel, obs))

            world_rel: float | None = None
            world_sigma = 12.0
            if len(world_entries) == 2:
                (r0, o0), (r1, o1) = world_entries
                diff01 = abs(_wrap_deg_180(r0 - r1))
                if diff01 <= 45.0:
                    world_rel = _circular_weighted_mean_deg([(r0, o0.score), (r1, o1.score)])
                    world_sigma = 7.5 + 0.15 * diff01
                else:
                    # Views disagree (e.g. one camera flipped handedness/palm): pick cleaner view.
                    if o0.handedness_match is True and o1.handedness_match is False:
                        world_rel, world_sigma = r0, 10.0
                    elif o1.handedness_match is True and o0.handedness_match is False:
                        world_rel, world_sigma = r1, 10.0
                    elif has_recent_roll and self._last_rel_roll is not None:
                        d0 = abs(_wrap_deg_180(r0 - self._last_rel_roll))
                        d1 = abs(_wrap_deg_180(r1 - self._last_rel_roll))
                        world_rel = r0 if d0 <= d1 else r1
                        world_sigma = 11.0
                    else:
                        world_rel = r0 if o0.score >= o1.score else r1
                        world_sigma = 12.0
            elif len(world_entries) == 1:
                r0, o0 = world_entries[0]
                if (
                    o0.handedness_match is False
                    and has_recent_roll
                    and self._last_rel_roll is not None
                    and abs(_wrap_deg_180(r0 - self._last_rel_roll)) > 85.0
                ):
                    # Reject single-view opposite-handedness 180-deg flip.
                    world_rel = None
                else:
                    world_rel = r0
                    world_sigma = 11.0 if o0.handedness_match is not False else 18.0

            # 2. Geometrically gated stereo triangulation (only trusted when Cramér-Rao sigma <= 16 deg).
            stereo_res: tuple[float, float] | None = None
            if obs_cam0 is not None and obs_cam1 is not None:
                stereo_res = _compute_stereo_wrist_roll_with_sigma(
                    self.calib,
                    self.rig,
                    obs_cam0,
                    obs_cam1,
                    forearm_dir_rig=u_forearm,
                    side_sign=side_sign,
                    shoulder_line_rig=u_shoulder,
                )

            raw_rel: float | None = None
            if stereo_res is not None:
                stereo_rel, stereo_sigma = stereo_res
                if world_rel is None or stereo_sigma <= 5.5:
                    raw_rel = stereo_rel
                    source = "hands-stereo"
                elif abs(_wrap_deg_180(stereo_rel - world_rel)) <= 45.0:
                    w_s = 1.0 / (stereo_sigma ** 2)
                    w_w = 1.0 / (world_sigma ** 2)
                    raw_rel = _circular_weighted_mean_deg([(stereo_rel, w_s), (world_rel, w_w)])
                    source = "hands-stereo"
                elif stereo_sigma < world_sigma:
                    raw_rel = stereo_rel
                    source = "hands-stereo"
                else:
                    raw_rel = world_rel
            else:
                raw_rel = world_rel

            raw_open = (
                sum(v * w for v, w in opens) / sum(w for _, w in opens)
                if opens
                else None
            )

            # Reject brief occlusion / 180-deg flip spikes and clamp to anatomical bounds
            # before filtering so OneEuro1D never whips across the +-180 deg branch cut.
            gated_rel: float | None = None
            if raw_rel is not None:
                bounded_rel = self._bound_anatomical_roll(raw_rel)
                if self._last_rel_roll is not None:
                    dt = timestamp - self._last_ts
                    step = bounded_rel - self._last_rel_roll
                    max_streak = 5 if abs(step) > 110.0 else 3
                    if dt < 0.35 and abs(step) > 65.0 and self._roll_spike_streak < max_streak:
                        self._roll_spike_streak += 1
                        gated_rel = self._last_rel_roll
                    else:
                        self._roll_spike_streak = 0
                        gated_rel = bounded_rel
                else:
                    self._roll_spike_streak = 0
                    gated_rel = bounded_rel

            if use_filter:
                if gated_rel is not None:
                    filt_rel = self._roll_filter.filter(gated_rel, timestamp)
                    self._last_rel_roll = filt_rel
                    roll_out = float(np.clip(90.0 + self._wrist_sign * filt_rel, 0.0, 180.0))
                else:
                    roll_out = self._last_roll
                open_out = (
                    float(np.clip(self._open_filter.filter(raw_open, timestamp), 0.0, 180.0))
                    if raw_open is not None
                    else self._last_open
                )
            else:
                if gated_rel is not None:
                    self._last_rel_roll = gated_rel
                    roll_out = float(np.clip(90.0 + self._wrist_sign * gated_rel, 0.0, 180.0))
                else:
                    roll_out = None
                open_out = raw_open

            if roll_out is not None:
                self._last_roll = roll_out
            if open_out is not None:
                self._last_open = open_out
            self._last_ts = timestamp
            return HandMetrics(
                wrist_roll_deg=roll_out,
                hand_open_deg=open_out,
                cam0_xy=None if obs_cam0 is None else obs_cam0.image_xy,
                cam1_xy=None if obs_cam1 is None else obs_cam1.image_xy,
                source=source,
            )

        if (timestamp - self._last_ts) <= self.hold_max_s and (
            self._last_roll is not None or self._last_open is not None
        ):
            return HandMetrics(
                wrist_roll_deg=self._last_roll,
                hand_open_deg=self._last_open,
                source="hold",
            )

        self._roll_filter.reset()
        self._open_filter.reset()
        self._last_rel_roll = None
        self._roll_spike_streak = 0
        return HandMetrics()
