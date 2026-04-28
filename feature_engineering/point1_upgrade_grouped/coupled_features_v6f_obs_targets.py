"""
Feature engineering v6 for PINN input preparation.

Design goals
------------
1. Preserve the reproducible v5 whole-repetition baseline.
2. Add explicit within-repetition contraction-phase modeling.
3. Keep the feature pool small and physically interpretable for PINN.

This v6 implementation reuses the v5 raw rebuilding pipeline, then adds
phase-aware features based on:
- angle peak + angular velocity for stage anchoring
- torque magnitude gating around the quasi-isometric middle phase
- a small number of high-confidence phase features instead of tripling
  every whole-repetition statistic
"""

from __future__ import annotations

import io
import os
import re
import glob
import sys
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pywt
import scipy.signal as signal
from scipy import stats as sp
from scipy.interpolate import interp1d

warnings.filterwarnings("ignore")

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
matplotlib.rcParams.update({"font.size": 10, "figure.dpi": 150})


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(os.environ.get("MUSCLE_FATIGUE_PROJECT_ROOT", "PRIVATE_PROJECT_ROOT"))
RAW_ROOT = Path(os.environ.get("MUSCLE_FATIGUE_RAW_ROOT", str(PROJECT_ROOT / "raw_data_placeholder")))
NORM_DIR = Path(os.environ.get("MUSCLE_FATIGUE_NORM_DIR", str(PROJECT_ROOT / "normalized_data_placeholder")))
FEATURE_DIR = SCRIPT_DIR

V3_DATASET = FEATURE_DIR / "pinn_input_dataset_v3.pkl"
V2_FALLBACK = PROJECT_ROOT / "\u6a21\u578b\u8bad\u7ec3" / "pinn_input_dataset_v2.pkl"
P2_DATASET = NORM_DIR / "pinn_input_dataset.pkl"

OUT_PKL = FEATURE_DIR / "pinn_input_dataset_v6f_obs_targets.pkl"
OUT_AUDIT_CSV = FEATURE_DIR / "coupled_feature_audit_v6f_obs_targets.csv"
OUT_CORR_PNG = FEATURE_DIR / "coupled_feature_corr_v6f_obs_targets.png"
OUT_RANK_PNG = FEATURE_DIR / "coupled_features_audit_v6f_obs_targets.png"
OUT_TRAJ_PNG = FEATURE_DIR / "coupled_trial_trajectories_v6f_obs_targets.png"

FS_ANGLE = 1000
FS_EMG = 2000
EMG_ENVELOPE_LP_HZ = 5.0
MAX_XCORR_LAG_MS = 250.0
EPS = 1e-8
BASELINE_RATIO_REL_EPS = 0.05

PHASE_OMEGA_REL = 0.12
PHASE_OMEGA_MIN_DEG_S = 5.0
PHASE_TORQUE_GATE_Q = 60.0
PHASE_MID_MIN_MS = 180.0
PHASE_DYN_MIN_MS = 120.0
PHASE_MID_MAX_FRAC = 0.35


BRANCH_A_V6 = [
    "emg_rms_norm",
    "emg_mdf",
    "emg_mnf",
    "emg_mdf_mid",
]
BRANCH_B_V6 = [
    "tension_rms_norm",
    "torque_rms",
    "res_peak_valley_norm",
    "omega_mean_conc",
    "dwell_frac_mid",
    "torque_cv_mid",
    "torque_slope_mid",
    "peak_rfd_conc",
]
BRANCH_C_V6 = [
    "nme_norm",
    "nme_norm_slope_w3",
    "delta_s_phase",
    "nme_mid_norm",
    "emg_to_torque_delay_conc_ms",
    "res_activation_flex_diff_base_norm",
]
BRANCH_EXPLORATORY_V6 = [
    "xcorr_peak_conc",
    "torque_cv_ecc",
    "hyst_norm",
    "power_efficiency",
    "hyst_to_pv_ratio",
]

REDUNDANT_DROP_COLS = ["nme_raw", "nme_baseline", "torque_emg_efficiency"]


def safe_median(values: pd.Series | np.ndarray, default: float = 0.0) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float(default)
    return float(np.median(arr))


def safe_percentile(values: pd.Series | np.ndarray, q: float, default: float = 0.0) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float(default)
    return float(np.percentile(arr, q))


def safe_divide(numerator, denominator, eps: float = EPS):
    num = np.asarray(numerator, dtype=float)
    den = np.asarray(denominator, dtype=float)
    out = np.full(np.broadcast(num, den).shape, np.nan, dtype=float)
    mask = np.isfinite(num) & np.isfinite(den) & (np.abs(den) > eps)
    out[mask] = num[mask] / den[mask]
    return out


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def lowpass_signal(x: np.ndarray, fs: float, cutoff_hz: float, order: int = 4) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.size < max(order * 3, 16) or not np.all(np.isfinite(x)):
        return np.nan_to_num(x, nan=np.nanmedian(x[np.isfinite(x)]) if np.isfinite(x).any() else 0.0)
    try:
        b, a = signal.butter(order, cutoff_hz, btype="lowpass", fs=fs)
        return signal.filtfilt(b, a, x)
    except Exception:
        return x.copy()


def robust_filtfilt(b: np.ndarray, a: np.ndarray, x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.size < max(len(a), len(b)) * 3:
        return x.copy()
    try:
        return signal.filtfilt(b, a, x)
    except Exception:
        return x.copy()


def resample_safe(x: np.ndarray, target_len: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if target_len <= 0:
        return np.array([], dtype=float)
    if x.size == 0:
        return np.zeros(target_len, dtype=float)
    if x.size == 1:
        return np.full(target_len, float(x[0]), dtype=float)
    try:
        return signal.resample(x, target_len)
    except Exception:
        src_idx = np.linspace(0.0, 1.0, x.size)
        tgt_idx = np.linspace(0.0, 1.0, target_len)
        return np.interp(tgt_idx, src_idx, x)


class BiomechanicsPreprocessor:
    def __init__(self):
        self.fs_angle = FS_ANGLE
        self.fs_resis = FS_ANGLE
        self.fs_emg = FS_EMG

    def filter_emg(self, emg_raw: np.ndarray) -> np.ndarray:
        x = np.asarray(emg_raw, dtype=float)
        if x.size < 64:
            return x.copy()
        b_n, a_n = signal.iirnotch(w0=50, Q=30, fs=self.fs_emg)
        x = robust_filtfilt(b_n, a_n, x)
        b_bp, a_bp = signal.cheby1(N=4, rp=0.1, Wn=[10, 100], btype="bandpass", fs=self.fs_emg)
        x = robust_filtfilt(b_bp, a_bp, x)
        try:
            coeffs = pywt.wavedec(x, "db6", level=7)
            coeffs[0] = np.zeros_like(coeffs[0])
            coeffs[-1] = np.zeros_like(coeffs[-1])
            coeffs[-2] = np.zeros_like(coeffs[-2])
            out = pywt.waverec(coeffs, "db6")
            return out[: len(emg_raw)]
        except Exception:
            return x

    def filter_kinematics(self, data: np.ndarray, fs: float) -> np.ndarray:
        b, a = signal.cheby1(N=4, rp=0.1, Wn=5, btype="lowpass", fs=fs)
        return robust_filtfilt(b, a, np.asarray(data, dtype=float))

    def align_and_resample(self, time_resis: np.ndarray, resis_raw: np.ndarray, len_angle: int) -> np.ndarray:
        t_target = np.linspace(time_resis[0], time_resis[-1], len_angle)
        f_interp = interp1d(time_resis, resis_raw, kind="linear", fill_value="extrapolate")
        return f_interp(t_target)

    def segment_repetitions(self, angle_clean: np.ndarray) -> list[int]:
        angle_deg = angle_clean / -22.0
        peaks, _ = signal.find_peaks(-angle_deg, height=-50, distance=2000)
        return [int(p) for p in peaks if 1500 < p < len(angle_clean) - 1500]

    def process_single_trial(
        self,
        angle_raw: np.ndarray,
        emg_raw: np.ndarray,
        time_resis: np.ndarray,
        resis_raw: np.ndarray,
    ) -> tuple[list[dict[str, np.ndarray]], np.ndarray, list[int]]:
        angle_clean = self.filter_kinematics(angle_raw, self.fs_angle)
        emg_clean = self.filter_emg(emg_raw)
        resis_resampled = self.align_and_resample(time_resis, resis_raw, len(angle_clean))
        resis_clean = self.filter_kinematics(resis_resampled, self.fs_resis)
        rep_boundaries = self.segment_repetitions(angle_clean)

        reps_data = []
        for i in range(len(rep_boundaries) - 1):
            s, e = rep_boundaries[i], rep_boundaries[i + 1]
            if (e - s) < 2500:
                continue
            emg_s = min(s * 2, max(len(emg_clean) - 1, 0))
            emg_e = min(e * 2, len(emg_clean))
            reps_data.append(
                {
                    "angle": angle_clean[s:e],
                    "resistance": resis_clean[s:e],
                    "emg": emg_clean[emg_s:emg_e],
                }
            )
        return reps_data, angle_clean, rep_boundaries


class ElbowMusculoskeletalModel:
    def __init__(self, m_dumbbell: float = 10.0, m_forearm: float = 1.5, a: float = 0.33,
                 b: float = 0.26, mc: float = 0.04, mb: float = 0.16):
        self.g = 9.81
        self.m_total = m_dumbbell + m_forearm
        self.a = a
        self.b = b
        self.mc = mc
        self.mb = mb
        self.M1 = self.m_total * self.g * (self.b / 2.0)

    def compute(self, angle_adc: np.ndarray, fs: float = FS_ANGLE):
        theta_deg = np.asarray(angle_adc, dtype=float) / -22.0
        theta_rad = np.deg2rad(theta_deg)

        dt = 1.0 / fs
        omega = np.gradient(theta_rad, dt)
        alpha = np.gradient(omega, dt)

        numerator = self.m_total * self.g * self.mb + self.M1 * alpha
        F = numerator / self.mc
        torque = self.mc * F

        c_theta = np.sqrt(self.a ** 2 + self.b ** 2 + 2 * self.a * self.b * np.cos(theta_rad))
        v1 = np.gradient(c_theta, dt)
        power = F * v1

        return F, torque, power, omega, alpha


def discover_trial_groups(root_dir: Path) -> list[dict[str, str]]:
    angle_files = glob.glob(str(root_dir / "**" / "angle-*.txt"), recursive=True)
    groups = []
    for af in sorted(angle_files):
        af_norm = af.replace("\\", "/")
        if "\u5e9f\u6570\u636e" in af_norm:
            continue
        folder = os.path.dirname(af)
        match = re.search(r"angle-(\d+)\.txt$", os.path.basename(af))
        if not match:
            continue
        sid = match.group(1)
        emg_path = os.path.join(folder, f"emg-{sid}.txt")
        re_path = os.path.join(folder, f"re-{sid}.txt")
        rt_path = os.path.join(folder, f"rt-{sid}.txt")
        if not all(os.path.isfile(p) for p in [emg_path, re_path, rt_path]):
            continue

        date_tag = "unknown"
        for part in af_norm.split("/"):
            if re.match(r"^\d{1,2}\.\d{1,2}$", part):
                date_tag = part
                break

        groups.append(
            {
                "trial_id": f"{date_tag}_{sid}",
                "date": date_tag,
                "subject_id": sid,
                "angle": af,
                "emg": emg_path,
                "re": re_path,
                "rt": rt_path,
            }
        )
    return groups


def compute_psd(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    if x.size < 8:
        return np.array([]), np.array([])
    nperseg = min(256, x.size)
    freqs, psd = signal.welch(x, fs=fs, nperseg=nperseg)
    valid = np.isfinite(freqs) & np.isfinite(psd) & (psd >= 0)
    return freqs[valid], psd[valid]


def compute_mdf(x: np.ndarray, fs: float) -> float:
    freqs, psd = compute_psd(x, fs)
    total_power = psd.sum()
    if freqs.size == 0 or total_power <= EPS:
        return np.nan
    cdf = np.cumsum(psd)
    idx = int(np.searchsorted(cdf, 0.5 * total_power, side="left"))
    idx = int(np.clip(idx, 0, len(freqs) - 1))
    return float(freqs[idx])


def compute_mnf(x: np.ndarray, fs: float) -> float:
    freqs, psd = compute_psd(x, fs)
    total_power = psd.sum()
    if freqs.size == 0 or total_power <= EPS:
        return np.nan
    return float(np.sum(freqs * psd) / total_power)


def compute_spectral_entropy(x: np.ndarray, fs: float) -> float:
    _, psd = compute_psd(x, fs)
    total_power = psd.sum()
    if psd.size == 0 or total_power <= EPS:
        return np.nan
    prob = np.clip(psd / total_power, EPS, None)
    return float(-np.sum(prob * np.log(prob)))


def build_emg_envelope(emg: np.ndarray, fs_emg: float = FS_EMG) -> np.ndarray:
    emg = np.asarray(emg, dtype=float)
    if emg.size == 0:
        return emg.copy()
    rectified = np.abs(emg)
    return lowpass_signal(rectified, fs=fs_emg, cutoff_hz=EMG_ENVELOPE_LP_HZ, order=4)


def compute_xcorr_delay(
    emg_envelope: np.ndarray,
    torque: np.ndarray,
    fs: float = FS_ANGLE,
    max_lag_ms: float = MAX_XCORR_LAG_MS,
) -> tuple[float, float]:
    env = np.asarray(emg_envelope, dtype=float)
    tq = np.asarray(torque, dtype=float)
    n = min(env.size, tq.size)
    if n < 8:
        return np.nan, np.nan

    env = env[:n]
    tq = tq[:n]
    valid = np.isfinite(env) & np.isfinite(tq)
    if valid.sum() < 8:
        return np.nan, np.nan

    env = env[valid]
    tq = tq[valid]
    env = env - np.mean(env)
    tq = tq - np.mean(tq)

    env_norm = np.linalg.norm(env)
    tq_norm = np.linalg.norm(tq)
    if env_norm <= EPS or tq_norm <= EPS:
        return np.nan, np.nan

    xcorr = signal.correlate(tq, env, mode="full", method="auto") / (env_norm * tq_norm)
    lags = signal.correlation_lags(tq.size, env.size, mode="full")

    max_lag_samples = int(round(max_lag_ms * fs / 1000.0))
    # EMG-to-torque delay is constrained to a causal, non-negative lag window.
    lag_mask = (lags >= 0) & (lags <= max_lag_samples)
    if not np.any(lag_mask):
        return np.nan, np.nan

    xcorr = xcorr[lag_mask]
    lags = lags[lag_mask]
    if xcorr.size == 0 or not np.isfinite(xcorr).any():
        return np.nan, np.nan

    peak_idx = int(np.nanargmax(xcorr))
    peak = float(xcorr[peak_idx])
    # If the best causal correlation is non-positive, the segment does not
    # exhibit a meaningful EMG-leading torque coupling. In that case the
    # corresponding delay is physiologically uninterpretable.
    if not np.isfinite(peak) or peak <= 0.0:
        return np.nan, np.nan
    delay_ms = float(lags[peak_idx] * 1000.0 / fs)
    return peak, delay_ms


def compute_torque_cv(torque: np.ndarray) -> float:
    torque = np.asarray(torque, dtype=float)
    torque = torque[np.isfinite(torque)]
    if torque.size == 0:
        return np.nan
    scale = float(np.mean(np.abs(torque)))
    if not np.isfinite(scale) or scale <= EPS:
        return np.nan
    std_val = float(np.std(torque, ddof=0))
    return float(std_val / scale)


def compute_res_activation_flex_diff(
    angle_adc: np.ndarray,
    resistance: np.ndarray,
    emg: np.ndarray,
    fs_angle: float = FS_ANGLE,
    fs_emg: float = FS_EMG,
) -> tuple[float, float]:
    angle_deg = np.asarray(angle_adc, dtype=float) / -22.0
    resistance = np.asarray(resistance, dtype=float)
    emg = np.asarray(emg, dtype=float)
    if resistance.size == 0 or angle_deg.size == 0 or emg.size == 0:
        return np.nan, np.nan

    emg_env = build_emg_envelope(emg, fs_emg=fs_emg)
    idx_act_emg = int(np.argmax(emg_env)) if emg_env.size else 0
    idx_act_angle = int(round(idx_act_emg * fs_angle / fs_emg))
    idx_act_angle = int(np.clip(idx_act_angle, 0, resistance.size - 1))

    idx_flex = int(np.argmax(angle_deg)) if angle_deg.size else 0
    idx_flex = int(np.clip(idx_flex, 0, resistance.size - 1))

    res_act = float(resistance[idx_act_angle])
    res_flex = float(resistance[idx_flex])
    diff = res_act - res_flex
    diff_base_norm = abs(diff) / max(float(np.max(resistance) - np.min(resistance)), EPS)
    return float(diff), float(diff_base_norm)


def compute_causal_window_slope(values: np.ndarray, positions: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    positions = np.asarray(positions, dtype=float)
    valid = np.isfinite(values) & np.isfinite(positions)
    values = values[valid]
    positions = positions[valid]
    if values.size < 2:
        return 0.0
    x_centered = positions - np.mean(positions)
    denom = float(np.sum(x_centered ** 2))
    if denom <= EPS:
        return 0.0
    y_centered = values - np.mean(values)
    return float(np.sum(x_centered * y_centered) / denom)


def add_trialwise_causal_slopes(df: pd.DataFrame, source_col: str, new_col: str, window: int = 3) -> None:
    slope_values = np.zeros(len(df), dtype=float)
    grouped = df.sort_values(["trial_id", "rep_index"]).groupby("trial_id", sort=False)

    for _, grp in grouped:
        idx = grp.index.to_list()
        reps = grp["rep_index"].to_numpy(dtype=float)
        values = grp[source_col].to_numpy(dtype=float)
        for local_i, global_idx in enumerate(idx):
            start = max(0, local_i - window + 1)
            slope_values[df.index.get_loc(global_idx)] = compute_causal_window_slope(
                values[start:local_i + 1],
                reps[start:local_i + 1],
            )

    df[new_col] = slope_values


def add_trial_baseline_ratio(df: pd.DataFrame, source_col: str, new_col: str) -> None:
    out = np.zeros(len(df), dtype=float)
    grouped = df.sort_values(["trial_id", "rep_index"]).groupby("trial_id", sort=False)
    for _, grp in grouped:
        idx = grp.index.to_list()
        values = grp[source_col].to_numpy(dtype=float)
        baseline = float(values[0]) if values.size else np.nan
        if np.isfinite(baseline):
            scale = float(np.nanmedian(np.abs(values[np.isfinite(values)]))) if np.isfinite(values).any() else np.nan
            baseline_eps = max(EPS, BASELINE_RATIO_REL_EPS * scale) if np.isfinite(scale) else EPS
            denom = np.copysign(max(abs(baseline), baseline_eps), baseline)
            normalized = values / denom
        else:
            normalized = np.full_like(values, np.nan, dtype=float)
        for local_i, global_idx in enumerate(idx):
            out[df.index.get_loc(global_idx)] = normalized[local_i]
    df[new_col] = out


def compute_segment_cv(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 4:
        return np.nan
    # Use mean absolute torque as denominator so the feature remains stable
    # under different sign conventions of the inverse-dynamics torque.
    scale = float(np.mean(np.abs(values)))
    if scale <= EPS:
        return np.nan
    return float(np.std(values, ddof=0) / scale)


def compute_segment_rms(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 4:
        return np.nan
    return float(np.sqrt(np.mean(values ** 2)))


def compute_segment_meanabs(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 4:
        return np.nan
    return float(np.mean(np.abs(values)))


def compute_segment_worknorm(force_values: np.ndarray, omega_values: np.ndarray, fs: float) -> float:
    force_values = np.asarray(force_values, dtype=float)
    omega_values = np.asarray(omega_values, dtype=float)
    n = min(force_values.size, omega_values.size)
    if n < 4 or fs <= 0:
        return np.nan
    force_values = force_values[:n]
    omega_values = omega_values[:n]
    valid = np.isfinite(force_values) & np.isfinite(omega_values)
    if valid.sum() < 4:
        return np.nan
    # Absolute power integrated over time, then normalized by segment duration.
    # This yields a positive stage-wise output capability proxy and avoids
    # cancellation from opposite movement directions.
    power_abs = np.abs(force_values[valid] * omega_values[valid])
    duration = float(valid.sum() / fs)
    if duration <= EPS:
        return np.nan
    work_abs = float(np.trapz(power_abs, dx=1.0 / fs))
    return float(work_abs / duration)


def compute_segment_slope(values: np.ndarray, fs: float) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 4:
        return np.nan
    t = np.arange(values.size, dtype=float) / fs
    slope = compute_causal_window_slope(values, t)
    scale = float(np.mean(np.abs(values)))
    if scale <= EPS:
        return np.nan
    return float(slope / scale)


def compute_peak_rfd(values: np.ndarray, fs: float) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 5:
        return np.nan
    rfd = np.gradient(values, 1.0 / fs)
    if not np.isfinite(rfd).any():
        return np.nan
    return float(np.nanmax(np.abs(rfd)))


def compute_nme_like(force_values: np.ndarray, emg_envelope: np.ndarray) -> float:
    force_values = np.asarray(force_values, dtype=float)
    emg_envelope = np.asarray(emg_envelope, dtype=float)
    n = min(force_values.size, emg_envelope.size)
    if n < 4:
        return np.nan
    force_values = force_values[:n]
    emg_envelope = emg_envelope[:n]
    valid = np.isfinite(force_values) & np.isfinite(emg_envelope)
    if valid.sum() < 4:
        return np.nan
    num = float(np.mean(np.abs(force_values[valid])))
    den = float(np.mean(emg_envelope[valid]))
    if den <= EPS:
        return np.nan
    return float(num / den)


def to_emg_slice(angle_slice: slice, n_emg: int) -> slice:
    start = 0 if angle_slice.start is None else int(angle_slice.start)
    stop = 0 if angle_slice.stop is None else int(angle_slice.stop)
    s = int(round(start * FS_EMG / FS_ANGLE))
    e = int(round(stop * FS_EMG / FS_ANGLE))
    s = int(np.clip(s, 0, max(n_emg - 1, 0))) if n_emg > 0 else 0
    e = int(np.clip(e, s + 1, n_emg)) if n_emg > 0 else 0
    return slice(s, e)


def centered_window(center: int, length: int, n: int) -> tuple[int, int]:
    length = max(1, int(length))
    if n <= 0:
        return 0, 0
    start = int(round(center - length / 2.0))
    start = int(np.clip(start, 0, max(n - length, 0)))
    end = min(n, start + length)
    return start, end


def find_run_containing(mask: np.ndarray, center: int) -> tuple[int, int] | None:
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0:
        return None
    center = int(np.clip(center, 0, mask.size - 1))
    if not mask[center]:
        return None
    start = center
    end = center + 1
    while start > 0 and mask[start - 1]:
        start -= 1
    while end < mask.size and mask[end]:
        end += 1
    return start, end


def segment_rep_phases(
    angle_adc: np.ndarray,
    torque_clean: np.ndarray,
    omega_rad: np.ndarray,
    fs: float = FS_ANGLE,
) -> dict[str, float | int | slice]:
    angle_adc = np.asarray(angle_adc, dtype=float)
    torque_clean = np.asarray(torque_clean, dtype=float)
    omega_rad = np.asarray(omega_rad, dtype=float)
    n = min(len(angle_adc), len(torque_clean), len(omega_rad))
    if n < 16:
        return {
            "conc": slice(0, max(1, n // 3)),
            "mid": slice(max(1, n // 3), max(2, 2 * n // 3)),
            "ecc": slice(max(2, 2 * n // 3), n),
            "peak_idx": int(max(0, n // 2)),
            "mid_gate_frac": 0.0,
            "omega_th_rad_s": np.nan,
            "tau_th": np.nan,
        }

    theta_deg = angle_adc[:n] / -22.0
    torque_clean = torque_clean[:n]
    omega_clean = lowpass_signal(omega_rad[:n], fs=fs, cutoff_hz=5.0, order=2)
    omega_abs = np.abs(omega_clean)
    tau_abs = np.abs(torque_clean)
    peak_idx = int(np.nanargmax(theta_deg)) if np.isfinite(theta_deg).any() else int(n // 2)

    omega_p95 = safe_percentile(omega_abs, 95.0, default=0.0)
    omega_floor = np.deg2rad(PHASE_OMEGA_MIN_DEG_S)
    omega_th = max(PHASE_OMEGA_REL * omega_p95, omega_floor)

    omega_mask = np.isfinite(omega_abs) & (omega_abs <= omega_th)
    tau_th = safe_percentile(tau_abs, PHASE_TORQUE_GATE_Q, default=0.0)
    gated_mask = omega_mask.copy()
    if np.isfinite(tau_th) and tau_th > EPS and np.isfinite(tau_abs).any():
        tau_mask = tau_abs >= tau_th
        if np.any(omega_mask & tau_mask):
            gated_mask = omega_mask & tau_mask

    run = find_run_containing(gated_mask, peak_idx)
    if run is None:
        run = find_run_containing(omega_mask, peak_idx)

    run_len = int(run[1] - run[0]) if run is not None else 0
    min_mid_len = int(round(PHASE_MID_MIN_MS * fs / 1000.0))
    min_dyn_len = int(round(PHASE_DYN_MIN_MS * fs / 1000.0))
    max_mid_len = max(min_mid_len, int(round(PHASE_MID_MAX_FRAC * n)))

    if run is None:
        mid_start, mid_end = centered_window(peak_idx, min_mid_len, n)
    else:
        raw_start, raw_end = run
        raw_len = raw_end - raw_start
        target_len = int(np.clip(raw_len, min_mid_len, max_mid_len))
        mid_start, mid_end = centered_window(peak_idx, target_len, n)

    if mid_start < min_dyn_len:
        shift = min_dyn_len - mid_start
        mid_start += shift
        mid_end = min(n, mid_end + shift)
    if (n - mid_end) < min_dyn_len:
        shift = min_dyn_len - (n - mid_end)
        mid_start = max(0, mid_start - shift)
        mid_end -= shift

    if mid_end <= mid_start:
        mid_start, mid_end = centered_window(peak_idx, min_mid_len, n)
    if mid_start <= 0:
        mid_start = max(1, min_dyn_len)
    if mid_end >= n:
        mid_end = max(mid_start + 1, n - min_dyn_len)
    if mid_end <= mid_start:
        mid_start = max(1, n // 3)
        mid_end = max(mid_start + 1, min(n - 1, 2 * n // 3))

    return {
        "conc": slice(0, mid_start),
        "mid": slice(mid_start, mid_end),
        "ecc": slice(mid_end, n),
        "peak_idx": peak_idx,
        "mid_gate_frac": float(run_len / max(n, 1)),
        "omega_th_rad_s": float(omega_th),
        "tau_th": float(tau_th) if np.isfinite(tau_th) else np.nan,
    }


def rebuild_raw_rep_features() -> pd.DataFrame:
    print("\n" + "=" * 72)
    print("  Rebuilding raw repetition features for v6")
    print("=" * 72)
    groups = discover_trial_groups(RAW_ROOT)
    print(f"[SCAN] valid raw trial groups: {len(groups)}")

    pp = BiomechanicsPreprocessor()
    model = ElbowMusculoskeletalModel(m_dumbbell=10.0, m_forearm=1.5)
    rows = []
    n_ok = 0
    n_err = 0

    for gi, group in enumerate(groups, start=1):
        tag = group["trial_id"]
        try:
            angle_raw = np.loadtxt(group["angle"])
            emg_raw = np.loadtxt(group["emg"])
            resis_raw = np.loadtxt(group["re"])
            time_resis = np.loadtxt(group["rt"])

            if len(resis_raw) < 100 or len(angle_raw) < 100:
                n_err += 1
                print(f"  [{gi:02d}/{len(groups)}] {tag}: too short, skipped")
                continue

            reps, _, _ = pp.process_single_trial(angle_raw, emg_raw, time_resis, resis_raw)
            if not reps:
                n_err += 1
                print(f"  [{gi:02d}/{len(groups)}] {tag}: no valid repetition")
                continue

            for ri, rep in enumerate(reps):
                angle_rep = np.asarray(rep["angle"], dtype=float)
                emg_rep = np.asarray(rep["emg"], dtype=float)
                res_rep = np.asarray(rep["resistance"], dtype=float)

                F_rep, torque_rep, _, omega_rep, _ = model.compute(angle_rep, fs=pp.fs_angle)
                tension_clean = lowpass_signal(F_rep, fs=pp.fs_angle, cutoff_hz=5.0, order=4)
                torque_clean = lowpass_signal(torque_rep, fs=pp.fs_angle, cutoff_hz=5.0, order=4)
                omega_clean = lowpass_signal(omega_rep, fs=pp.fs_angle, cutoff_hz=5.0, order=2)
                emg_env = build_emg_envelope(emg_rep, fs_emg=pp.fs_emg)
                emg_env_aligned = resample_safe(emg_env, len(torque_clean))
                phase = segment_rep_phases(angle_rep, torque_clean, omega_clean, fs=pp.fs_angle)
                conc_slice = phase["conc"]
                mid_slice = phase["mid"]
                ecc_slice = phase["ecc"]
                conc_emg_slice = to_emg_slice(conc_slice, len(emg_rep))
                mid_emg_slice = to_emg_slice(mid_slice, len(emg_rep))

                res_activation_flex_diff, res_activation_flex_diff_norm = compute_res_activation_flex_diff(
                    angle_rep,
                    res_rep,
                    emg_rep,
                    fs_angle=pp.fs_angle,
                    fs_emg=pp.fs_emg,
                )
                xcorr_peak_conc, delay_conc_ms = compute_xcorr_delay(
                    emg_env_aligned[conc_slice],
                    torque_clean[conc_slice],
                    fs=pp.fs_angle,
                    max_lag_ms=MAX_XCORR_LAG_MS,
                )

                rows.append(
                    {
                        "trial_id": tag,
                        "rep_index": ri,
                        "raw_rep_len_angle": len(angle_rep),
                        "raw_rep_len_emg": len(emg_rep),
                        "emg_mnf": compute_mnf(emg_rep, pp.fs_emg),
                        "emg_mdf_mid": compute_mdf(emg_rep[mid_emg_slice], pp.fs_emg),
                        "omega_mean_conc": float(np.rad2deg(np.mean(np.abs(omega_clean[conc_slice]))))
                        if np.size(omega_clean[conc_slice]) > 0
                        else np.nan,
                        "omega_mean_ecc": float(np.rad2deg(np.mean(np.abs(omega_clean[ecc_slice]))))
                        if np.size(omega_clean[ecc_slice]) > 0
                        else np.nan,
                        "dwell_frac_mid": float(phase["mid_gate_frac"]),
                        "phase_frac_conc": float((conc_slice.stop - conc_slice.start) / max(len(torque_clean), 1)),
                        "phase_frac_mid": float((mid_slice.stop - mid_slice.start) / max(len(torque_clean), 1)),
                        "phase_frac_ecc": float((ecc_slice.stop - ecc_slice.start) / max(len(torque_clean), 1)),
                        "torque_cv_mid": compute_segment_cv(torque_clean[mid_slice]),
                        "torque_slope_mid": compute_segment_slope(torque_clean[mid_slice], pp.fs_angle),
                        "peak_rfd_conc": compute_peak_rfd(torque_clean[conc_slice], pp.fs_angle),
                        "torque_cv_ecc": compute_segment_cv(torque_clean[ecc_slice]),
                        "tension_meanabs_total": compute_segment_meanabs(tension_clean),
                        "tension_meanabs_conc": compute_segment_meanabs(tension_clean[conc_slice]),
                        "tension_meanabs_ecc": compute_segment_meanabs(tension_clean[ecc_slice]),
                        "tension_rms_conc": compute_segment_rms(tension_clean[conc_slice]),
                        "tension_rms_ecc": compute_segment_rms(tension_clean[ecc_slice]),
                        "tension_worknorm_total": compute_segment_worknorm(tension_clean, omega_clean, pp.fs_angle),
                        "tension_worknorm_conc": compute_segment_worknorm(tension_clean[conc_slice], omega_clean[conc_slice], pp.fs_angle),
                        "tension_worknorm_ecc": compute_segment_worknorm(tension_clean[ecc_slice], omega_clean[ecc_slice], pp.fs_angle),
                        "torque_rms_conc": compute_segment_rms(torque_clean[conc_slice]),
                        "torque_rms_ecc": compute_segment_rms(torque_clean[ecc_slice]),
                        "xcorr_peak_conc": xcorr_peak_conc,
                        "emg_to_torque_delay_conc_ms": delay_conc_ms,
                        "nme_mid_raw": compute_nme_like(F_rep[mid_slice], emg_env_aligned[mid_slice]),
                        "res_activation_flex_diff": res_activation_flex_diff,
                        "res_activation_flex_diff_norm": res_activation_flex_diff_norm,
                        "raw_nme_norm_check": float(
                            safe_divide(np.sqrt(np.mean(F_rep ** 2)), max(np.sqrt(np.mean(emg_rep ** 2)), EPS))
                        ),
                    }
                )

            n_ok += 1
            print(f"  [{gi:02d}/{len(groups)}] {tag}: {len(reps)} reps rebuilt")
        except Exception as exc:
            n_err += 1
            print(f"  [{gi:02d}/{len(groups)}] {tag}: ERROR -> {exc}")

    raw_df = pd.DataFrame(rows)
    print(f"\n[RAW] successful groups: {n_ok}, failed/skipped: {n_err}, reps: {len(raw_df)}")
    return raw_df


def clip_resistance_outliers(df: pd.DataFrame) -> None:
    for col in ["res_hysteresis", "res_peak_valley", "res_peak_valley_norm"]:
        if col not in df.columns:
            continue
        v = df[col].to_numpy(dtype=float, copy=True)
        finite = np.isfinite(v)
        if finite.sum() == 0:
            continue
        p01, p99 = np.nanpercentile(v[finite], [1, 99])
        n_bad = int((~finite | (v < p01) | (v > p99)).sum())
        v[~finite] = safe_median(v[finite])
        v = np.clip(v, p01, p99)
        df[col] = v
        if n_bad > 0:
            print(f"[CLIP] {col}: {n_bad} values -> [{p01:.2e}, {p99:.2e}]")


def load_base_dataset() -> pd.DataFrame:
    if V3_DATASET.exists():
        src = V3_DATASET
    elif V2_FALLBACK.exists():
        src = V2_FALLBACK
    elif P2_DATASET.exists():
        src = P2_DATASET
    else:
        raise FileNotFoundError("No base dataset found for coupled feature v6.")
    df = pd.read_pickle(src)
    print(f"[LOAD] base dataset: {src}")
    print(f"       shape = {df.shape}")
    return df


def merge_base_with_raw(base_df: pd.DataFrame, raw_df: pd.DataFrame) -> pd.DataFrame:
    key_cols = ["trial_id", "rep_index"]

    if raw_df.duplicated(key_cols).any():
        dup_count = int(raw_df.duplicated(key_cols).sum())
        raise RuntimeError(f"raw rebuilt dataframe has duplicate keys: {dup_count}")

    merged = base_df.merge(raw_df, on=key_cols, how="left", validate="one_to_one")
    missing_mask = merged["emg_mnf"].isna()
    missing_count = int(missing_mask.sum())
    print(f"[MERGE] raw feature coverage: {len(merged) - missing_count}/{len(merged)}")
    if missing_count > 0:
        missed = merged.loc[missing_mask, key_cols].head(10)
        print("[MERGE] missing raw keys (head):")
        print(missed.to_string(index=False))
        raise RuntimeError("Raw repetition features failed to cover all rows.")

    if "rep_len_angle" in merged.columns and "raw_rep_len_angle" in merged.columns:
        angle_mismatch = int((merged["rep_len_angle"] != merged["raw_rep_len_angle"]).sum())
        emg_mismatch = int((merged["rep_len_emg"] != merged["raw_rep_len_emg"]).sum())
        print(f"[CHECK] rep_len mismatches -> angle: {angle_mismatch}, emg: {emg_mismatch}")

    return merged


def add_delta_s_phase(df: pd.DataFrame) -> None:
    duration_ms = 1000.0 * df["rep_len_angle"].to_numpy(dtype=float) / FS_ANGLE
    df["delta_s_phase"] = safe_divide(df["delta_s_ms"].to_numpy(dtype=float), duration_ms)


def sanitize_new_features(df: pd.DataFrame, cols: list[str]) -> None:
    for col in cols:
        values = df[col].to_numpy(dtype=float, copy=True)
        finite = np.isfinite(values)
        missing = int((~finite).sum())
        if finite.any():
            fill_value = safe_median(values[finite])
        else:
            fill_value = 0.0
        values[~finite] = fill_value
        df[col] = values
        if missing > 0:
            print(f"[FILL] {col}: replaced {missing} non-finite values with median={fill_value:.6g}")


def add_validity_flag(df: pd.DataFrame, source_cols: list[str], flag_col: str) -> None:
    valid = np.ones(len(df), dtype=bool)
    for col in source_cols:
        valid &= np.isfinite(df[col].to_numpy(dtype=float))
    df[flag_col] = valid.astype(np.uint8)


def winsorize_columns(df: pd.DataFrame, cols: list[str], lower_q: float = 1.0, upper_q: float = 99.0) -> None:
    for col in cols:
        values = df[col].to_numpy(dtype=float, copy=True)
        finite = np.isfinite(values)
        if finite.sum() < 10:
            continue
        lo = float(np.nanpercentile(values[finite], lower_q))
        hi = float(np.nanpercentile(values[finite], upper_q))
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            continue
        n_clip = int(((values < lo) | (values > hi)).sum())
        values = np.clip(values, lo, hi)
        df[col] = values
        if n_clip > 0:
            print(f"[CLIP] {col}: {n_clip} values -> [{lo:.6g}, {hi:.6g}]")


def build_audit_table(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows = []
    for feat in features:
        values = df[feat].to_numpy(dtype=float)
        finite = np.isfinite(values)
        missing_rate = float(1.0 - finite.mean())
        if finite.sum() < 10:
            rows.append(
                {
                    "feature": feat,
                    "branch": branch_of_feature(feat),
                    "rho_global": np.nan,
                    "abs_rho": np.nan,
                    "median_trial_rho": np.nan,
                    "n_negative_trials": -1,
                    "missing_rate": missing_rate,
                }
            )
            continue

        rho_global, _ = sp.spearmanr(values[finite], df.loc[finite, "p_label"].to_numpy(dtype=float))

        trial_rhos = []
        for _, grp in df.groupby("trial_id"):
            vg = grp[feat].to_numpy(dtype=float)
            fg = np.isfinite(vg)
            if fg.sum() >= 4:
                rho_trial, _ = sp.spearmanr(vg[fg], grp.loc[fg, "p_label"].to_numpy(dtype=float))
                if np.isfinite(rho_trial):
                    trial_rhos.append(float(rho_trial))

        rows.append(
            {
                "feature": feat,
                "branch": branch_of_feature(feat),
                "rho_global": float(rho_global) if np.isfinite(rho_global) else np.nan,
                "abs_rho": abs(float(rho_global)) if np.isfinite(rho_global) else np.nan,
                "median_trial_rho": float(np.median(trial_rhos)) if trial_rhos else np.nan,
                "n_negative_trials": int(sum(1 for x in trial_rhos if x < 0)) if trial_rhos else -1,
                "missing_rate": missing_rate,
            }
        )

    audit_df = pd.DataFrame(rows).sort_values("abs_rho", ascending=False, na_position="last")
    return audit_df


def branch_of_feature(feature: str) -> str:
    if feature in BRANCH_A_V6:
        return "A"
    if feature in BRANCH_B_V6:
        return "B"
    if feature in BRANCH_C_V6:
        return "C"
    if feature in BRANCH_EXPLORATORY_V6:
        return "X"
    return "?"


def plot_correlation_matrix(df: pd.DataFrame, features: list[str]) -> None:
    corr = df[features].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(features)))
    ax.set_yticks(range(len(features)))
    ax.set_xticklabels(features, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(features, fontsize=8)
    for i in range(len(features)):
        for j in range(len(features)):
            value = corr.values[i, j]
            color = "white" if abs(value) > 0.6 else "black"
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=6.5, color=color)
    ax.set_title("PINN Input Feature Correlation Matrix (v6)", fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.8).set_label("Spearman rho")
    fig.tight_layout()
    ensure_parent(OUT_CORR_PNG)
    fig.savefig(OUT_CORR_PNG, dpi=150)
    plt.close(fig)
    print(f"[SAVE] {OUT_CORR_PNG}")


def plot_audit_ranking(audit_df: pd.DataFrame) -> None:
    color_map = {"A": "#1565C0", "B": "#2E7D32", "C": "#D32F2F", "X": "#6D4C41"}
    colors = [color_map.get(branch, "#757575") for branch in audit_df["branch"]]
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.barh(range(len(audit_df)), audit_df["abs_rho"].to_numpy(dtype=float), color=colors, edgecolor="white")
    ax.set_yticks(range(len(audit_df)))
    ax.set_yticklabels(audit_df["feature"], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("|Spearman rho| vs p_label")
    ax.set_title("Feature Ranking by Branch (A/B/C core + X exploratory)", fontsize=11, fontweight="bold")
    for i, value in enumerate(audit_df["abs_rho"].to_numpy(dtype=float)):
        if np.isfinite(value):
            ax.text(value + 0.003, i, f"{value:.3f}", va="center", fontsize=8)
    ax.grid(True, alpha=0.2, axis="x")
    fig.tight_layout()
    ensure_parent(OUT_RANK_PNG)
    fig.savefig(OUT_RANK_PNG, dpi=150)
    plt.close(fig)
    print(f"[SAVE] {OUT_RANK_PNG}")


def plot_trial_trajectories(df: pd.DataFrame) -> None:
    trial_ids = df.groupby("trial_id").size().sort_values(ascending=False).head(5).index.tolist()
    fig, axes = plt.subplots(1, 4, figsize=(21, 4.8))

    for trial_id in trial_ids:
        grp = df[df["trial_id"] == trial_id].sort_values("rep_index")
        axes[0].plot(grp["rep_index"], grp["p_label"], "o-", ms=3, lw=1, alpha=0.8, label=trial_id)
        axes[1].plot(
            grp["rep_index"],
            grp["emg_to_torque_delay_conc_ms"].where(grp["emg_to_torque_delay_conc_valid"] > 0, np.nan),
            "o-",
            ms=3,
            lw=1,
            alpha=0.8,
            label=trial_id,
        )
        axes[2].plot(grp["rep_index"], grp["nme_mid_norm"], "o-", ms=3, lw=1, alpha=0.8, label=trial_id)
        axes[3].plot(grp["rep_index"], grp["torque_cv_mid"], "o-", ms=3, lw=1, alpha=0.8, label=trial_id)

    axes[0].set_title("Fatigue progress (p_label)", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("rep_index")
    axes[0].set_ylabel("p_label")
    axes[0].grid(True, alpha=0.2)
    axes[0].legend(fontsize=6, ncol=2)

    axes[1].set_title("emg_to_torque_delay_conc_ms", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("rep_index")
    axes[1].set_ylabel("delay (ms)")
    axes[1].axhline(0.0, color="black", lw=0.8, ls="--", alpha=0.6)
    axes[1].grid(True, alpha=0.2)
    axes[1].legend(fontsize=6, ncol=2)

    axes[2].set_title("nme_mid_norm trajectories", fontsize=10, fontweight="bold")
    axes[2].set_xlabel("rep_index")
    axes[2].set_ylabel("nme_mid_norm")
    axes[2].grid(True, alpha=0.2)
    axes[2].legend(fontsize=6, ncol=2)

    axes[3].set_title("torque_cv_mid trajectories", fontsize=10, fontweight="bold")
    axes[3].set_xlabel("rep_index")
    axes[3].set_ylabel("CV")
    axes[3].grid(True, alpha=0.2)
    axes[3].legend(fontsize=6, ncol=2)

    fig.tight_layout()
    ensure_parent(OUT_TRAJ_PNG)
    fig.savefig(OUT_TRAJ_PNG, dpi=150)
    plt.close(fig)
    print(f"[SAVE] {OUT_TRAJ_PNG}")


def print_branch_summary(df: pd.DataFrame) -> None:
    print("\n" + "=" * 72)
    print("  v6 branch definition summary")
    print("=" * 72)
    print(f"Branch A ({len(BRANCH_A_V6)}): {BRANCH_A_V6}")
    print(f"Branch B ({len(BRANCH_B_V6)}): {BRANCH_B_V6}")
    print(f"Branch C ({len(BRANCH_C_V6)}): {BRANCH_C_V6}")
    print(f"Exploratory ({len(BRANCH_EXPLORATORY_V6)}): {BRANCH_EXPLORATORY_V6}")
    print(f"Final shape: {df.shape}")
    for feature in [
        "emg_mdf_mid",
        "omega_mean_conc",
        "dwell_frac_mid",
        "torque_cv_mid",
        "torque_slope_mid",
        "peak_rfd_conc",
        "nme_mid_norm",
        "emg_to_torque_delay_conc_ms",
    ]:
        values = df[feature].to_numpy(dtype=float)
        print(
            f"  {feature:<28} min={np.min(values):>10.4f} "
            f"median={np.median(values):>10.4f} max={np.max(values):>10.4f}"
        )


def main() -> None:
    print("=" * 72)
    print("  Coupled feature engineering v6")
    print("=" * 72)

    base_df = load_base_dataset()
    clip_resistance_outliers(base_df)

    raw_df = rebuild_raw_rep_features()
    df = merge_base_with_raw(base_df, raw_df)

    add_delta_s_phase(df)
    add_trialwise_causal_slopes(df, "nme_norm", "nme_norm_slope_w3", window=3)
    add_trial_baseline_ratio(df, "res_activation_flex_diff_norm", "res_activation_flex_diff_base_norm")
    add_trial_baseline_ratio(df, "nme_mid_raw", "nme_mid_norm")
    add_validity_flag(df, ["xcorr_peak_conc"], "xcorr_peak_conc_valid")
    add_validity_flag(df, ["emg_to_torque_delay_conc_ms"], "emg_to_torque_delay_conc_valid")
    audit_source_df = df.copy(deep=True)
    winsorize_columns(audit_source_df, ["nme_mid_norm"], lower_q=1.0, upper_q=99.0)

    new_cols = [
        "emg_mnf",
        "emg_mdf_mid",
        "omega_mean_conc",
        "omega_mean_ecc",
        "dwell_frac_mid",
        "phase_frac_conc",
        "phase_frac_mid",
        "phase_frac_ecc",
        "torque_cv_mid",
        "torque_slope_mid",
        "peak_rfd_conc",
        "torque_cv_ecc",
        "tension_meanabs_total",
        "tension_meanabs_conc",
        "tension_meanabs_ecc",
        "tension_rms_conc",
        "tension_rms_ecc",
        "tension_worknorm_total",
        "tension_worknorm_conc",
        "tension_worknorm_ecc",
        "torque_rms_conc",
        "torque_rms_ecc",
        "xcorr_peak_conc",
        "emg_to_torque_delay_conc_ms",
        "nme_mid_raw",
        "nme_mid_norm",
        "delta_s_phase",
        "nme_norm_slope_w3",
        "res_activation_flex_diff",
        "res_activation_flex_diff_norm",
        "res_activation_flex_diff_base_norm",
    ]
    sanitize_new_features(df, new_cols)
    winsorize_columns(df, ["nme_mid_norm"], lower_q=1.0, upper_q=99.0)

    drop_cols = [col for col in REDUNDANT_DROP_COLS if col in df.columns]
    drop_cols += [col for col in ["nme_mid_raw"] if col in df.columns]
    if drop_cols:
        drop_cols = sorted(set(drop_cols))
        df = df.drop(columns=drop_cols)
        print(f"[DROP] helper/redundant columns removed: {drop_cols}")

    helper_cols = [col for col in ["raw_rep_len_angle", "raw_rep_len_emg", "raw_nme_norm_check"] if col in df.columns]
    if helper_cols:
        df = df.drop(columns=helper_cols)

    audit_features = BRANCH_A_V6 + BRANCH_B_V6 + BRANCH_C_V6 + BRANCH_EXPLORATORY_V6
    missing_required = [col for col in audit_features + ["p_label", "trial_id", "rep_index"] if col not in df.columns]
    if missing_required:
        raise RuntimeError(f"v6 dataset missing required columns: {missing_required}")

    audit_df = build_audit_table(audit_source_df, audit_features)
    ensure_parent(OUT_AUDIT_CSV)
    audit_df.to_csv(OUT_AUDIT_CSV, index=False, encoding="utf-8-sig")
    print(f"[SAVE] {OUT_AUDIT_CSV}")

    print("\n" + "-" * 72)
    print("  Spearman audit table")
    print("-" * 72)
    print(
        f"{'Rank':<5} {'Branch':<6} {'Feature':<30} {'rho_global':>10} {'|rho|':>7} "
        f"{'med_trial':>10} {'n_neg':>6} {'miss%':>7}"
    )
    print("-" * 90)
    for idx, (_, row) in enumerate(audit_df.iterrows(), start=1):
        print(
            f"{idx:<5} {row['branch']:<6} {row['feature']:<30} "
            f"{row['rho_global']:>+10.4f} {row['abs_rho']:>7.4f} "
            f"{row['median_trial_rho']:>+10.4f} {int(row['n_negative_trials']):>6} "
            f"{row['missing_rate']:>7.4f}"
        )

    plot_correlation_matrix(df, audit_features)
    plot_audit_ranking(audit_df)
    plot_trial_trajectories(df)

    ensure_parent(OUT_PKL)
    df.to_pickle(OUT_PKL)
    print(f"[SAVE] {OUT_PKL} ({OUT_PKL.stat().st_size / 1024:.1f} KB)")

    print_branch_summary(df)

    print("\n" + "=" * 72)
    print("  Coupled feature engineering v6f completed")
    print("=" * 72)


if __name__ == "__main__":
    main()
