"""Estimate a reference-only angle from small regions around a detection box."""

import numpy as np

from ramp_angle.automatic import AngleUnavailable, _angle_between, _fit_samples
from ramp_angle.estimate import pixel_rays


def estimate_box_reference(depth, box, ramp_mask, excluded_boxes, fov):
    height, width = depth.shape
    left, top, right, bottom = np.clip(box, 0, [width, height, width, height])
    box_width, box_height = right - left, bottom - top
    x0 = round(left + 0.32 * box_width)
    x1 = round(right - 0.32 * box_width)
    margin = max(4, round(0.025 * box_height))
    edge = round(bottom)
    ramp_top = max(0, edge - round(0.22 * box_height))
    ground_top = edge + margin
    ground_bottom = min(height, edge + round(0.14 * box_height))
    if min(x1 - x0, edge - margin - ramp_top, ground_bottom - ground_top) < 12:
        raise AngleUnavailable("탐지 박스 아래의 기준 바닥이 충분히 보이지 않습니다.")

    ground_band = ramp_mask[ground_top:ground_bottom, x0:x1]
    if ground_band.mean() > 0.15 or ramp_mask[-3:, x0:x1].mean() > 0.15:
        raise AngleUnavailable("경사면이 기준 바닥 후보까지 이어집니다.")

    focal = width / (2 * np.tan(np.radians(fov / 2)))
    fits = []
    # Stay between the two rails. Do not transfer mask regions from the sides.
    for y0, y1, is_ground, label in (
        (ramp_top, edge - margin, False, "박스 중앙 경사면 후보"),
        (ground_top, ground_bottom, True, "박스 아래 기준 바닥 후보"),
    ):
        xs = np.linspace(x0, x1 - 1, min(32, x1 - x0), dtype=int)
        ys = np.linspace(y0, y1 - 1, min(24, y1 - y0), dtype=int)
        cols, rows = (axis.ravel() for axis in np.meshgrid(xs, ys))
        if is_ground:
            keep = ~ramp_mask[rows, cols]
            cols, rows = cols[keep], rows[keep]
        if len(cols) < 60:
            raise AngleUnavailable(f"{label}의 표본 수가 부족합니다.")
        fits.append(_fit_samples(depth, cols, rows, rows, excluded_boxes, focal, label))

    (ramp_normal, ramp_offset, ramp_points), (ground_normal, ground_offset, ground_points) = fits
    cols = np.linspace(x0, x1 - 1, 7)
    rays = pixel_rays(cols, np.full_like(cols, bottom), width, height, focal)
    projections = rays @ np.stack((ramp_normal, ground_normal), axis=1)
    if np.any(np.abs(projections) < 1e-8):
        raise AngleUnavailable("박스 하단에서 두 평면의 깊이를 확인하지 못했습니다.")
    seam_depths = np.array([ramp_offset, ground_offset]) / projections
    if np.any(~np.isfinite(seam_depths) | (seam_depths <= 0)):
        raise AngleUnavailable("박스 하단의 깊이 교점이 유효하지 않습니다.")
    separation = np.abs(seam_depths[:, 0] - seam_depths[:, 1]) / seam_depths.mean(axis=1)
    angle = _angle_between(ramp_normal, ground_normal)
    if np.quantile(separation, 0.75) > 0.04 or not 0 <= angle <= 45:
        raise AngleUnavailable("박스 하단의 두 평면이 맞닿는 조건을 통과하지 못했습니다.")
    return angle, ramp_points, ground_points
    