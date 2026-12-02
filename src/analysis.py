"""Connect YOLO detection with automatic depth-based ramp analysis."""

from math import ceil, floor, isclose
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from ramp_angle.automatic import AngleUnavailable, estimate_ramp_angle
from ramp_angle.estimate import estimate_depth
from ramp_angle.segmented import estimate_segmented_angle
from src.detection import ROOT, detect_ramp_with_image
from src.detection import ROOT, RampSegmentation, detect_ramp_with_image

RAMP_LABELS = {"ramp", "wheelchair ramp", "경사로"}
GROUND_LABELS = {"level ground", "ground", "기준 바닥", "기준면"}
OBSTACLE_LABELS = {"stair", "stairs", "staircase", "step", "steps", "계단", "obstacle", "장애물"}

DEFAULT_WEIGHTS = (
    ROOT / "best.pt",
    ROOT / "runs/detect/ramp_final/weights/best.pt",
    ROOT / "runs/detect/ramp_test_v2/weights/best.pt",
    ROOT / "runs/detect/ramp_test/weights/best.pt",
)


def resolve_weights(value):
    if not value.strip():
        for path in DEFAULT_WEIGHTS:
            if path.is_file():
                return path
        raise FileNotFoundError("프로젝트 폴더에 학습한 best.pt를 넣거나 모델 경로를 입력해 주세요.")
    path = Path(value.strip().strip('"')).expanduser()
    path = ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"모델 파일을 찾을 수 없습니다: {path}")
    return path


def _label(detection):
    return detection["class_name"].strip().casefold().replace("_", " ").replace("-", " ")


def _retry_ramp_crop(image, model):
    # Increase the fraction of the input occupied by an entrance ramp.
    # Ground prediction and depth estimation continue to use the full image.
    top = round(image.height * 0.40)
    crop = image.crop((0, top, image.width, image.height))
    results, _ = detect_ramp_with_image(crop, model=model)
    ramps = []
    for obj in results:
        mask = obj.get("mask")
        if _label(obj) not in RAMP_LABELS or mask is None:
            continue
        if mask.shape != (crop.height, crop.width) or not mask.any():
            continue
        left, upper, right, lower = obj["bbox"]
        ramps.append({
            **obj,
            "bbox": [left, upper + top, right, lower + top],
            "mask": np.pad(mask, ((top, 0), (0, 0)), constant_values=False),
            "from_crop": True,
        })
    return ramps


def _dual_segmentation(image, ramp_model, ground_model):
    if any(getattr(model, "task", None) != "segment" for model in (ramp_model, ground_model)):
        raise ValueError("모델을 두 개 사용할 때는 경사로와 바닥 모델 모두 세그멘테이션 모델이어야 합니다.")

    ramp_results, _ = detect_ramp_with_image(image, model=ramp_model)
    ground_results, _ = detect_ramp_with_image(image, model=ground_model)
    ground_objects = [
        obj for obj in ground_results if _label(obj) in GROUND_LABELS | OBSTACLE_LABELS
    ]
    ramps = [obj for obj in ramp_results if _label(obj) in RAMP_LABELS]
    retried = not ramps and image.height >= 80
    if retried:
        ramps = _retry_ramp_crop(image, ramp_model)
    detections = ground_objects + ramps
    preview = image.copy()
    _draw_masks(preview, detections)
    return detections, preview, retried


def _draw_masks(preview, objects):
    for obj in objects:
        mask = obj.get("mask")
        if mask is None or mask.shape != (preview.height, preview.width):
            continue
        label = _label(obj)
        if label in RAMP_LABELS:
            color = "deepskyblue"
        elif label in GROUND_LABELS:
            color = "darkorange"
        else:
            color = "crimson"
        tint = Image.new("RGB", preview.size, color)
        alpha = Image.fromarray(mask.astype("uint8") * 75)
        preview.paste(tint, (0, 0), alpha)


def _box_overlap(first, second):
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    first_area, second_area = ((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in (first, second))
    return intersection, first_area, second_area


def _boxes_conflict(first, second):
    intersection, first_area, second_area = _box_overlap(first, second)
    smaller_area = min(first_area, second_area)
    return smaller_area > 0 and intersection >= 0.30 * smaller_area


def _same_ramp(first, second):
    first_mask, second_mask = first.get("mask"), second.get("mask")
    if first_mask is not None and second_mask is not None:
        if first_mask is second_mask:
            return True
        intersection = np.count_nonzero(first_mask & second_mask)
        union = np.count_nonzero(first_mask | second_mask)
        return union > 0 and intersection >= 0.75 * union
    intersection, first_area, second_area = _box_overlap(first["bbox"], second["bbox"])
    union = first_area + second_area - intersection
    return union > 0 and intersection >= 0.75 * union


def _deduplicate_ramps(ramps, measured_ids=()):
    # Prefer a ramp with a usable mask. Among duplicates with equivalent mask
    # availability, keep the box with the higher detection confidence.
    ranked = sorted(
        ramps, key=lambda ramp: (id(ramp) in measured_ids, "mask" in ramp, ramp["confidence"]),
        reverse=True,
    )
    kept = []
    for ramp in ranked:
        if not any(_same_ramp(ramp, other) for other in kept):
            kept.append(ramp)
    kept_ids = {id(ramp) for ramp in kept}
    return [ramp for ramp in ramps if id(ramp) in kept_ids]


def _draw_boxes(preview, detections):
    draw = ImageDraw.Draw(preview)
    for obj in detections:
        x0, y0, x1, y1 = obj["bbox"]
        color = "blue" if _label(obj) in RAMP_LABELS else "crimson"
        draw.rectangle((x0, y0, x1, y1), outline=color, width=3)
        label = f"{obj['class_name']} {obj['confidence']:.2f}"
        origin = (x0, max(0, y0 - 17))
        draw.rectangle(draw.textbbox(origin, label), fill=color)
        draw.text(origin, label, fill="white")


# def _matching_ramp(objects, image_size, bbox):
#     width, height = image_size
#     left, top = max(0, floor(bbox[0])), max(0, floor(bbox[1]))
#     right, bottom = min(width, ceil(bbox[2])), min(height, ceil(bbox[3]))
#     if right <= left or bottom <= top:
#         return None

#     best, best_overlap = None, 0
#     for obj in objects:
#         mask = obj.get("mask")
#         if _label(obj) not in RAMP_LABELS:
#             continue
#         if mask is None or mask.shape != (height, width):
#             continue
#         overlap = np.count_nonzero(mask[top:bottom, left:right])
#         if overlap >= max(60, 0.5 * np.count_nonzero(mask)) and overlap > best_overlap:
#             best, best_overlap = obj, overlap
#     return best

def _matching_ramp(objects, image_size, bbox, *, stage):
    width, height = image_size
    left, top = max(0, floor(bbox[0])), max(0, floor(bbox[1]))
    right, bottom = min(width, ceil(bbox[2])), min(height, ceil(bbox[3]))
    prefix = f"[경사면 매칭 · {stage}]"

    if right <= left or bottom <= top:
        print(f"{prefix} 잘못된 탐지 박스 {bbox}")
        return None
    detected_labels = ", ".join(
        f"{obj['class_name']} ({obj['confidence']:.1%})"
        for obj in objects
    )
    print(f"{prefix} 검출 클래스={detected_labels or '없음'}")
    candidates = [obj for obj in objects if _label(obj) in RAMP_LABELS]
    print(f"{prefix} 탐지 박스={bbox} | 전체 검출={len(objects)} | 경사로 후보={len(candidates)}")

    best, best_overlap = None, 0
    for index, obj in enumerate(candidates, 1):
        mask = obj.get("mask")
        confidence = obj["confidence"]
        if mask is None or mask.shape != (height, width):
            shape = None if mask is None else mask.shape
            print(f"{prefix} 후보 {index} | 신뢰도={confidence:.1%} | 마스크 없음 또는 크기 불일치 {shape}")
            continue

        area = np.count_nonzero(mask)
        overlap = np.count_nonzero(mask[top:bottom, left:right])
        required = max(60, 0.5 * area)
        ratio = overlap / area if area else 0.0
        passes = overlap >= required
        print(
            f"{prefix} 후보 {index} | 신뢰도={confidence:.1%} | "
            f"박스 안 마스크={overlap}/{area}픽셀 ({ratio:.1%}) | "
            f"필요={required:g}픽셀 | {'통과' if passes else '겹침 부족'}"
        )
        if passes and overlap > best_overlap:
            best, best_overlap = obj, overlap

    if best is None:
        print(f"{prefix} 최종 매칭 없음")
    else:
        print(f"{prefix} 선택 마스크 박스={best['bbox']} | 겹침={best_overlap}픽셀")
    return best


def _ramp_mask_in_box(image, bbox, model):
    left, top = max(0, floor(bbox[0])), max(0, floor(bbox[1]))
    right, bottom = min(image.width, ceil(bbox[2])), min(image.height, ceil(bbox[3]))
    width, height = right - left, bottom - top
    if min(width, height) < 12:
        return None

    pad_x, pad_y = ceil(width * 0.15), ceil(height * 0.15)

    x0, y0 = max(0, left - pad_x), max(0, top - pad_y)
    x1, y1 = min(image.width, right + pad_x), min(image.height, bottom + pad_y)
    crop = image.crop((x0, y0, x1, y1))
    objects, _ = detect_ramp_with_image(crop, model=model)
    # match = _matching_ramp(objects, crop.size, (left - x0, top - y0, right - x0, bottom - y0))
    match = _matching_ramp(
        objects,
        crop.size,
        (left - x0, top - y0, right - x0, bottom - y0),
        stage="잘라낸 영역",
    )    
    if match is None:
        return None

    full_mask = np.zeros((image.height, image.width), dtype=bool)
    full_mask[y0:y1, x0:x1] = match["mask"]
    a, b, c, d = match["bbox"]
    return full_mask, [a + x0, b + y0, c + x0, d + y0]


# def _segment_ramp(image, bbox, model, full_frame_results):
#     # match = _matching_ramp(full_frame_results, image.size, bbox)
#     match = _matching_ramp(full_frame_results, image.size, bbox, stage="원본")
#     if match is not None:
#         return match["mask"], match["bbox"]
#     return _ramp_mask_in_box(image, bbox, model)


def _segment_ramp(image, bbox, model, full_frame_results):
    match = _matching_ramp(
        full_frame_results, image.size, bbox, stage="원본"
    )
    if match is not None:
        return match["mask"], match["bbox"]

    cropped_match = _ramp_mask_in_box(image, bbox, model)
    if cropped_match is not None:
        return cropped_match

    retry_conf = 0.10
    if not isinstance(model, RampSegmentation) or model.confidence <= retry_conf:
        return None

    print(f"[경사면 재시도] 신뢰도 기준 {model.confidence:.0%} → {retry_conf:.0%}")
    retry_model = RampSegmentation(model.model, retry_conf)
    retry_results, _ = detect_ramp_with_image(image, model=retry_model)

    match = _matching_ramp(
        retry_results, image.size, bbox, stage="원본 · 10% 재시도"
    )
    if match is not None:
        return match["mask"], match["bbox"]

    return _ramp_mask_in_box(image, bbox, retry_model)


def _ground_detections(image, model):
    objects, _ = detect_ramp_with_image(image, model=model)
    return [obj for obj in objects if _label(obj) in GROUND_LABELS]

def _ground_mask_from_box_bottom(image, candidate):
    ramp_mask = candidate["mask"]
    width, height = image.size
    left, top, right, bottom = candidate["bbox"]
    box_width = right - left
    box_height = bottom - top

    x0 = max(0, ceil(left + 0.20 * box_width))
    x1 = min(width, floor(right - 0.20 * box_width))
    search_top = max(0, floor(top + 0.40 * box_height))
    if x1 - x0 < 12 or search_top >= height:
        return []

    ramp_band = ramp_mask[search_top:, x0:x1]
    edge_rows = height - 1 - ramp_band[::-1].argmax(axis=0)
    visible = (
        ramp_band.any(axis=0)
        & (np.abs(edge_rows - bottom) <= max(12, 0.20 * box_height))
        & (edge_rows + 9 < height)
    )
    if visible.mean() < 0.50:
        return []

    offsets = np.arange(height)[:, None] - edge_rows
    strip_height = max(12, round(0.18 * box_height))
    strip = visible & (offsets >= 2) & (offsets <= strip_height)
    strip &= ~ramp_mask[:, x0:x1]
    if np.count_nonzero(strip) < 60:
        return []

    ground_mask = np.zeros((height, width), dtype=bool)
    ground_mask[:, x0:x1] = strip
    return [ground_mask]
def _ground_masks_below_ramp(image, candidate, model):
    """Retry ground segmentation near the visible lower edge of a ramp."""
    ramp = candidate["mask"]
    image_width, image_height = image.size
    left, top, right, bottom = candidate["bbox"]
    box_width, box_height = right - left, bottom - top
    x0 = max(0, ceil(left + 0.20 * box_width))
    x1 = min(image_width, floor(right - 0.20 * box_width))
    search_top = max(0, floor(top + 0.40 * box_height))
    if x1 - x0 < 12 or search_top >= image_height:
        return []

    # Use the detector's lower central area to find a supported ramp boundary.
    lower_ramp = ramp[search_top:, x0:x1]
    has_ramp = lower_ramp.any(axis=0)
    edge_rows = image_height - 1 - lower_ramp[::-1].argmax(axis=0)
    margin = max(6, round(0.04 * box_height))
    visible = (
        has_ramp
        & (edge_rows <= image_height - 1 - margin)
        & (np.abs(edge_rows - bottom) <= max(12, 0.25 * box_height))
    )
    if visible.mean() < 0.50:
        return []

    depth_band = max(16, round(0.18 * box_height))
    crop_top = max(0, int(edge_rows[visible].min()) - margin)
    crop_bottom = min(image_height, int(edge_rows[visible].max()) + depth_band + 1)
    rows = np.arange(crop_top, crop_bottom)[:, None]
    below_edge = rows - edge_rows
    search_area = visible & (below_edge >= 2) & (below_edge <= depth_band)
    search_area &= ~ramp[crop_top:crop_bottom, x0:x1]

    crop = image.crop((x0, crop_top, x1, crop_bottom))
    masks = []
    for ground in _ground_detections(crop, model):
        mask = ground.get("mask")
        if mask is None or mask.shape != search_area.shape:
            continue
        local_mask = mask & search_area
        if np.count_nonzero(local_mask) < 60:
            continue
        full_mask = np.zeros_like(ramp, dtype=bool)
        full_mask[crop_top:crop_bottom, x0:x1] = local_mask
        masks.append(full_mask)
    return masks


def _detect_then_segment(image, detector, ramp_model, ground_model, *, draw_masks=True):
    if getattr(detector, "task", None) != "detect":
        raise ValueError("첫 번째 경로에 경사로·계단 Detection 모델을 입력해 주세요.")
    if any(getattr(model, "task", None) != "segment" for model in (ramp_model, ground_model)):
        raise ValueError("경사로 분할과 기준 바닥에는 각각 Segmentation 모델을 입력해 주세요.")

    detections, preview = detect_ramp_with_image(image, model=detector)
    obstacles = [obj for obj in detections if _label(obj) in OBSTACLE_LABELS]
    ramps = [obj for obj in detections if _label(obj) in RAMP_LABELS]
    full_frame_results = None
    for ramp in ramps:
        if any(_boxes_conflict(ramp["bbox"], obstacle["bbox"]) for obstacle in obstacles):
            ramp["mask_error"] = "경사로 후보가 계단 또는 장애물 탐지 영역과 크게 겹칩니다."
            continue
        if full_frame_results is None:
            full_frame_results, _ = detect_ramp_with_image(image, model=ramp_model)
        matched = _segment_ramp(image, ramp["bbox"], ramp_model, full_frame_results)
        if matched is None:
            ramp["mask_error"] = "원본과 탐지 박스 주변에서 경사면 마스크를 얻지 못했습니다."
        else:
            ramp["mask"], ramp["angle_bbox"] = matched

    filtered_ramps = _deduplicate_ramps(ramps)
    duplicates_removed = len(filtered_ramps) != len(ramps)
    if duplicates_removed:
        kept_ids = {id(ramp) for ramp in filtered_ramps}
        detections = [
            obj for obj in detections if _label(obj) not in RAMP_LABELS or id(obj) in kept_ids
        ]
        preview = image.copy()
    if any("mask" in ramp for ramp in filtered_ramps):
        grounds = _ground_detections(image, ground_model)
        detections.extend(grounds)
        if draw_masks:
            _draw_masks(preview, grounds + filtered_ramps)
    if duplicates_removed:
        _draw_boxes(preview, [obj for obj in detections if _label(obj) not in GROUND_LABELS])
    return detections, preview


def analyze_image(
    image, model, fov=60.0, slope_limit=None, *, ground_model=None, ramp_segment_model=None,
    spread_samples=False, fallback_ramp_segment_model=None,
):
    image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((1024, 1024))
    retried = False
    hybrid = ramp_segment_model is not None
    fallback = fallback_ramp_segment_model
    if fallback is not None and (not hybrid or getattr(fallback, "task", None) != "segment"):
        raise ValueError("보조 경사로 분할에는 기본 경사로 분할 모델과 Segmentation 가중치가 필요합니다.")
    if hybrid:
        detections, preview = _detect_then_segment(
            image, model, ramp_segment_model, ground_model, draw_masks=fallback is None,
        )
    elif ground_model is None:
        detections, preview = detect_ramp_with_image(image, model=model)
    else:
        detections, preview, retried = _dual_segmentation(image, model, ground_model)
    ramps = [obj for obj in detections if _label(obj) in RAMP_LABELS]
    obstacle_detected = any(_label(obj) in OBSTACLE_LABELS for obj in detections)
    outcomes = {}
    segmented = hybrid or getattr(model, "task", None) == "segment"
    ground_masks = [
        obj["mask"] for obj in detections if _label(obj) in GROUND_LABELS and "mask" in obj
    ]
    foreground = [
        obj for obj in detections if _label(obj) not in GROUND_LABELS and "mask" in obj
    ]
    depth = None

    def measure(candidate, original):
        nonlocal depth
        reference_masks = ground_masks
        if hybrid:
            if "mask_error" in candidate:
                raise AngleUnavailable(candidate["mask_error"])
            if not reference_masks:
                reference_masks = _ground_masks_below_ramp(image, candidate, ground_model)

                if not reference_masks:
                    reference_masks = _ground_mask_from_box_bottom(image, candidate)

                if not reference_masks:
                    raise AngleUnavailable(
                        "경사로 탐지 박스 아래에서 기준 바닥 후보를 확보하지 못했습니다."
                    )
        if depth is None:
            depth = estimate_depth(image)
            if depth.shape != (image.height, image.width):
                raise ValueError("깊이 결과의 크기가 분석 사진과 일치하지 않습니다.")
        if segmented:
            excluded_masks = [
                obj["mask"] for obj in foreground
                if obj is not original and (
                    candidate is original or _label(obj) not in RAMP_LABELS or not _same_ramp(candidate, obj)
                )
            ]
            return estimate_segmented_angle(
                depth, candidate.get("mask"), reference_masks, excluded_masks, fov,
                image=image, bbox=candidate.get("angle_bbox", candidate["bbox"]),
                spread_samples=spread_samples,
            )
        other_boxes = [obj["bbox"] for obj in detections if obj is not original]
        return estimate_ramp_angle(depth, candidate["bbox"], other_boxes, fov, image=image)

    for ramp in ramps:
        try:
            outcomes[id(ramp)] = (measure(ramp, ramp), None, "primary")
        except AngleUnavailable as error:
            outcomes[id(ramp)] = (None, str(error), None)

    if fallback is not None:
        ground_checked = any("mask" in ramp for ramp in ramps)
        fallback_results = None
        obstacles = [obj for obj in detections if _label(obj) in OBSTACLE_LABELS]
        for ramp in ramps:
            result, reason, _ = outcomes[id(ramp)]
            if result is not None or any(_boxes_conflict(ramp["bbox"], obj["bbox"]) for obj in obstacles):
                continue
            if ground_checked and not ground_masks:
                break
            if fallback_results is None:
                fallback_results, _ = detect_ramp_with_image(image, model=fallback)
            matched = _segment_ramp(image, ramp["bbox"], fallback, fallback_results)
            if matched is None:
                outcomes[id(ramp)] = (None, f"기본 · {reason} / 보조 · 경사면 마스크를 얻지 못했습니다.", None)
                continue
            mask, angle_bbox = matched
            candidate = {**ramp, "mask": mask, "angle_bbox": angle_bbox}
            candidate.pop("mask_error", None)
            if not ground_checked:
                ground_checked = True
                grounds = _ground_detections(image, ground_model)
                detections.extend(grounds)
                ground_masks.extend(obj["mask"] for obj in grounds if "mask" in obj)
            try:
                result = measure(candidate, ramp)
            except AngleUnavailable as error:
                outcomes[id(ramp)] = (None, f"기본 · {reason} / 보조 · {error}", None)
                continue
            ramp.pop("mask_error", None)
            ramp.update(candidate)
            if not any(obj is ramp for obj in foreground):
                foreground.append(ramp)
            outcomes[id(ramp)] = (result, None, "fallback")

        measured_ids = {key for key, (result, _, _) in outcomes.items() if result is not None}
        ramps = _deduplicate_ramps(ramps, measured_ids)
        kept_ids = {id(ramp) for ramp in ramps}
        detections = [obj for obj in detections if _label(obj) not in RAMP_LABELS or id(obj) in kept_ids]
        preview = image.copy()
        _draw_masks(preview, [obj for obj in detections if _label(obj) in GROUND_LABELS] + ramps)
        _draw_boxes(preview, [obj for obj in detections if _label(obj) not in GROUND_LABELS])

    measurements = []
    draw = ImageDraw.Draw(preview)
    for ramp in ramps:
        result, reason, source = outcomes[id(ramp)]
        if result is None:
            measurement = {"angle": None, "reason": reason}
            measurements.append(measurement)
            if hybrid and "mask" in ramp and "mask_error" not in ramp:
                from ramp_angle.reference import estimate_box_reference

                try:
                    if depth is None:
                        depth = estimate_depth(image)
                    obstacle_boxes = [
                        obj["bbox"] for obj in detections if _label(obj) in OBSTACLE_LABELS
                    ]
                    reference, ramp_points, ground_points = estimate_box_reference(
                        depth, ramp["bbox"], ramp["mask"], obstacle_boxes, fov,
                    )
                except AngleUnavailable as error:
                    measurement["reason"] += f" / 박스 기준 참고 추정 실패 · {error}"
                else:
                    measurement["reference_angle"] = reference
                    for pixels, color in ((ramp_points, "cyan"), (ground_points, "orange")):
                        for x, y in pixels.tolist():
                            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=color)
            continue
        angle, ramp_points, ground_points = result
        measurement = {"angle": angle, "reason": None}
        if fallback is not None:
            measurement["ramp_model"] = source
        measurements.append(measurement)
        for pixels, color in ((ramp_points, "cyan"), (ground_points, "orange")):
            for x, y in pixels.tolist():
                draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=color)

    angles = [item["angle"] for item in measurements if item["angle"] is not None]
    if obstacle_detected:
        status, reason = "장애물 확인 필요", "계단 또는 장애물 후보가 탐지됐습니다. 경사로와 같은 통행 경로에 있는지 확인해 주세요."
    elif not ramps:
        status = "확인 필요"
        reason = (
            "사진 전체와 아래쪽 영역을 모두 검사했지만 경사로가 탐지되지 않았습니다."
            if retried else "경사로가 탐지되지 않았습니다."
        )
    elif len(angles) < len(ramps):
        status, reason = "확인 필요", "일부 또는 전체 경사로의 각도를 추정할 수 없습니다."
    elif any(ramp.get("from_crop") for ramp in ramps):
        status, reason = "확인 필요", "사진 아래쪽을 재검사해 찾은 경사로 후보입니다. 표본 위치와 추정 각도를 확인해 주세요."
    elif slope_limit is None:
        status, reason = "확인 필요", "경사각을 추정했습니다. 프로젝트 경사 기준을 입력하면 추정값과 비교할 수 있습니다."
    elif max(angles) > slope_limit and not isclose(max(angles), slope_limit, abs_tol=1e-8):
        status, reason = "경사 기준 초과", "입력한 경사 기준을 넘는 경사로 후보가 있습니다."
    else:
        status, reason = "경사 기준 이내", "추정한 경사각이 입력한 기준 이내입니다. 통행 조건은 현장에서 확인해 주세요."

    return {
        "status": status,
        "reason": reason,
        "detections": [{k: v for k, v in obj.items() if k != "mask"} for obj in detections],
        "ramps": measurements,
        "preview": preview,
    }
