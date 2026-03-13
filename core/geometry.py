import cv2
import numpy as np


def resize_for_detection(image, target_long_side: int = 1400):
    """Resize while preserving aspect ratio for more stable contour detection."""
    h, w = image.shape[:2]
    long_side = max(h, w)

    if long_side <= target_long_side:
        return image.copy(), 1.0

    scale = target_long_side / long_side
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    return rect


def _auto_canny(gray, sigma: float = 0.33):
    median = float(np.median(gray))
    lower = int(max(0, (1.0 - sigma) * median))
    upper = int(min(255, (1.0 + sigma) * median))
    if upper <= lower:
        upper = min(255, lower + 30)
    return cv2.Canny(gray, lower, upper)


def build_edge_map(image):
    """Build a stronger edge map by combining multiple edge cues."""
    resized, scale = resize_for_detection(image, target_long_side=1400)

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    edges_gray = _auto_canny(blurred)

    thresh = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        5,
    )
    edges_thresh = cv2.Canny(thresh, 40, 140)

    edged = cv2.bitwise_or(edges_gray, edges_thresh)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edged = cv2.morphologyEx(edged, cv2.MORPH_CLOSE, kernel, iterations=2)
    edged = cv2.dilate(edged, kernel, iterations=1)

    return resized, scale, edged


def _angle_score(quad):
    cosines = []

    for i in range(4):
        p = quad[i]
        prev_p = quad[(i - 1) % 4]
        next_p = quad[(i + 1) % 4]

        v1 = prev_p - p
        v2 = next_p - p

        denom = np.linalg.norm(v1) * np.linalg.norm(v2)
        if denom < 1e-6:
            cosines.append(1.0)
            continue

        cosine = abs(float(np.dot(v1, v2) / denom))
        cosines.append(cosine)

    return 1.0 - min(1.0, float(np.mean(cosines)))


def _score_quad(quad, image_shape):
    h, w = image_shape[:2]
    image_area = float(h * w)

    quad_area = float(cv2.contourArea(quad))
    if quad_area <= 0:
        return -1.0

    area_ratio = quad_area / image_area
    if area_ratio < 0.03:
        return -1.0

    angle_score = _angle_score(quad)

    center = np.mean(quad, axis=0)
    image_center = np.array([w / 2.0, h / 2.0], dtype=np.float32)
    max_dist = np.linalg.norm(image_center)
    dist = np.linalg.norm(center - image_center)
    center_score = 1.0 - min(1.0, dist / (max_dist + 1e-6))

    score = 0.65 * area_ratio + 0.25 * angle_score + 0.10 * center_score
    return float(score)


def _contour_to_quad(contour):
    perimeter = cv2.arcLength(contour, True)
    if perimeter <= 1e-6:
        return None

    for eps_ratio in (0.015, 0.02, 0.03, 0.04, 0.05):
        approx = cv2.approxPolyDP(contour, eps_ratio * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            quad = approx.reshape(4, 2).astype("float32")
            return order_points(quad)

    rect = cv2.minAreaRect(contour)
    box = cv2.boxPoints(rect).astype("float32")
    return order_points(box)


def _fallback_from_threshold(resized):
    """Fallback when edge-based contouring fails."""
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    image_area = float(h * w)

    best_quad = None
    best_area = 0.0

    threshold_modes = [
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    ]

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))

    for mode in threshold_modes:
        _, mask = cv2.threshold(gray, 0, 255, mode)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < image_area * 0.03:
                continue

            quad = _contour_to_quad(contour)
            if quad is None:
                continue

            quad_area = float(cv2.contourArea(quad))
            if quad_area > best_area:
                best_area = quad_area
                best_quad = quad

    return best_quad, best_area


def find_document_contour(image):
    """
    Return:
        document_pts: ordered 4 points in original image coordinates, or None.
        debug_info: intermediate data for visualization.
    """
    resized, scale, edged = build_edge_map(image)

    contours, _ = cv2.findContours(edged, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    image_area = float(resized.shape[0] * resized.shape[1])
    min_area = image_area * 0.02

    best_quad = None
    best_area = 0.0
    best_score = -1.0
    candidate_quads = []
    method = "edge"

    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area:
            continue

        quad = _contour_to_quad(contour)
        if quad is None:
            continue

        quad_area = float(cv2.contourArea(quad))
        if quad_area < image_area * 0.03:
            continue

        score = _score_quad(quad, resized.shape)
        if score < 0:
            continue

        candidate_quads.append((quad_area, quad.copy()))

        if score > best_score:
            best_score = score
            best_area = quad_area
            best_quad = quad.copy()

    if best_quad is None:
        fallback_quad, fallback_area = _fallback_from_threshold(resized)
        if fallback_quad is not None:
            method = "fallback"
            best_quad = fallback_quad
            best_area = fallback_area
            candidate_quads.append((fallback_area, fallback_quad.copy()))

    document_pts = None
    if best_quad is not None:
        quad_in_original = best_quad / scale if scale != 1.0 else best_quad
        document_pts = order_points(quad_in_original)

    debug_info = {
        "resized": resized,
        "edged": edged,
        "scale": scale,
        "candidate_quads": candidate_quads,
        "best_area": best_area,
        "method": method,
    }

    return document_pts, debug_info


def four_point_transform(image, pts):
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    max_width = max(1, int(round(max(width_a, width_b))))

    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_height = max(1, int(round(max(height_a, height_b))))

    dst = np.array(
        [
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1],
        ],
        dtype="float32",
    )

    matrix = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, matrix, (max_width, max_height))
    return warped


def detect_and_warp_document(image):
    """Detect document and apply perspective transform."""
    document_pts, debug_info = find_document_contour(image)

    if document_pts is None:
        raise ValueError("No document boundary detected.")

    warped = four_point_transform(image, document_pts)
    return warped, document_pts, debug_info
