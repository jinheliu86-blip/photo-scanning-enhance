import os
import cv2
import numpy as np

from utils.io import save_image


def draw_candidate_quads(image, candidate_quads, scale: float = 1.0):
    """
    在原图上画出所有候选四边形。
    蓝色：候选四边形
    """
    vis = image.copy()

    for area, quad in candidate_quads:
        quad_draw = quad.copy()

        if scale != 1.0:
            quad_draw = quad_draw / scale

        pts = quad_draw.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(vis, [pts], True, (255, 0, 0), 2)

    return vis


def draw_selected_quad(image, selected_quad):
    """
    在原图上画出最终选中的四边形。
    绿色：最终选中四边形
    """
    vis = image.copy()

    if selected_quad is not None:
        pts = selected_quad.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(vis, [pts], True, (0, 255, 0), 3)

    return vis


def draw_all_debug(image, candidate_quads, selected_quad=None, scale: float = 1.0):
    """
    在同一张图上同时画出候选四边形和最终选四边形。
    蓝色：候选
    绿色：最终
    """
    vis = image.copy()

    for area, quad in candidate_quads:
        quad_draw = quad.copy()

        if scale != 1.0:
            quad_draw = quad_draw / scale

        pts = quad_draw.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(vis, [pts], True, (255, 0, 0), 2)

    if selected_quad is not None:
        pts = selected_quad.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(vis, [pts], True, (0, 255, 0), 3)

    return vis


def save_debug_images(output_dir, base_name, ext, image, candidate_quads, selected_quad=None, scale: float = 1.0):
    """
    保存调试图：
    1. 候选四边形图
    2. 最终选中图
    3. 全部叠加图
    """
    os.makedirs(output_dir, exist_ok=True)

    candidate_vis = draw_candidate_quads(image, candidate_quads, scale)
    selected_vis = draw_selected_quad(image, selected_quad)
    all_vis = draw_all_debug(image, candidate_quads, selected_quad, scale)

    candidate_path = os.path.join(output_dir, f"{base_name}_debug_candidates{ext}")
    selected_path = os.path.join(output_dir, f"{base_name}_debug_selected{ext}")
    all_path = os.path.join(output_dir, f"{base_name}_debug_all{ext}")

    save_image(candidate_path, candidate_vis)
    save_image(selected_path, selected_vis)
    save_image(all_path, all_vis)

    return {
        "candidate_path": candidate_path,
        "selected_path": selected_path,
        "all_path": all_path
    }