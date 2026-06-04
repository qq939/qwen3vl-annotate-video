#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Qwen3-VL 版本的核心工具函数。

从原 annotate_video 复制/精简：put_chinese_text / calculate_bbox_iou /
calculate_mask_iou / merge_masks_in_frame / TrackManager。
本文件不依赖 ultralytics。
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont

    _HAS_PIL = True
except Exception:
    _HAS_PIL = False


# ===================== 文本绘制 =====================
def _pick_chinese_font(font_size: int):
    if not _HAS_PIL:
        return ImageFont.load_default()
    candidates = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for c in candidates:
        if Path(c).exists():
            try:
                return ImageFont.truetype(c, font_size)
            except Exception:
                continue
    return ImageFont.load_default()


def put_chinese_text(img: np.ndarray, text: str, position, font_size: int = 18, color=(255, 255, 255)):
    if not _HAS_PIL:
        cv2.putText(img, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        return img
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    draw.text(position, text, font=_pick_chinese_font(font_size), fill=color)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


# ===================== IOU =====================
def calculate_bbox_iou(b1, b2):
    x1_1, y1_1, w1, h1 = b1
    x1_2, y1_2, w2, h2 = b2
    x2_1, y2_1 = x1_1 + w1, y1_1 + h1
    x2_2, y2_2 = x1_2 + w2, y1_2 + h2
    xi1, yi1 = max(x1_1, x1_2), max(y1_1, y1_2)
    xi2, yi2 = min(x2_1, x2_2), min(y2_1, y2_2)
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    union = w1 * h1 + w2 * h2 - inter
    return inter / union if union > 0 else 0.0


def calculate_mask_iou(m1, m2):
    inter = np.logical_and(m1, m2).sum()
    union = np.logical_or(m1, m2).sum()
    return float(inter) / float(union) if union > 0 else 0.0


def merge_masks_in_frame(masks, bboxes, merge_iou_threshold):
    """同帧内 IoU>阈值 的 mask 合并。Qwen3-VL 版我们直接把 bbox 当退化 mask 用。"""
    if len(masks) <= 1 or merge_iou_threshold <= 0:
        return masks, bboxes
    n = len(masks)
    merged = [False] * n
    out_m, out_b = [], []
    for i in range(n):
        if merged[i]:
            continue
        cur_mask = masks[i].copy()
        cur_bbox = list(bboxes[i])
        merged[i] = True
        for j in range(i + 1, n):
            if merged[j]:
                continue
            iou = calculate_mask_iou(masks[i], masks[j])
            if iou >= merge_iou_threshold:
                cur_mask = np.logical_or(cur_mask, masks[j]).astype(np.uint8)
                b1, b2 = bboxes[i], bboxes[j]
                x1, y1 = min(b1[0], b2[0]), min(b1[1], b2[1])
                x2, y2 = max(b1[0] + b1[2], b2[0] + b2[2]), max(b1[1] + b1[3], b2[1] + b2[3])
                cur_bbox = [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]
                merged[j] = True
        out_m.append(cur_mask)
        out_b.append(cur_bbox)
    return out_m, out_b


# ===================== TrackManager =====================
class TrackManager:
    """跨帧关联。Qwen3-VL 没有 SAM3 那种时序跟踪，我们用 bbox-IoU 做最简单的关联。"""

    def __init__(self, iou_threshold: float = 0.3):
        self.iou_threshold = iou_threshold
        self.next_track_id = 0
        self.tracked: dict = {}  # tid -> {'bbox': [x,y,w,h], 'last_seen': int, 'category': str}

    def update(self, bboxes: List[List[float]], categories: Optional[List[str]] = None,
               frame_idx: int = 0) -> List[int]:
        if not bboxes:
            return []
        if categories is None:
            categories = ["object"] * len(bboxes)

        track_ids: List[int] = []
        if not self.tracked:
            for b, c in zip(bboxes, categories):
                tid = self.next_track_id
                self.next_track_id += 1
                self.tracked[tid] = {"bbox": list(b), "last_seen": frame_idx, "category": c}
                track_ids.append(tid)
            return track_ids

        for b, c in zip(bboxes, categories):
            best_iou, best_tid = 0.0, None
            for tid, obj in self.tracked.items():
                iou = calculate_bbox_iou(b, obj["bbox"])
                # 同一类更倾向延续 track
                if obj["category"] == c:
                    iou = iou * 1.1
                if iou > best_iou:
                    best_iou, best_tid = iou, tid

            if best_tid is not None and best_iou >= self.iou_threshold:
                self.tracked[best_tid] = {"bbox": list(b), "last_seen": frame_idx, "category": c}
                track_ids.append(best_tid)
            else:
                tid = self.next_track_id
                self.next_track_id += 1
                self.tracked[tid] = {"bbox": list(b), "last_seen": frame_idx, "category": c}
                track_ids.append(tid)

        # 丢掉太久没出现的
        for tid in list(self.tracked.keys()):
            if self.tracked[tid]["last_seen"] < frame_idx - 60:
                del self.tracked[tid]
        return track_ids


# ===================== bbox → 全图 0/1 mask 工具 =====================
def bbox_to_full_mask(bbox_xywh: List[float], h: int, w: int) -> np.ndarray:
    """把 [x,y,w,h] 转成 h×w 的二值 mask（bbox 内部为 1）。"""
    mask = np.zeros((h, w), dtype=np.uint8)
    x, y, bw, bh = bbox_xywh
    x1, y1 = max(0, int(round(x))), max(0, int(round(y)))
    x2, y2 = min(w, int(round(x + bw))), min(h, int(round(y + bh)))
    if x2 > x1 and y2 > y1:
        mask[y1:y2, x1:x2] = 1
    return mask
