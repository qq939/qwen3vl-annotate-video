#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Qwen3-VL 版 app_utils。

接口签名和原 repo 保持一致（这是 web_app.py 与前端 UI 0 改动的关键）。
"""

from __future__ import annotations

import json
import os
import shutil
import traceback
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

# ===================== 路径常量 =====================
TEMP_DATA_DIR = Path("temp_data")
TEMP_DATA_MID_DIR = Path("temp_data_mid")
TEMP_DATA_POST_DIR = Path("temp_data_post")

# ===================== 颜色 =====================
PALETTE_COLORS = [
    (0, 0, 255), (0, 165, 255), (0, 255, 255), (0, 255, 0),
    (255, 255, 0), (255, 0, 0), (128, 0, 128),
]
BOX_COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255),
    (255, 255, 0), (255, 0, 255), (0, 255, 255),
]


# ===================== 工具 =====================
def emit_debug(log_func, msg):
    if log_func is None:
        return
    try:
        log_func(msg)
    except Exception:
        pass


def normalize_bboxes(bboxes, width=None, height=None):
    """兼容 [x1,y1,x2,y2] 和 [x,y,w,h] 两种输入，clamp 到图像内。"""
    out = []
    for b in bboxes or []:
        if not isinstance(b, (list, tuple)) or len(b) != 4:
            continue
        vals = [float(v) for v in b]
        x1, y1, x2, y2 = vals
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        if width is not None:
            x1 = max(0, min(width, x1))
            x2 = max(0, min(width, x2))
        if height is not None:
            y1 = max(0, min(height, y1))
            y2 = max(0, min(height, y2))
        if (x2 - x1) < 1 or (y2 - y1) < 1:
            continue
        out.append([x1, y1, x2 - x1, y2 - y1])
    return out


def encode_frame_jpeg(frame, quality: int = 85):
    if frame is None:
        return {"image": ""}
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return {"image": ""}
    import base64
    return {
        "image": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii"),
        "shape": list(frame.shape),
    }


def get_viewer_color_for_track_id(track_id: int):
    return PALETTE_COLORS[track_id % len(PALETTE_COLORS)]


def get_save_color_for_track_id(track_id: int, selected_color_index: int = 0):
    return PALETTE_COLORS[track_id % len(PALETTE_COLORS)]


# ===================== 渲染 =====================
def render_frame_with_annotations(frame, annotations, color_func=None, conf_threshold=0.0,
                                   alpha=0.5, deleted_track_ids=None):
    if color_func is None:
        color_func = get_viewer_color_for_track_id
    deleted_track_ids = set(deleted_track_ids or [])
    res = frame.copy()
    overlay = res.copy()
    for ann in annotations or []:
        if (ann.get("track_id", 0) in deleted_track_ids) or ann.get("deleted"):
            continue
        if ann.get("confidence", 1.0) < conf_threshold:
            continue
        bbox = ann.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x, y, bw, bh = [int(round(v)) for v in bbox]
        color = color_func(ann.get("track_id", 0))
        seg = ann.get("segmentation")
        if seg and seg[0] and len(seg[0]) >= 6:
            try:
                pts = np.array(seg[0], dtype=np.int32).reshape(-1, 2)
                cv2.fillPoly(overlay, [pts], color)
            except Exception:
                pass
        cv2.rectangle(overlay, (x, y), (x + bw, y + bh), color, 2)
    cv2.addWeighted(overlay, alpha, res, 1 - alpha, 0, res)
    return res


# ===================== 兼容原 web_app 里的 dummy 函数 =====================
def patch_sam3_video_semantic(*args, **kwargs):
    """Qwen3-VL 不需要 monkey-patch ultralytics，保留为 no-op。"""
    return None


def get_device():
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda", []
        if torch.backends.mps.is_available():
            return "mps", []
    except Exception:
        pass
    return "cpu", []


def get_sam_overrides(device: str = "auto", conf: float = 0.25, model_path: Optional[str] = None):
    """保持原签名；Qwen3-VL 不需要 overrides。"""
    dev, _ = get_device()
    return {}, dev


# ===================== track id 相关 =====================
def first_available_track_id(coco_data, base_start: int = 1000000):
    used = set()
    for ann in coco_data.get("annotations", []):
        tid = ann.get("track_id", 0)
        if tid and tid >= base_start:
            used.add(tid)
    nxt = base_start
    while nxt in used:
        nxt += 1
    return nxt


def apply_single_mapping_to_mid(from_id, to_id, temp_mid_dir: Optional[Path] = None):
    temp_mid_dir = temp_mid_dir or TEMP_DATA_MID_DIR
    return _apply_mapping_pair(from_id, to_id, temp_mid_dir)


def _apply_mapping_pair(from_id, to_id, base_dir: Path) -> int:
    af = base_dir / "annotations.json"
    if not af.exists():
        return 0
    with open(af) as f:
        coco = json.load(f)
    count = 0
    for ann in coco.get("annotations", []):
        if ann.get("track_id") == from_id:
            ann["track_id"] = to_id
            count += 1
    with open(af, "w") as f:
        json.dump(coco, f)
    ld = base_dir / "labels"
    if ld.exists():
        for lp in ld.glob("*.json"):
            with open(lp) as f:
                arr = json.load(f)
            changed = False
            for ann in arr:
                if ann.get("track_id") == from_id:
                    ann["track_id"] = to_id
                    changed = True
                    count += 1 if not changed else 0
            if changed:
                with open(lp, "w") as f:
                    json.dump(arr, f)
    return count


def apply_trace_id_mappings(mappings, temp_mid_dir: Optional[Path] = None):
    """mappings: List[(old_id, new_id)]"""
    temp_mid_dir = temp_mid_dir or TEMP_DATA_MID_DIR
    af = temp_mid_dir / "annotations.json"
    if not af.exists():
        return 0
    mp = {int(a): int(b) for a, b in mappings}
    with open(af) as f:
        coco = json.load(f)
    count = 0
    for ann in coco.get("annotations", []):
        if ann.get("track_id") in mp:
            ann["track_id"] = mp[ann["track_id"]]
            count += 1
    with open(af, "w") as f:
        json.dump(coco, f)
    ld = temp_mid_dir / "labels"
    if ld.exists():
        for lp in ld.glob("*.json"):
            with open(lp) as f:
                arr = json.load(f)
            changed = False
            for ann in arr:
                if ann.get("track_id") in mp:
                    ann["track_id"] = mp[ann["track_id"]]
                    count += 1
                    changed = True
            if changed:
                with open(lp, "w") as f:
                    json.dump(arr, f)
    return count


def revert_trace_id_mappings(temp_mid_dir: Optional[Path] = None):
    return 0


# ===================== 单帧 / 视频标注 =====================
def _bbox_to_pseudo_mask(bbox_xywh, h, w):
    mask = np.zeros((h, w), dtype=np.uint8)
    x, y, bw, bh = bbox_xywh
    x1, y1 = max(0, int(round(x))), max(0, int(round(y)))
    x2, y2 = min(w, int(round(x + bw))), min(h, int(round(y + bh)))
    if x2 > x1 and y2 > y1:
        mask[y1:y2, x1:x2] = 1
    return mask


def _mask_to_polygon(mask: np.ndarray) -> Optional[List[float]]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    if len(cnt) < 3:
        return None
    return cnt.squeeze().flatten().tolist()


def run_prompt_frame(frame_path, bboxes=None, find_list=None, overrides=None, first_id: int = 1000000):
    """前端在 viewer 上点一下 → 提示帧模式 → 这里用 Qwen3-VL 一次性给这些框赋类别 + 微调。"""
    from qwen3vl_engine import get_engine
    from annotate_video import merge_masks_in_frame

    frame = cv2.imread(str(frame_path))
    if frame is None:
        return [], first_id
    h, w = frame.shape[:2]
    bboxes = normalize_bboxes(bboxes, w, h)
    if not bboxes:
        return [], first_id
    # 转 xyxy 给模型
    bboxes_xyxy = [[b[0], b[1], b[0] + b[2], b[1] + b[3]] for b in bboxes]
    engine = get_engine()
    detected = engine.detect_first_id(frame, bboxes_xyxy)

    annotations = []
    cur_id = first_id
    for det in detected:
        x1, y1, x2, y2 = det.bbox_2d
        bbox = [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]
        mask = _bbox_to_pseudo_mask(bbox, h, w)
        poly = _mask_to_polygon(mask)
        if poly is None:
            continue
        annotations.append({
            "id": cur_id - first_id,
            "track_id": cur_id,
            "image_id": 0,
            "category_id": cur_id,
            "category": det.category,
            "bbox": bbox,
            "area": float(mask.sum()),
            "segmentation": [poly],
            "iscrowd": 0,
            "confidence": det.confidence,
        })
        cur_id += 1
    return annotations, cur_id


def run_video_annotate(src_video, bboxes, find_list, overrides, use_semantic,
                       iou=0.5, merge_iou=0.5, src_video_dir=None, temp_data_dir=None,
                       yield_func=None, log_func=None):
    """视频整体标注。Qwen3-VL 一帧一调。"""
    from qwen3vl_engine import get_engine
    from annotate_video import merge_masks_in_frame, TrackManager

    log = lambda msg: emit_debug(log_func, msg)
    temp_data_dir = temp_data_dir or TEMP_DATA_DIR
    if temp_data_dir.exists():
        shutil.rmtree(temp_data_dir)
    (temp_data_dir / "frames").mkdir(parents=True, exist_ok=True)
    (temp_data_dir / "labels").mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(src_video))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    bboxes = normalize_bboxes(bboxes, width, height)
    cats = [s.strip() for s in (find_list or []) if s and s.strip()] or None

    engine = get_engine()
    track_mgr = TrackManager(iou_threshold=max(0.05, iou * 0.6))  # bbox iou 比 mask 弱一点
    ann_id_counter = 0

    coco_data = {
        "info": {"fps": fps, "width": width, "height": height, "find": cats or []},
        "images": [], "annotations": [], "categories": [],
    }

    cap = cv2.VideoCapture(str(src_video))
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        cv2.imwrite(str(temp_data_dir / "frames" / f"frame_{frame_idx:06d}.jpg"), frame)
        coco_data["images"].append({
            "id": frame_idx, "file_name": f"frame_{frame_idx:06d}.jpg",
            "width": w, "height": h,
        })

        # 一帧一调模型
        try:
            if bboxes:
                # 把每个 prompt bbox 当成"种子区域" -> 让模型以这些区域为提示做类别化
                # 简化策略：先全帧检测，再用 prompt 中心点做区域限制
                detected = engine.detect(frame, categories=cats)
                # 过滤：bbox 必须和某个 prompt bbox 重叠
                keep = []
                for d in detected:
                    cx = (d.bbox_2d[0] + d.bbox_2d[2]) / 2
                    cy = (d.bbox_2d[1] + d.bbox_2d[3]) / 2
                    for pb in bboxes:
                        if pb[0] <= cx <= pb[0] + pb[2] and pb[1] <= cy <= pb[1] + pb[3]:
                            keep.append(d)
                            break
                detected = keep
            else:
                detected = engine.detect(frame, categories=cats)
        except Exception as e:
            log(f"[{frame_idx}] detect 异常: {e}")
            detected = []

        frame_anns = []
        if detected:
            curr_boxes = [[d.bbox_2d[0], d.bbox_2d[1],
                           d.bbox_2d[2] - d.bbox_2d[0],
                           d.bbox_2d[3] - d.bbox_2d[1]] for d in detected]
            curr_cats = [d.category for d in detected]
            curr_confs = [d.confidence for d in detected]
            curr_masks = [_bbox_to_pseudo_mask(b, h, w) for b in curr_boxes]
            curr_masks, curr_boxes = merge_masks_in_frame(curr_masks, curr_boxes, merge_iou)
            tids = track_mgr.update(curr_boxes, curr_cats, frame_idx)
            for i, (m, b) in enumerate(zip(curr_masks, curr_boxes)):
                poly = _mask_to_polygon(m)
                if poly is None:
                    continue
                conf = curr_confs[i] if i < len(curr_confs) else 1.0
                ann = {
                    "id": ann_id_counter,
                    "track_id": tids[i] if i < len(tids) else ann_id_counter,
                    "image_id": frame_idx,
                    "category_id": tids[i] if i < len(tids) else ann_id_counter,
                    "category": curr_cats[i] if i < len(curr_cats) else "object",
                    "bbox": [float(v) for v in b],
                    "area": float(m.sum()),
                    "segmentation": [poly],
                    "iscrowd": 0,
                    "confidence": float(conf),
                }
                coco_data["annotations"].append(ann)
                frame_anns.append(ann)
                ann_id_counter += 1

        with open(temp_data_dir / "labels" / f"frame_{frame_idx:06d}.json", "w") as f:
            json.dump(frame_anns, f)

        if yield_func:
            yield_func(frame_idx + 1, total,
                       f"帧 {frame_idx + 1}/{total}: {len(frame_anns)} 个目标")
        frame_idx += 1

    cap.release()
    with open(temp_data_dir / "annotations.json", "w") as f:
        json.dump(coco_data, f)
    log(f"视频标注完成: {frame_idx} 帧, {len(coco_data['annotations'])} 条标注")
    return coco_data, frame_idx


# ===================== 双向 =====================
def run_bidirectional_inject(prompt_idx, total_frames, bboxes, forward_enabled=True, backward_enabled=True,
                              iou_threshold=0.5, merge_iou_threshold=0.5, first_id=1000000,
                              temp_mid_dir=None, log_func=None):
    """用 Qwen3-VL 在 prompt 帧周围做半窗口式推理（前 N 帧 + 后 N 帧），其余帧留空。"""
    from qwen3vl_engine import get_engine
    from annotate_video import TrackManager

    log = lambda msg: emit_debug(log_func, msg)
    temp_mid_dir = temp_mid_dir or TEMP_DATA_MID_DIR
    frames_dir = temp_mid_dir / "frames"
    labels_dir = temp_mid_dir / "labels"
    af = temp_mid_dir / "annotations.json"
    if not frames_dir.exists():
        return False, "frames 目录不存在"
    if af.exists():
        with open(af) as f:
            coco = json.load(f)
    else:
        coco = {"info": {}, "images": [], "annotations": [], "categories": []}
    bboxes = normalize_bboxes(bboxes, None, None)

    engine = get_engine()
    track_mgr = TrackManager(iou_threshold=max(0.05, iou_threshold * 0.6))
    next_id = first_id

    # 取当前最大 ann id
    ann_id_counter = max((a.get("id", 0) for a in coco["annotations"]), default=0) + 1
    existing_tids = {a.get("track_id") for a in coco["annotations"]}

    def _do_frame(fi: int):
        nonlocal ann_id_counter, next_id
        fp = frames_dir / f"frame_{fi:06d}.jpg"
        if not fp.exists():
            return
        frame = cv2.imread(str(fp))
        if frame is None:
            return
        h, w = frame.shape[:2]
        try:
            if bboxes:
                xyxy = [[b[0], b[1], b[0] + b[2], b[1] + b[3]] for b in bboxes]
                # 仅在第一帧（prompt 帧）使用 "detect_first_id" 把这些框类别化
                if fi == prompt_idx:
                    detected = engine.detect_first_id(frame, xyxy)
                else:
                    detected = engine.detect(frame)
            else:
                detected = engine.detect(frame)
        except Exception as e:
            log(f"[bidir {fi}] detect 异常: {e}")
            detected = []

        if not detected:
            return

        boxes_xywh = [[d.bbox_2d[0], d.bbox_2d[1],
                       d.bbox_2d[2] - d.bbox_2d[0],
                       d.bbox_2d[3] - d.bbox_2d[1]] for d in detected]
        cats = [d.category for d in detected]
        masks = [_bbox_to_pseudo_mask(b, h, w) for b in boxes_xywh]

        tids = track_mgr.update(boxes_xywh, cats, fi)
        for i, (m, b) in enumerate(zip(masks, boxes_xywh)):
            poly = _mask_to_polygon(m)
            if poly is None:
                continue
            tid = tids[i] if i < len(tids) else next_id
            if tid not in existing_tids:
                next_id = max(next_id, tid + 1)
            existing_tids.add(tid)
            ann = {
                "id": ann_id_counter,
                "track_id": tid,
                "image_id": fi,
                "category_id": tid,
                "category": cats[i] if i < len(cats) else "object",
                "bbox": [float(v) for v in b],
                "area": float(m.sum()),
                "segmentation": [poly],
                "iscrowd": 0,
                "confidence": float(detected[i].confidence),
            }
            coco["annotations"].append(ann)
            ann_id_counter += 1
            lp = labels_dir / f"frame_{fi:06d}.json"
            arr = []
            if lp.exists():
                with open(lp) as f:
                    arr = json.load(f)
            arr.append(ann)
            with open(lp, "w") as f:
                json.dump(arr, f)

    # 计算窗口
    HALF_WIN = 60
    forward_range = range(prompt_idx, min(prompt_idx + HALF_WIN, total_frames)) if forward_enabled else []
    backward_range = range(max(0, prompt_idx - HALF_WIN), prompt_idx) if backward_enabled else []

    done = 0
    total_to_do = len(list(forward_range)) + len(list(backward_range))
    for fi in backward_range:
        _do_frame(fi)
        done += 1
    for fi in forward_range:
        if fi == prompt_idx and any(a.get("image_id") == fi for a in coco["annotations"]):
            continue  # prompt 帧已用 detect_first_id 处理
        _do_frame(fi)
        done += 1

    with open(af, "w") as f:
        json.dump(coco, f)
    return True, f"双向完成: 处理 {done} 帧, 新增 track_id 从 {first_id} 起"


# ===================== 文件操作 =====================
def save_frame_annotations(frame_idx, annotations, labels_dir, annotations_file):
    labels_dir.mkdir(parents=True, exist_ok=True)
    with open(labels_dir / f"frame_{frame_idx:06d}.json", "w") as f:
        json.dump(annotations, f)
    # 更新 annotations.json
    if annotations_file.exists():
        with open(annotations_file) as f:
            coco = json.load(f)
    else:
        coco = {"info": {}, "images": [], "annotations": [], "categories": []}
    coco["annotations"] = [
        a for a in coco.get("annotations", []) if a.get("image_id") != frame_idx
    ]
    coco["annotations"].extend(annotations)
    with open(annotations_file, "w") as f:
        json.dump(coco, f)


def load_frame_annotations(frame_idx, labels_dir):
    lp = labels_dir / f"frame_{frame_idx:06d}.json"
    if not lp.exists():
        return []
    with open(lp) as f:
        return json.load(f)


def copy_temp_data(src_dir, dst_dir, apply_mappings=None, log_func=None):
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    shutil.copytree(src_dir, dst_dir)
    return True


def find_annotations_containing_point(x, y, annotations, conf_threshold=0.5):
    out = []
    for ann in annotations or []:
        if ann.get("confidence", 1.0) < conf_threshold:
            continue
        seg = ann.get("segmentation")
        if not seg or not seg[0] or len(seg[0]) < 6:
            continue
        try:
            pts = np.array(seg[0], dtype=np.int32).reshape(-1, 2)
            if cv2.pointPolygonTest(pts, (float(x), float(y)), False) >= 0:
                out.append(ann)
        except Exception:
            continue
    return out


def mark_track_ids_deleted(track_ids, temp_data_dir=None):
    temp_data_dir = temp_data_dir or TEMP_DATA_MID_DIR
    track_ids = set(int(t) for t in track_ids)
    af = temp_data_dir / "annotations.json"
    if not af.exists():
        return 0
    with open(af) as f:
        coco = json.load(f)
    count = 0
    for ann in coco.get("annotations", []):
        if ann.get("track_id") in track_ids:
            ann["deleted"] = True
            count += 1
    with open(af, "w") as f:
        json.dump(coco, f)
    ld = temp_data_dir / "labels"
    if ld.exists():
        for lp in ld.glob("*.json"):
            with open(lp) as f:
                arr = json.load(f)
            chg = False
            for ann in arr:
                if ann.get("track_id") in track_ids:
                    ann["deleted"] = True
                    chg = True
                    count += 1
            if chg:
                with open(lp, "w") as f:
                    json.dump(arr, f)
    return count


def get_category_for_track_id(track_id, category_mappings=None):
    if not category_mappings:
        return "Detect"
    return category_mappings[track_id % len(category_mappings)]


def export_to_temp_data_post(cat_maps=None, del_track_id_list=None, temp_mid_dir=None,
                              conf_threshold: float = 0.0):
    temp_mid_dir = temp_mid_dir or TEMP_DATA_MID_DIR
    if not temp_mid_dir.exists():
        return False, "temp_data_mid 不存在"
    if TEMP_DATA_POST_DIR.exists():
        shutil.rmtree(TEMP_DATA_POST_DIR)
    shutil.copytree(temp_mid_dir, TEMP_DATA_POST_DIR)

    af = TEMP_DATA_POST_DIR / "annotations.json"
    if af.exists():
        with open(af) as f:
            coco = json.load(f)
        kept = []
        for ann in coco.get("annotations", []):
            if ann.get("deleted"):
                continue
            if ann.get("confidence", 1.0) < conf_threshold:
                continue
            if not cat_maps:
                ann["category"] = "Detect"
            else:
                ann["category"] = cat_maps[ann.get("track_id", 0) % len(cat_maps)]
            kept.append(ann)
        coco["annotations"] = kept
        with open(af, "w") as f:
            json.dump(coco, f)

    ld = TEMP_DATA_POST_DIR / "labels"
    if ld.exists():
        for lp in ld.glob("*.json"):
            with open(lp) as f:
                arr = json.load(f)
            for ann in arr:
                if not cat_maps:
                    ann["category"] = "Detect"
                else:
                    ann["category"] = cat_maps[ann.get("track_id", 0) % len(cat_maps)]
            with open(lp, "w") as f:
                json.dump(arr, f)
    return True, f"已导出到 {TEMP_DATA_POST_DIR}"


def extract_video_clip_from_frames(*args, **kwargs):
    return None


def process_clip_for_bidirectional(*args, **kwargs):
    return None, None


FINAL_DATA_DIR = Path("final_data")


def merge_copy_to_final_data(source_dir=None, final_dir: str | Path = "final_data",
                              val_ratio: float = 0.0, log_func=None):
    """把标注数据整理成"可直接喂下游训练"的格式。

    输出布局 (COCO 风格):
        final_data/
            images/                 # 所有帧 JPG 集中放（不分子目录，简洁）
            annotations.json        # COCO 汇总：含 images / annotations / categories
            train.json              # 若 val_ratio > 0，额外生成 train/val 切分
            val.json
            categories.txt          # 类别清单（每行一个类名）
            README.txt              # 简单说明

    参数:
        source_dir:  默认从 temp_data_post 拷；如果指定别的目录也行
        final_dir:   输出根目录
        val_ratio:   0.0~1.0；>0 时按"图像数"随机切 train/val
    """
    import random as _r

    log = lambda msg: emit_debug(log_func, msg)
    src = Path(source_dir) if source_dir else TEMP_DATA_POST_DIR
    final = Path(final_dir)
    if not src.exists():
        return False, f"源目录不存在: {src}"

    af = src / "annotations.json"
    if not af.exists():
        return False, f"{af} 不存在，请先完成导出"

    if final.exists():
        shutil.rmtree(final)
    (final / "images").mkdir(parents=True, exist_ok=True)

    with open(af) as f:
        coco = json.load(f)

    # 1) 复制所有帧到 images/，并把 file_name 改写为相对路径
    fd = src / "frames"
    for img in coco.get("images", []):
        src_fp = fd / img.get("file_name", f"frame_{img['id']:06d}.jpg")
        if not src_fp.exists():
            continue
        dst_fp = final / "images" / src_fp.name
        shutil.copy2(src_fp, dst_fp)
        img["file_name"] = f"images/{src_fp.name}"

    # 2) 汇总类别清单 (categories)，去重并按出现顺序给 category_id
    cat_list = []
    cat_seen = {}
    for ann in coco.get("annotations", []):
        if ann.get("deleted"):
            continue
        cat = ann.get("category", "object")
        if cat not in cat_seen:
            cat_seen[cat] = len(cat_list) + 1
            cat_list.append({"id": len(cat_list) + 1, "name": cat, "supercategory": "object"})
    coco["categories"] = cat_list

    # 把每条 ann 的 category 映射到新的 category_id
    for ann in coco.get("annotations", []):
        cat = ann.get("category", "object")
        if cat in cat_seen:
            ann["category_id"] = cat_seen[cat]
        # bbox 顺序保持 [x, y, w, h]，符合 COCO 标准
        # segmentation 已经在 labels 阶段就转成 polygon list，保持

    with open(final / "annotations.json", "w") as f:
        json.dump(coco, f, ensure_ascii=False, indent=2)

    with open(final / "categories.txt", "w") as f:
        for c in cat_list:
            f.write(f"{c['id']}\t{c['name']}\n")

    # 3) train/val 切分
    if 0 < val_ratio < 1:
        images = coco.get("images", [])
        _r.seed(42)
        idx = list(range(len(images)))
        _r.shuffle(idx)
        split = int(len(images) * (1 - val_ratio))
        train_ids = {images[i]["id"] for i in idx[:split]}
        val_ids = {images[i]["id"] for i in idx[split:]}

        def _slice(ids):
            return {
                "info": coco.get("info", {}),
                "licenses": coco.get("licenses", []),
                "images": [im for im in coco["images"] if im["id"] in ids],
                "annotations": [a for a in coco["annotations"] if a.get("image_id") in ids],
                "categories": coco["categories"],
            }

        with open(final / "train.json", "w") as f:
            json.dump(_slice(train_ids), f, ensure_ascii=False, indent=2)
        with open(final / "val.json", "w") as f:
            json.dump(_slice(val_ids), f, ensure_ascii=False, indent=2)
        log(f"[final_data] train={len(train_ids)} val={len(val_ids)}")

    # 4) 写个简单 README
    readme = (
        "final_data/\n"
        "  images/             所有抽帧的 JPG\n"
        "  annotations.json    COCO 风格汇总（含 images/annotations/categories）\n"
        "  categories.txt      类别清单\n"
        f"  images 数量: {len(coco.get('images', []))}\n"
        f"  annotations 数量: {len([a for a in coco.get('annotations', []) if not a.get('deleted')])}\n"
        f"  类别数量: {len(cat_list)}\n"
    )
    (final / "README.txt").write_text(readme, encoding="utf-8")

    log(f"[final_data] 已生成: {final} "
        f"({len(coco.get('images', []))} 图, "
        f"{len(coco.get('annotations', []))} 标注)")
    return True, f"已生成训练数据: {final}"


# 兼容 web_app.py 里 from app_utils import TEMP_DATA_DIR 这种用法
SRC_VIDEO_DIR = Path("1src")
DST_VIDEO_DIR = Path("1dst")
