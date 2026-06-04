#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Qwen3-VL 推理引擎封装。

负责把 Qwen3-VL 模型的 chat 接口封装成"给一帧，返回该帧中的所有目标 bbox+类别"。

输出统一格式（每帧）:
    [
        {"category": "person", "bbox_2d": [x1, y1, x2, y2], "confidence": 0.0-1.0},
        ...
    ]

支持两种调用方式：
- run_frame_objects(frame_bgr, categories=None)
    - categories: 可选，列表如 ["person", "car"]。如果给定了类别，按类别各自 prompt 模型。
    - 不给类别：用"通用目标检测"prompt，让模型自己发现并命名目标。
- 模型返回的 bbox 统一成像素坐标 [x1, y1, x2, y2]，已 clamp 到图像范围内。
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import cv2
import numpy as np

# 延迟加载 torch / transformers / qwen_vl_utils，避免没装就能 import 本文件
_torch = None
_transformers = None
_qwen_utils = None


def _ensure_deps():
    global _torch, _transformers, _qwen_utils
    if _torch is None:
        import torch as _t
        _torch = _t
    if _transformers is None:
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        _transformers = (AutoProcessor, Qwen3VLForConditionalGeneration)
    if _qwen_utils is None:
        try:
            from qwen_vl_utils import process_vision_info as _pv
            _qwen_utils = _pv
        except Exception:
            _qwen_utils = None
    return _torch, _transformers, _qwen_utils


@dataclass
class DetectedBox:
    category: str
    bbox_2d: List[float]  # [x1, y1, x2, y2] in pixel coords
    confidence: float = 1.0


def _pil_from_bgr(frame_bgr: np.ndarray):
    from PIL import Image
    return Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))


def _resize_max_side(img, max_side: int = 896):
    """把长边压到 max_side 之内，节省显存 & 加速。"""
    w, h = img.size
    if max(w, h) <= max_side:
        return img
    if w >= h:
        new_w = max_side
        new_h = int(h * max_side / w)
    else:
        new_h = max_side
        new_w = int(w * max_side / h)
    return img.resize((new_w, new_h), Image.BILINEAR)


# 一些工具 prompt
PROMPT_CATEGORIES = (
    "请你仔细观察这张图片，把其中每一个属于以下类别的目标用一个 2D 边框（bbox_2d）框出来。"
    "如果某个类别在图中不存在，就不要输出该类别。"
    "请严格按以下 JSON 数组格式输出，不要加任何额外说明、不要使用 markdown 代码块：\n"
    '[{{"category": "<类别>", "bbox_2d": [<x1>, <y1>, <x2>, <y2>], "confidence": <0-1>}}]\n'
    "类别列表：{categories}"
)

PROMPT_GENERIC = (
    "请你仔细观察这张图片，找出图中所有**有意义、可见、可区分**的目标（不要识别过小或无法辨认的细节）。"
    "请给每个目标起一个简短的中文或英文类别名（不要重复；同类目标归为一个 category）。"
    "请严格按以下 JSON 数组格式输出，不要加任何额外说明、不要使用 markdown 代码块：\n"
    '[{{"category": "<类别名>", "bbox_2d": [<x1>, <y1>, <x2>, <y2>], "confidence": <0-1>}}]'
)


def _extract_json(text: str) -> Optional[list]:
    """从模型回复里抠 JSON 数组。模型经常多说一句废话。"""
    if not text:
        return None
    # 1) 找首个 '[' 和最后一个 ']'
    start = text.find('[')
    end = text.rfind(']')
    if start == -1 or end == -1 or end <= start:
        return None
    snippet = text[start:end + 1]
    # 2) 尝试直接 parse
    try:
        return json.loads(snippet)
    except Exception:
        pass
    # 3) 尝试把裸数字数组 / 单引号等修一下
    cleaned = snippet.replace("\n", " ")
    cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)
    try:
        return json.loads(cleaned)
    except Exception:
        return None


class Qwen3VLEngine:
    """单例风格的 Qwen3-VL 引擎。"""

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "auto",
        max_side: int = 896,
        max_new_tokens: int = 1024,
        dtype: str = "auto",
    ):
        self.model_path = model_path or os.environ.get(
            "QWEN_MODEL_PATH", "Qwen/Qwen3-VL-7B-Instruct"
        )
        self.device_pref = device
        self.max_side = max_side
        self.max_new_tokens = max_new_tokens
        self.dtype = dtype
        self._model = None
        self._processor = None
        self._device = None

    # ----------------- 懒加载 -----------------
    def _load(self):
        if self._model is not None:
            return
        torch, (AutoProcessor, Qwen3VLForConditionalGeneration), _ = _ensure_deps()

        if self.device_pref == "auto":
            if torch.cuda.is_available():
                self._device = "cuda"
            elif torch.backends.mps.is_available():
                self._device = "mps"
            else:
                self._device = "cpu"
        else:
            self._device = self.device_pref

        if self.dtype == "auto":
            if self._device == "cuda":
                # bf16 优先，没有就 fp16
                dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                dt = torch.float32
        else:
            dt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}.get(
                self.dtype, torch.float16
            )

        self._processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
        # 优先使用 class 名字里带 3 的（如 Qwen3VLForConditionalGeneration）
        self._model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.model_path,
            torch_dtype=dt,
            device_map=self._device if self._device in ("cuda", "cpu") else None,
            trust_remote_code=True,
        )
        if self._device == "mps":
            self._model.to("mps")
        self._model.eval()

    # ----------------- 推理 -----------------
    def _chat(self, pil_image, prompt: str) -> str:
        self._load()
        torch, _, process_vision_info = _ensure_deps()
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        if process_vision_info is not None:
            image_inputs, video_inputs = process_vision_info(messages)
        else:
            image_inputs, video_inputs = [pil_image], None
        inputs = self._processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = {k: (v.to(self._device) if hasattr(v, "to") else v) for k, v in inputs.items()}

        with torch.inference_mode():
            generated_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                temperature=0.0,
            )
        # 去掉 prompt 部分
        prompt_len = inputs["input_ids"].shape[1]
        new_ids = generated_ids[:, prompt_len:]
        out_text = self._processor.batch_decode(
            new_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        return out_text

    def detect(
        self,
        frame_bgr: np.ndarray,
        categories: Optional[Sequence[str]] = None,
    ) -> List[DetectedBox]:
        h, w = frame_bgr.shape[:2]
        pil = _pil_from_bgr(frame_bgr)
        pil = _resize_max_side(pil, self.max_side)

        if categories:
            prompt = PROMPT_CATEGORIES.format(categories="、".join(categories))
        else:
            prompt = PROMPT_GENERIC

        last_err = None
        for attempt in range(2):
            try:
                text = self._chat(pil, prompt)
                data = _extract_json(text)
                if data is None:
                    raise ValueError(f"模型未返回合法 JSON: {text[:200]}")
                boxes: List[DetectedBox] = []
                for it in data:
                    cat = (it.get("category") or it.get("label") or "").strip()
                    bbox = it.get("bbox_2d") or it.get("bbox") or it.get("box")
                    if not cat or not bbox or len(bbox) != 4:
                        continue
                    try:
                        x1, y1, x2, y2 = [float(v) for v in bbox]
                    except Exception:
                        continue
                    # 模型在缩放后的图上输出，需要映射回原图
                    sx = w / pil.size[0]
                    sy = h / pil.size[1]
                    x1 = max(0.0, min(w, x1 * sx))
                    y1 = max(0.0, min(h, y1 * sy))
                    x2 = max(0.0, min(w, x2 * sx))
                    y2 = max(0.0, min(h, y2 * sy))
                    if x2 - x1 < 2 or y2 - y1 < 2:
                        continue
                    conf = float(it.get("confidence", 1.0) or 0.0)
                    boxes.append(DetectedBox(category=cat, bbox_2d=[x1, y1, x2, y2], confidence=conf))
                return boxes
            except Exception as e:
                last_err = e
                time.sleep(0.2)
        # 失败了就静默返回空数组（保留 trace）
        print(f"[Qwen3VLEngine] detect failed: {last_err}")
        return []

    def detect_first_id(
        self,
        frame_bgr: np.ndarray,
        bboxes_xyxy: Sequence[Sequence[float]],
    ) -> List[DetectedBox]:
        """单帧多目标框参考输入：给定若干 bbox，模型按这些 bbox 区域给出"细化 / 类别化"输出。

        用于 run_prompt_frame：当用户画了 N 个提示框，我们把这些框给模型，请它对每个框做
        类别命名 + bbox 微调。

        返回顺序与输入 bboxes 一一对应（按出现顺序补全）。
        """
        h, w = frame_bgr.shape[:2]
        if not bboxes_xyxy:
            return []
        pil = _pil_from_bgr(frame_bgr)
        pil = _resize_max_side(pil, self.max_side)
        sx = w / pil.size[0]
        sy = h / pil.size[1]

        # 把 bbox 缩放到 pil 坐标
        boxes_text = []
        for i, (x1, y1, x2, y2) in enumerate(bboxes_xyxy):
            x1p = float(x1) / sx
            y1p = float(y1) / sy
            x2p = float(x2) / sx
            y2p = float(y2) / sy
            boxes_text.append({"id": i, "bbox_2d": [x1p, y1p, x2p, y2p]})

        prompt = (
            "图中我手动标记了若干个 2D 区域。请依次对每个区域："
            "(1) 描述该区域内目标是什么（简短类别名），"
            "(2) 如果我的框有偏差，**重新给一个更精确的 2D 边框**（像素坐标）。"
            "请严格按 JSON 数组输出，按 id 升序，不要加额外说明、不要 markdown 代码块：\n"
            f"{json.dumps(boxes_text, ensure_ascii=False)}\n"
            "输出格式示例：\n"
            '[{"id": 0, "category": "person", "bbox_2d": [<x1>, <y1>, <x2>, <y2>], "confidence": 0.9}]'
        )
        try:
            text = self._chat(pil, prompt)
            data = _extract_json(text)
        except Exception as e:
            print(f"[Qwen3VLEngine] detect_first_id failed: {e}")
            data = None

        out: List[DetectedBox] = []
        if data:
            by_id = {int(it.get("id", -1)): it for it in data if "id" in it}
        else:
            by_id = {}
        for i, (x1, y1, x2, y2) in enumerate(bboxes_xyxy):
            it = by_id.get(i)
            if it is None:
                cat = "object"
                nx1, ny1, nx2, ny2 = x1, y1, x2, y2
                conf = 1.0
            else:
                cat = (it.get("category") or "object").strip() or "object"
                bb = it.get("bbox_2d") or [x1, y1, x2, y2]
                try:
                    nx1, ny1, nx2, ny2 = [float(v) for v in bb]
                except Exception:
                    nx1, ny1, nx2, ny2 = x1, y1, x2, y2
                # 映射回原图
                nx1 *= sx
                ny1 *= sy
                nx2 *= sx
                ny2 *= sy
                nx1 = max(0.0, min(w, nx1))
                ny1 = max(0.0, min(h, ny1))
                nx2 = max(0.0, min(w, nx2))
                ny2 = max(0.0, min(h, ny2))
                conf = float(it.get("confidence", 1.0) or 1.0)
            out.append(DetectedBox(category=cat, bbox_2d=[nx1, ny1, nx2, ny2], confidence=conf))
        return out


# ----------------- 单例 -----------------
_engine_singleton: Optional[Qwen3VLEngine] = None


def get_engine(model_path: Optional[str] = None) -> Qwen3VLEngine:
    global _engine_singleton
    if _engine_singleton is None:
        _engine_singleton = Qwen3VLEngine(model_path=model_path)
    return _engine_singleton
