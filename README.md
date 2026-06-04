# Qwen3-VL 视频 bbox 标注 WebUI

> 在 https://github.com/qq939/annotate_video 的 `web_app.py` 框架上，把后端检测模型从 SAM3 换成 **Qwen3-VL**（一个多模态大模型），输入是视频，输出是逐帧目标的 bbox + 类别。

UI、前端逻辑、SSE 进度、Trace ID 重映射、导出 COCO 视频、围栏管理、Debug 日志……**全部和原版一致**，代码里没有任何 front-end 改动。前端就是原版的 `templates/web_app.html`，直接拷过来用。

---

## 1. 架构

```
qwen3vl_annotate/
├── web_app.py             # Flask 路由（与原 repo 1:1 同结构）
├── app_utils.py           # 业务逻辑：run_video_annotate / run_prompt_frame / run_bidirectional_inject
├── qwen3vl_engine.py      # Qwen3-VL 模型推理封装（detect / detect_first_id）
├── annotate_video.py      # TrackManager / put_chinese_text / bbox↔mask 互转
├── templates/
│   └── web_app.html       # 原版前端
├── requirements.txt
└── README.md
```

Qwen3-VL 一帧 = 一次 chat（图片 + 文本 prompt），强制要求模型输出 JSON 数组
`[{"category": ..., "bbox_2d": [x1,y1,x2,y2], "confidence": ...}, ...]`。
没有 mask，所以我们用 bbox 矩形本身当"伪 mask"参与 `merge_masks_in_frame`、
`polygon` 渲染。跟踪交给一个轻量 `TrackManager`（bbox-IoU 关联）。

---

## 2. 安装

```bash
conda create -n qvln python=3.10 -y
conda activate qvln
pip install -r requirements.txt
```

> 注意：第一次运行会自动从 HuggingFace 下载 `Qwen/Qwen3-VL-7B-Instruct`
> （约 16GB），建议至少有 24GB 显存的 GPU。
> 如果你已经下载了本地权重，请用环境变量指向它：
>
> ```bash
> export QWEN_MODEL_PATH=/path/to/your/Qwen3-VL-7B-Instruct
> ```

可选环境变量：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `QWEN_MODEL_PATH` | `Qwen/Qwen3-VL-7B-Instruct` | 模型路径 |
| `PORT` | `19900` | Web 端口 |

---

## 3. 启动

```bash
python web_app.py
# 浏览器打开 http://localhost:19900
```

> 第一次访问 `/api/run_annotate` 时会触发模型懒加载（耗时几十秒，取决于
> 磁盘和显卡），请耐心等待。前端右下角的 Debug 面板会实时打日志。

---

## 4. 工作流（和原版完全一致）

1. **上传视频** → `/api/upload_video`
2. **在首帧画提示框 / 输入目标类别**（多个类别用英文逗号分隔，例如 `person, car`）
3. **开始视频标注** → `/api/run_annotate`（SSE 进度）  
   - 如果给了 `bboxes`，Qwen3-VL 会以这些框为提示，输出这些区域内的目标
   - 如果给了 `items` 类别列表，Qwen3-VL 只识别这些类别
   - 都没给，自动发现并命名所有目标
4. **预览 / Trace ID 重映射** → `/api/show_viewer` + `/api/load_mappings`
5. **双向 / 提示帧校正**（可选）→ `/api/bidirectional` / `/api/prompt_frame`
6. **导出 → 保存 mp4** → `/api/export` + `/api/save_video`

输出文件落在：

```
temp_data/         # 原始标注（Qwen3-VL 直接吐出来的"第一手数据"）
  ├── frames/      # 抽帧 JPG
  ├── labels/      # 每帧 JSON
  └── annotations.json
temp_data_mid/     # viewer 的工作副本（trace_id 重映射、删 track、类别修正都改这里）
temp_data_post/    # 导出后的"交付前"数据（应用了 category_mappings / conf_threshold / deleted）
1dst/              # 最终拼接出的 mp4（可选上传 OBS）
final_data/        # 给下游训练用的标准 COCO 数据集（一键从 temp_data_post 生成）
```

### 四个临时目录的语义

| 目录 | 谁会写它 | 谁能改它 | 下一步 |
| --- | --- | --- | --- |
| `temp_data/` | `run_video_annotate`（模型推理落盘） | **只读**——一旦生成就别手动改 | 被拷到 `temp_data_mid/` 供 viewer 使用 |
| `temp_data_mid/` | `copy_temp_data(temp_data→temp_data_mid)`，随后 trace 改写、删 track | **viewer 交互的工作区**——可以重、可以删 | 被拷到 `temp_data_post/` 供导出使用 |
| `temp_data_post/` | `export_to_temp_data_post()` 应用 category/conf 过滤 | **交付前的最后状态**——生成后基本不动 | 一路拷到 `final_data/` 拼训练集；或被 `save_video` 拼 mp4 |
| `final_data/` | `merge_copy_to_final_data()` | **给下游训练的产物**——YOLO/SAM/Detectron2 都能直接读 | — |

简单说：**`temp_data` = 模型结果；`temp_data_mid` = 人工审核；`temp_data_post` = 导出数据；`final_data` = 喂训练**。

---

## 5. 和原 repo 的差异

| 位置 | 原版 | Qwen3-VL 版 |
| --- | --- | --- |
| 检测模型 | SAM3 (`ultralytics`) | Qwen3-VL (`transformers`) |
| mask 来源 | SAM 分割输出 | bbox 矩形作为"伪 mask" |
| 跨帧关联 | SAM3 时序跟踪 | 自实现 bbox-IoU `TrackManager`（轻量） |
| 提示帧语义 | SAM3 SemanticPredictor | `detect_first_id`：把 N 个 prompt 框扔给 Qwen3-VL，让它做"类别化 + 微调" |
| 双向推理 | SAM3 video bidirectional | ±60 帧窗口式逐帧推理（无时序传播） |

**已知限制**：
- Qwen3-VL 没有时序跟踪，所以前后帧的同一物体可能被分配不同 track_id。
  请用 viewer 里的"点击重映射"功能手动修。
- 一帧一调模型，长视频较慢（建议先把视频抽到 ≤300 帧跑一遍试试）。
- mask 仅是 bbox 矩形，不适合做精细抠图——如果需要精确分割，可以
  把 Qwen3-VL 的 bbox 喂给 SAM2 二次精修（后续可加）。

---

## 6. 常见问题

**Q1: 启动时报 `ImportError: qwen_vl_utils`？**  
A: `pip install qwen-vl-utils` 即可。

**Q2: CUDA out of memory？**  
A: 在 `qwen3vl_engine.py` 里把 `max_side` 调到 640 或更小，或者用更小的模型（Qwen3-VL-2B）。

**Q3: 模型返回的不是 JSON 怎么办？**  
A: 引擎里 `_extract_json` 会自动从回复里抠 `[...]` 子串再 parse；如果还是失败，单独运行一次 `python qwen3vl_engine.py /path/to/image.jpg` 看下原始输出。

---

## 7. 致谢

- UI 框架 & 业务编排：https://github.com/qq939/annotate_video
- 模型：Qwen3-VL（https://github.com/QwenLM/Qwen3-VL）
