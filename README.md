# 基于多模态特征融合的AI魔改短视频内容监测与合规审查系统

> Demo v0.2 — 多模态AI生成/篡改检测原型

## 系统简介

本系统面向 AI 魔改短视频检测场景，围绕 **文本、音频、视觉** 三模态展开处理。用户上传视频后，系统自动完成视频解码、按 1 秒粒度切片、OCR 字幕提取、音频特征提取、关键帧视觉特征提取，并基于多维度风险评分引擎输出可解释的检测报告。

系统能够同时识别 **AI 整体生成** 和 **AI 局部篡改** 两类风险，通过三层风险画像（Score-Evidence-Confidence）和三分类概率估计给出分发治理建议。

## 技术架构

```
视频输入 → 预处理(FFmpeg) → 三模态特征提取 → 风险评分引擎 → 三层风险画像 → 可视化报告
                                │
                    ┌───────────┼───────────┐
                    ▼           ▼           ▼
               文本768d     音频128d     视觉2048d
           (BERT-base-chinese) (librosa)  (ResNet50)
           (PaddleOCR)
                    │           │           │
                    ├─ 语义偏移  ├─ 能量波动  ├─ 帧间一致性
                    ├─ 风险词    ├─ 声纹连续  ├─ 全局异常
                    ├─ 情绪强度  ├─ 音文一致  ├─ 频域分析
                    └─ AI生成检测 └─ AI合成检测 └─ AI生成检测
                    │           │           │
                    └───────────┼───────────┘
                                ▼
                    ┌───────────────────────────┐
                    │  多模态自适应融合 + 跨模态惩罚 │
                    │  三分类: ai_gen / ai_mod / normal │
                    │  三层画像: Score / Evidence / Conf │
                    └───────────────────────────┘
```

## 环境要求

- **Python** 3.9+ (推荐 3.10)
- **磁盘空间** 约 3GB（预训练模型首次运行时自动下载）
- **内存** 建议 8GB+
- FFmpeg 已内置 (通过 imageio-ffmpeg)，无需单独安装

## 快速开始

### 1. 创建虚拟环境（推荐）

```bash
conda create -n mingli python=3.10 -y
conda activate mingli
```

### 2. 安装依赖

双击运行 `install.bat`，或手动执行：

```bash
cd backend
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

> **注意**: NumPy 必须使用 1.26.x 版本，不兼容 NumPy 2.x。`requirements.txt` 中已固定为 `numpy==1.26.4`。

### 3. 启动系统

双击运行 `start.bat`，或手动执行：

```bash
cd backend
python run.py
```

### 4. 访问系统

浏览器打开 http://localhost:5000

上传视频后系统将自动进行五阶段检测，完成后展示可视化检测报告。

## 项目结构

```
├── frontend/                        # 前端 (Vue3 + Element Plus + ECharts, CDN)
│   └── index.html                   # 单页面应用
│
├── backend/                         # 后端 (Python Flask)
│   ├── run.py                       # 启动入口
│   ├── requirements.txt             # Python 依赖
│   ├── app/
│   │   ├── api/routes.py            # RESTful API 路由
│   │   ├── services/
│   │   │   └── detection_pipeline.py  # 检测流水线编排
│   │   ├── processors/
│   │   │   └── video_decoder.py     # 视频解码 & 切片
│   │   ├── extractors/
│   │   │   ├── text_extractor.py    # 文本: PaddleOCR + BERT-base-chinese (768d)
│   │   │   ├── audio_extractor.py   # 音频: MFCC/Mel/Chroma/RMS (128d)
│   │   │   └── visual_extractor.py  # 视觉: ResNet50 (2048d)
│   │   ├── scorers/
│   │   │   ├── text_scorer.py       # 语义偏移 / 风险词 / 情绪 / AI生成文本检测
│   │   │   ├── audio_scorer.py      # 能量波动 / 声纹 / 音文一致 / AI合成语音检测
│   │   │   ├── visual_scorer.py     # 帧间一致 / 全局异常 / 频域 / AI生成画面检测
│   │   │   └── fusion_scorer.py     # 多模态自适应融合 + 跨模态惩罚
│   │   └── ml/
│   │       ├── featurize.py         # 统计池化特征工程
│   │       ├── risk_profile.py      # 三层风险画像 & 三分类概率估计
│   │       └── risk_thresholds.json # 数据驱动的证据标签阈值
│
├── install.bat                      # 一键安装
├── start.bat                        # 一键启动
└── 前期Demo实施计划.md               # 实施计划文档
```

## 检测能力

### 风险评分维度

| 模态 | 篡改检测维度 | AI 生成检测维度 |
|------|-------------|----------------|
| 文本 | 语义偏移度、风险词命中率、情绪强度 | 语义过度一致、低词汇多样性、模板化句式、嵌入空间集中度 |
| 音频 | 能量波动异常、声纹连续性、音文一致性 | 特征过度平滑、机械化能量节奏、过度音高稳定、缺乏自然呼吸间隔 |
| 视觉 | 帧间特征一致性、全局特征异常、SSIM/颜色 | 帧间过度一致、纹理过度平滑、频域异常、颜色分布过度均匀 |

### 三层风险画像

| 层级 | 说明 |
|------|------|
| **Score 层** | R_text, R_audio, R_video, R_overall — 各模态与融合风险分值 |
| **Evidence 层** | 可解释证据标签（如"ASR语义偏移过大"、"文本AI生成特征显著"等） |
| **Confidence 层** | 分类置信度估计，低置信度自动保护（限制最高风险等级为 MID） |

### 三分类输出

- **ai_gen**: AI 整体生成（过度一致/平滑）
- **ai_mod**: AI 局部篡改（不一致/突变）
- **normal**: 正常内容

**风险等级**: LOW [0, 0.3) → MID [0.3, 0.6) → HIGH [0.6, 1.0]

## API 接口

| 接口 | 方法 | 说明 |
|------|------|------|
| `/api/upload` | POST | 上传视频，返回 task_id |
| `/api/task/<id>/status` | GET | 查询检测进度 |
| `/api/task/<id>/result` | GET | 获取检测结果 |
| `/api/task/<id>/report` | GET | 获取完整报告（含 OCR 文本） |
| `/api/tasks` | GET | 列出所有任务 |

## 团队协作

### 测试视频

请将测试视频放到任意位置，通过网页上传即可。建议测试以下类型：

1. **AI 整体生成视频**（如 Sora、可灵、Pika 等生成的视频）
2. **AI 局部篡改视频**（如 AI 换脸、AI 配音、AI 字幕替换等）
3. **正常视频**（无 AI 处理的原始视频）

### 反馈

请记录每个视频的：
- 视频来源 / 类型（ai_gen / ai_mod / normal）
- 系统输出的风险等级和三分类概率
- 是否符合预期

这些数据将用于后续阈值校准和模型训练。

## 已知限制

- 当前为规则引擎+统计方法，未使用预训练检测模型，检测精度有待提升
- 首次运行需下载 BERT-base-chinese、ResNet50、PaddleOCR 模型（约 2GB）
- 长视频（>5分钟）处理时间较长
