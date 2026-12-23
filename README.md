# Memoria · 智能相册管家

> 基于 **Chinese-CLIP 零样本识别** 与 **Faster R-CNN 目标检测** 的本地智能相册系统：
> 自动给照片打中文标签、用一句自然语言把照片搜出来、把散乱的照片自动分组成主题相册、
> 并清理重复图。**全程离线、纯 CPU 可跑、不依赖任何云服务或 API Key。**

课程：人工智能应用导论 · 个人作品
作者：黄崇俊（无人机应用二班，202602024439）
仓库：https://github.com/hcj1314520/memoria

---

## 1. 这个项目解决什么问题

手机和相机让我们积累了成千上万张照片，但相册 App 的检索方式仍然只有"时间"和"地点"。
用户真正想找的是 **"上个月在海边拍的那张日落"**，而这句话里没有时间戳、没有 GPS，
只有**语义**。

Memoria 用多模态预训练模型把"照片"和"中文句子"映射到同一个向量空间：

| 传统相册 | Memoria |
| --- | --- |
| 按日期/相册名翻找 | 一句话语义检索 |
| 手动打标签 | 102 个中文标签零样本自动打标 |
| 手动建相册 | K-Means 自动分组并命名 |
| 肉眼找重复 | pHash + 语义双通道自动去重 |

**目标用户**：手机相册过万、又不愿意把私人照片上传到云端的普通用户；
以及需要批量整理素材的摄影/自媒体从业者。

---

## 2. 功能特性

| 模块 | 能力 | 实现要点 |
| --- | --- | --- |
| ① 单图解析 | 上传一张照片，输出带检测框的图、6 个中文标签、结构化描述、检测明细 | CLIP 零样本 + 模板化 NLG |
| ② 语义检索 | 中文自然语言搜图 / 以图搜图 | 512 维向量余弦检索 |
| ③ 自动分册 | 一键把整个照片库聚成 2~8 个主题相册并自动命名 | K-Means++ + 簇内标签加权 |
| ④ 重复清理 | 找出"同一张图的不同版本"，并建议保留哪张 | pHash 汉明距离 + CLIP 余弦，并查集归并 |
| ⑤ 数据看板 | 照片总数、高频标签、检测物体分布 | SQLite 聚合 |

---

## 3. 技术方案

### 3.1 整体架构

```
                       ┌──────────────────────────────┐
   用户 ──浏览器──▶    │  Gradio Web UI  (app.py)      │
                       └───────────────┬──────────────┘
                                       │
                       ┌───────────────▼──────────────┐
                       │  编排层 Pipeline              │
                       │  analyze / ingest / search    │
                       └───┬───────────┬───────────┬──┘
                           │           │           │
              ┌────────────▼──┐  ┌─────▼──────┐  ┌─▼──────────────┐
              │ ClipEngine    │  │ Detector   │  │ PhotoIndex     │
              │ 中文零样本打标 │  │ Faster R-CNN│  │ SQLite + numpy │
              │ 文本/图像向量  │  │ COCO 80 类  │  │ 向量矩阵检索    │
              └────────────┬──┘  └─────┬──────┘  └─┬──────────────┘
                           │           │           │
              ┌────────────▼───────────▼───────────▼──────────────┐
              │ 本地权重：Chinese-CLIP ViT-B/16 (CPU) + FRCNN 权重  │
              └───────────────────────────────────────────────────┘
```

### 3.2 关键技术点

1. **零样本打标（Zero-shot Tagging）**
   CLIP 训练目标是"图文配对"，因此把候选标签写成句子（"一张{}的照片"）编码成向量，
   再与图像向量做余弦相似度，就得到"这张图像不像某个标签"。
   好处是**新增标签不需要重新训练**——改 `memoria/config.py` 里的 `TAG_GROUPS` 即可。

2. **提示词模板集成（Prompt Ensembling）**
   每个标签用 4 种句式（"一张猫的照片 / 猫的特写照片 / 一张关于猫的摄影作品 / 猫"）
   各编码一次再取平均，抵消单一句式的偏差。这是 CLIP 零样本分类的标准技巧。

3. **自适应置信度重标定**
   CLIP 的原始余弦值集中在 0.29~0.45，直接当概率会给用户"什么都不像"的错觉。
   系统对每张图做 z-score 后过 sigmoid，把"相对突出的标签"映射到 0.8 以上，
   把"凑数的标签"压到 0.3 以下，同时保持排序不变。

4. **分组多样性选标签**
   直接取 Top-6 时，"高饱和度""暖色调"这类通用标签会挤占场景与主体标签。
   系统限制**每个标签组最多取 2 个**，保证 6 个标签覆盖"在哪/是什么/什么氛围/怎么拍"四个侧面。

5. **双通道去重**
   像素级 SHA-1 只能抓完全相同的文件；pHash（DCT 低频系数）对缩放、压缩不敏感；
   CLIP 余弦能抓到"同一次拍摄的不同角度"。三者叠加后用**并查集**合并传递相似关系，
   避免链式重复漏检。

6. **自动分册与命名**
   对归一化向量做 K-Means++（欧氏距离与余弦单调等价），簇内按
   `组权重 × 平均置信度 × 出现频率` 给标签打分，取前两名组成相册名
   （如"海边·日落黄昏 集"），封面取最靠近簇心的照片。

7. **工程化取舍**
   - 标签库向量一次性编码后缓存成 `.npz`，二次启动无需重算；
   - 排序/检索用 numpy 矩阵乘，1 万张照片的检索仍是毫秒级，无需 Faiss；
   - 模型懒加载 + 进程级单例，Web 界面秒开。

### 3.3 与竞品的差异

| 维度 | 手机自带相册 | 云端 AI 相册 | Memoria |
| --- | --- | --- | --- |
| 隐私 | 本地 | 照片上传云端 | **纯本地** |
| 中文语义检索 | 弱/不支持 | 支持 | **支持** |
| 自定义标签体系 | 不支持 | 不支持 | **改配置即可** |
| 成本 | 免费 | 订阅制 | **免费，无 API Key** |
| 可解释性 | 黑盒 | 黑盒 | 标签分组 + 检测框 + 证据句 |

---

## 4. 目录结构

```
Memoria/
├── app.py                    # Gradio Web 界面入口
├── run_app.bat               # 双击启动（自动寻找可用 Python）
├── run_app_lan.bat           # 局域网共享启动（--host 0.0.0.0）
├── 在另一台电脑上运行.md      # 另一台电脑的三种打开方式
├── requirements.txt
├── memoria/                  # 核心包
│   ├── config.py             # 路径 / 模型 / 102 个中文标签体系
│   ├── bootstrap.py          # HF 环境变量与离线开关（须最早导入）
│   ├── clip_engine.py        # Chinese-CLIP：打标 + 文本/图像向量
│   ├── detector.py           # Faster R-CNN：目标检测 + 中文标注绘制
│   ├── caption.py            # 模板化结构化描述
│   ├── pipeline.py           # 编排层：分析 / 入库 / 检索
│   ├── index.py              # SQLite 元数据 + 内存向量矩阵
│   ├── albums.py             # K-Means 分册 + 并查集去重
│   └── utils.py              # 图像 IO / pHash / EXIF / 向量工具
├── scripts/
│   ├── download_models.py    # 预下载权重（走 hf-mirror）
│   ├── fetch_samples.py      # 抓取示例照片（Bing 图片搜索）
│   ├── build_index.py        # 命令行批量入库
│   ├── evaluate.py           # 离线评测，产出 reports/metrics.json
│   ├── build_report.py       # 指标注入模板 → 两遍渲染生成 PDF
│   ├── render_diagrams.py    # 架构/模块/ER 示意图 → PNG（需 playwright）
│   ├── report_screenshots.py # 界面截图（需 playwright 与运行中的 app）
├── tests/test_core.py        # 16 个单元测试（不依赖权重，秒级完成）
├── data/
│   ├── samples/              # 示例照片 + manifest.tsv
│   ├── samples_dup/          # 4 张故意压缩的重复图（演示去重）
│   ├── weights/              # 本地模型权重（约 1.6 GB，不入库）
│   └── memoria.db            # 索引数据库（自动生成）
├── assets/                   # 报告用的截图与示意图
├── docs/                     # 报告 HTML 模板与示意图源文件
└── reports/                  # 评测结果、项目报告
```

---

## 5. 快速开始

### 5.1 环境要求

| 项 | 要求 |
| --- | --- |
| Python | 3.10 ~ 3.12 |
| 内存 | ≥ 8 GB（加载两个模型后实测约 1.2 GB） |
| 磁盘 | ≥ 3 GB（权重约 1.6 GB + 依赖） |
| GPU | 不需要，纯 CPU 可跑（有 GPU 会自动更快，需自行安装 CUDA 版 torch） |
| 系统 | Windows 10/11、Linux、macOS 均可 |

### 5.2 安装

```bash
# 1) 建议使用虚拟环境
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

# 2) 安装依赖（含 CPU 版 PyTorch）
pip install -r requirements.txt

# 3) 预下载模型权重（约 1.6 GB，国内自动走 hf-mirror 镜像）
python scripts/download_models.py
```

> 若你的机器已配置好 PyTorch（含 CUDA），可只安装 `torchvision transformers gradio`，
> 程序会自动使用 `MEMORIA_DEVICE=cuda` 指定的设备。

### 5.3 运行

```bash
# 启动 Web 界面（默认 http://127.0.0.1:7860）
python app.py
python app.py --port 7870 --share      # 指定端口 / 生成公网临时链接

# 命令行批量入库（不开界面）
python scripts/build_index.py                     # 处理 data/samples
python scripts/build_index.py D:\Photos --reset    # 处理自己的相册
```

> **本机（当前电脑）快捷启动**：双击 `run_app.bat`，它会优先找 `.venv`，否则使用本机已经
> 装好依赖的 Python 并启动界面。当前这台电脑的 `python` 命令指向 Microsoft Store 的占位程序，
> 直接 `python app.py` 可能没有反应；请用 `run_app.bat`，或完整解释器路径：
> `"C:\Users\Administrator\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe" app.py`

> **想在另一台电脑上打开？** 见 [在另一台电脑上运行.md](在另一台电脑上运行.md)：
> 同一 Wi-Fi 下双击 `run_app_lan.bat`，另一台电脑访问 `http://<本机IP>:7860`；
> 或者把整个 `D:\Memoria`（1.6 GB，含权重）拷走，装 Python 后 `pip install -r requirements.txt` 即可。

### 5.4 典型使用流程

1. 打开「② 语义检索」，把"相册目录"改成自己的照片文件夹，点 **扫描并入库**；
2. 在「② 语义检索」输入"海边日落"，即可看到最像的照片（附相似度）；
3. 进入「③ 自动分册」，拖动 k 后点 **自动分册**，得到若干主题相册；
4. 进入「④ 重复清理」，一键找出重复图并查看建议保留项；
5. 「① 单图解析」可对单张照片做详细分析（检测框、标签、描述）。

---

## 6. 评测结果

评测脚本：`python scripts/evaluate.py`，数据为 53 张关键词标注照片（27 个类别），
硬件为纯 CPU（Intel Xeon E5-2666 v3，20 逻辑核，16 GB 内存）。

| 指标 | 数值 |
| --- | --- |
| 零样本 Hit@1 / Hit@3 / Hit@5 | 60.4% / 67.9% / 67.9% |
| 命中样本平均排名 | 1.14 |
| 以文搜图 Recall@5 / MRR | 77.8% / 0.736 |
| 以图搜图 Recall@1 | 100.0% |
| 重复检测召回 / 误合并组 | 100.0% / 0 |
| CLIP 单图耗时（均值 / P95） | 317.5 / 208.4 ms |
| 检测单图耗时（均值 / P95） | 3304.1 / 3688.8 ms |
| 完整流水线吞吐 | 3.658 s/张 |
| 文本检索耗时 P95 | 39.8 ms |
| 进程内存（加载两模型后） | 1214 MB |

> 完整数据见 `reports/metrics.json`；表格由 `scripts/build_report.py` 与模板同源。
> CLIP 均值受首张预热影响，应看 P95；重复检测的语义阈值取 0.985（0.965 会把两张
> 相似但不同的笔记本照片误并成一组）。

> 说明：零样本 Hit@k 的"标签"来自抓取时使用的搜索关键词，属于**弱标注**，
> 存在关键词与画面不完全一致的情况（例如搜"鲜花"却抓到室内花瓶），因此真实准确率
> 应略高于表中数字。

---

## 7. 测试

```bash
# 单元测试（16 个用例，约 0.2 秒）
python -m unittest discover -s tests -v

# 端到端评测（需权重，约 10 分钟）
python scripts/evaluate.py
```

---

## 8. 常见问题

**Q1：下载模型很慢或超时？**
项目默认使用 `HF_ENDPOINT=https://hf-mirror.com`。若仍失败，可手动设置
`set HF_ENDPOINT=https://hf-mirror.com`（Windows）后重试；也可把
`data/weights` 目录整体拷贝到另一台机器复用。

**Q2：没有显卡能跑吗？**
可以。默认 `MEMORIA_DEVICE=cpu`，单张 1280px 照片的完整流水线约 3.6 秒。

**Q3：想加自己的标签怎么办？**
编辑 `memoria/config.py` 的 `TAG_GROUPS`（例如加"工地安全帽""无人机"），
删除 `data/cache/tagbank_*.npz` 后重启，系统会自动重新编码标签库——**无需训练**。

**Q4：照片会被上传到云端吗？**
不会。所有模型推理与索引都在本地完成，代码中没有任何外发网络请求
（除首次下载权重外）。

**Q5：中文检索为什么比英文弱？**
本项目用的是 Chinese-CLIP（中文图文对齐），对中文长句更友好；
但 CLIP 系列对"数量""否定""具体文字"仍不敏感，这也是后续可改进的地方。

---

## 9. 后续可做的事

- 接入 LLM（本地 Qwen / 云端 API）把结构化描述升级成"照片日记"；
- 用 Whisper 做语音检索："找一下我上次说的那张图"；
- 人脸聚类做成"人物相册"，需要额外的人脸检测/识别模型；
- 索引替换为 Faiss/向量数据库以支持十万级照片库；
- 打包成 Electron/Tauri 桌面应用。

---

## 10. 致谢

- [Chinese-CLIP](https://github.com/OFA-Sys/Chinese-CLIP)（OFA-Sys）：中文图文对齐模型
- [torchvision](https://pytorch.org/vision/stable/index.html)：Faster R-CNN 预训练权重
- [Gradio](https://www.gradio.app/)：Web Demo 框架
- 示例照片来自 Bing 图片搜索公开结果，仅用于课程演示

本项目为课程作业，代码以 MIT 协议开源。
