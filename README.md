# JEPA-TTS：基于 JEPA 思路从 0 构建细腻高真实度语音合成模型

本项目旨在探索并从 0 实现一套融合 **JEPA（Joint-Embedding Predictive Architecture，联合嵌入预测架构）** 与 **Conditional Flow Matching（条件流匹配）** 的端到端文本转语音（TTS）研究型框架。

核心目标不是复刻传统“平均值模糊”或“离散乐高量化”的语音模型，而是尝试让模型**先在连续抽象隐空间里“想清楚怎么说话、用什么语气和气口”（JEPA 大脑），再在连续声学空间里“工笔画雕琢高频气声、齿音与音色细节”（Flow Matching 声带）**，从而追求更细腻、更真实的人声表现。

---

## 一、核心工程原则（研究型代码风格）

本项目面向**模型原理研究与从 0 预训练实验**，明确拒绝 DDD（领域驱动设计）式的重型分层抽象（如 Repository / Service / Factory 嵌套），坚持以下原则：

1. **数据流直出，单文件自洽**：顺着 `原始数据 → 张量 → 切块 → 遮挡 → 网络 → Loss` 直白组织代码，打开一个模块或训练脚本即可从头看到尾。
2. **显式标注张量形状**：所有模型前向传播代码的关键步骤均在注释中写明张量维度（例如 `# [B, 376, 100] -> [B, 188, 256]`）。
3. **阶段解耦，独立可测**：每个阶段均可单独验收与试听，避免端到端耦合后无法定位瓶颈。
4. **原生支持方案 A/B 公平对比**：通过配置文件切换文本端方案（方案 1：纯从 0 训练音素编码器 vs 方案 2：音素 + 冻结 Qwen 语境特征），保持下游模型结构完全一致。

---

## 二、项目完整目录结构树

后续所有代码、配置、脚本和评测工具严格按以下目录结构落地：

```text
jepa-tts/
├── .agents/                         # 项目级 Agent 规范与 Skills
│   └── skills/
│       └── no-leading-underscore-names/  # 禁止 Python 函数与类以 _ 开头
│           ├── SKILL.md
│           └── scripts/check_leading_underscore.py
├── pyproject.toml                   # uv 环境管理（支持 Python 3.10 ~ 3.14）
├── uv.lock                          # 锁定的依赖解析文件
├── README.md                        # 项目总览、目录索引与实施路线
├── docs/                            # 设计文档与数据规范
│   ├── architecture.md              # 核心思路、算法选型、流程图与张量流转详解
│   ├── data_format.md               # manifest.jsonl 格式要求、speaker/language 规范与预处理标准
│   └── data_plan.md                 # Hugging Face 数据选型、3000条/1000h配比与清洗流水线方案
│
├── configs/                         # 实验配置：跑对比实验只改 yaml，不动核心代码
│   ├── stage1_jepa.yaml             # 阶段1：Speech-JEPA 超参（切片步长、遮挡比例、EMA等）
│   ├── stage2_v1_phoneme.yaml       # 阶段2【方案1】：纯从0训音素编码器
│   ├── stage2_v2_phoneme_qwen.yaml  # 阶段2【方案2】：音素 + Qwen语境特征（A/B对比）
│   ├── stage3_flow.yaml             # 阶段3 (V4)：15w 大规模 GPU 默认配置 (OT-CFM v-pred + EMA 0.9995)
│   └── stage3_flow_3k.yaml          # 阶段3 (V4)：3000 条小规模 / 本地验证配置 (32M + EMA 0.999)
│
├── data/                            # 只干一件事：把硬盘/HF上的 wav/txt 变成干净的 PyTorch Tensor
│   ├── paths.py                     # 动态向上定位项目根目录 (pyproject.toml)，确保任意目录运行都准确落盘
│   ├── prepare_manifest.py          # 从本地或 HF/ModelScope 流式拉取 -> 五道清洗过滤 -> 生成 manifest.jsonl
│   ├── audio_frontend.py            # 核心起点：重采样(24kHz) + 提 Log-Mel 频谱 + 归一化
│   ├── text_frontend.py             # 文本清洗与转音素（带声调拼音/音素 + 标点停顿）
│   ├── extract_qwen_feats.py        # [方案2专用] 离线用冻结的 Qwen 预先抽取文本语境向量并缓存
│   ├── masking.py                   # 【核心】生成连续块状遮挡的索引（决定可见上下文与考题位置）
│   └── dataset.py                   # PyTorch Dataset：按阶段把数据打包成 batch
│
├── models/                          # 纯 nn.Module 定义，按流水线直白拆分
│   ├── blocks.py                    # 通用积木：设备检测、RoPE、Transformer层、SwiGLU、Attention
│   ├── checkpoint.py                # 统一 .safetensors 权重与元数据安全存取工具
│   ├── speech_jepa.py               # 阶段1核心：切块(PatchEmbed) + 学生编码器 + 老师编码器(EMA) + 预测器
│   ├── losses.py                    # 阶段1 Loss：隐空间预测误差 + VICReg + SADL (供需几何防塌缩)
│   ├── text_encoders.py             # 【方案1 & 2对比点】PhonemeEncoder 与 PhonemeQwenEncoder（输出形状一致）
│   ├── text2jepa.py                 # 阶段2核心：音素时长对齐(MAS/Duration) + 预测脑内JEPA特征
│   ├── flow_decoder.py              # 阶段3核心 (V4)：两阶段 MelPriorNet + Conv-DiT Inpainting + OT-CFM v-prediction + Sway/Midpoint ODE
│   └── vocoder.py                   # 波形还原：Vocos（预训练24kHz转safetensors 或 MR-STFT+MPD 从0训练）
│
├── train_stage1_jepa.py             # 阶段1训练脚本（单文件直白循环，从头看到尾）
├── train_vocoder.py                 # 从0训练 Vocos 频域声码器（MR-STFT + Multi-Period 判别器）
├── train_stage2_text2jepa.py        # 阶段2训练脚本（传入 v1 或 v2 的 yaml 即可一键跑对比实验）
├── train_stage3_flow.py             # 阶段3训练脚本（条件流匹配声学解码器）
│
├── eval/                            # 每个阶段做完立刻“能测、能听”，绝不盲训
│   ├── visualize_masking.py         # 画出：波形 -> Mel频谱 -> 1D时间切块 -> 连续遮挡对比图
│   ├── probe_jepa.py                # 测阶段1：检查有没有塌缩（方差分布 + 音素线性探针测试）
│   ├── test_reconstruct.py          # 测上限：真实语音 -> JEPA -> Flow -> wav，检验声学重建细腻度
│   ├── infer_tts.py                 # 端到端推理：输入文字 -> 生成 wav
│   └── ab_compare.py                # 对比脚本：同一批测试句同时用方案1和方案2生成音频供盲听对比
│
├── dataset/                         # 清洗后的数据集存放目录（不入 Git）
│   ├── wavs/{lang}/                 # 统一重采样为 24kHz 单声道 16-bit PCM 的干净音频
│   ├── manifest.jsonl               # 标准清单（id, audio, text, speaker, language, duration）
│   ├── mel_stats.json               # 全局 Log-Mel 均值与标准差
│   └── stats.json                   # 各语种数量、时长、说话人数统计
├── checkpoints/                     # 模型权重（按 v1_stage1/v2_stage1... 与 v1_latest.safetensors 自动带版本号前缀）
└── outputs/                         # 试听与图表（按 v1_reconstruct/v2_reconstruct/... 与 v2_*.wav 自动带版本号前缀）
```

---

## 三、分阶段实施路线（先验证，后串联）

1. **里程碑 0：数据底座与声码器上限验证**
   - 依据 [数据格式规范](docs/data_format.md) 整理 `manifest.jsonl`，跑通 `audio -> 24kHz Log-Mel -> audio` 重建与切块遮挡可视化。
2. **里程碑 1：Speech-JEPA 无监督预训练（纯音频）**
   - 跑通 1D 时间切片、连续块状遮挡、EMA 动量教师与防塌缩 Loss；用 `eval/probe_jepa.py` 确认隐空间未塌缩且学到语音结构。
3. **里程碑 2：绕过文本，做 JEPA 声学重建听感测试（关键验证！）**
   - 先用真实语音提取的 `z_jepa` 直接喂给 `Flow Matching 解码器 + Vocos`，听重建人声是否保留呼吸感、齿音和细腻音色。
4. **里程碑 3：接通 Text-to-JEPA，并对比方案 1 与方案 2**
   - 先跑通【方案 1：纯从 0 训音素编码器】，再跑【方案 2：音素 + 冻结 Qwen 语境特征】，使用 `eval/ab_compare.py` 直观对比发音准确率与情绪拟人度。

---

## 四、环境管理与 GPU 服务器快速运行指南

本项目统一使用 `uv` 管理虚拟环境与依赖锁（见 [pyproject.toml](pyproject.toml) 与 [uv.lock](uv.lock)，支持 Python `3.10 ~ 3.14`；已为 Linux 平台配置 CUDA 12.8 `cu128` PyTorch 源，所有模型权重统一保存为安全的 `.safetensors` 格式）：

```bash
# 1. 克隆仓库并同步依赖（Linux 服务器自动拉取 CUDA 12.8 版 PyTorch，macOS 保持原生源）
git clone https://github.com/CherryKingOne/jepa-tts.git
cd jepa-tts
uv sync --python 3.12

# 2. 在任意目录下运行数据拉取脚本，均会自动动态定位项目根目录并存入 jepa-tts/dataset/
#    默认 --total 150000（约 30~35GB，支持断网按分片自动续传；传入 --overwrite 可重头再来；测试可用 --total 3000）
uv run python data/prepare_manifest.py --mode B --total 150000

# 3. 运行 Stage 1 训练（默认 --version auto 自动递增 v1_/v2_/v3_ 前缀防覆盖；15w 配置 dim=512, 8层）
uv run python train_stage1_jepa.py --config configs/stage1_jepa.yaml --batch-size 64 --num-workers 4 --amp

# 4. 验收 Stage 1 特征（自动读取最新 vN 权重并生成 outputs/vN_stage1_probe_report.png）
uv run python eval/probe_jepa.py

# 5. Stage 3 V4 两阶段 PriorNet + OT-CFM Flow 解码器训练 & 里程碑 2 重建验收
#    15w 正式服务器训练（会自动先暖机并冻结 PriorNet，自动标定 prior_sigma/infer_sigma，再训 OT-CFM + EMA）：
uv run python train_stage3_flow.py --config configs/stage3_flow.yaml --batch-size 32 --num-workers 4 --amp
#    若仍用 3000 条小数据集测试，改用 stage3_flow_3k.yaml 防过拟合：
# uv run python train_stage3_flow.py --config configs/stage3_flow_3k.yaml --batch-size 16 --num-workers 4 --amp
#    评测自动优先加载 {tag}_best_ema.safetensors（Sway s=-1.0, Midpoint 16步, CFG 1.3, 40ms平滑）写到 outputs/vN_reconstruct/
uv run python eval/test_reconstruct.py --sample-ids zh_00001,en_00018,ja_00000,yue_00000
# 可选：若想从 0 训练 Vocos（含 Multi-Period + Multi-Res STFT 判别器）：
# uv run python train_vocoder.py --config configs/stage3_flow.yaml --steps 5000 --num-workers 4

# 6. 代码规范检查（禁止函数与类使用 _ 开头）
uv run python .agents/skills/no-leading-underscore-names/scripts/check_leading_underscore.py
```

---

## 五、文档索引

- **架构思路、流程图与算法细节**：请阅读 [docs/architecture.md](docs/architecture.md)
- **数据格式要求、Manifest 与 `speaker` / `language` 字段规范**：请阅读 [docs/data_format.md](docs/data_format.md)
- **Hugging Face 数据选型、多语种/方言配比与清洗方案**：请阅读 [docs/data_plan.md](docs/data_plan.md)
- **代码命名规范 Skill**：请阅读 [.agents/skills/no-leading-underscore-names/SKILL.md](.agents/skills/no-leading-underscore-names/SKILL.md)
