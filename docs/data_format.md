# JEPA-TTS 数据输入、格式规范与预处理说明

本文档规定了项目从硬盘原始音频与文本到模型输入张量之间的**全部数据格式规范**，确保 Stage 1（纯音频自监督）、Stage 2（方案 1 vs 方案 2 文本对齐）以及 Stage 3（Flow Matching 声学解码）拥有统一、清晰、零歧义的数据接口。

---

## 一、标准清单文件：`manifest.jsonl` 格式要求

所有数据集经过 `data/prepare_manifest.py` 扫描整理后，统一输出为 **JSON Lines (`.jsonl`)** 格式（每一行是一条独立的 JSON 对象，方便流式大文件读取和行级检查）。

### 1.1 标准示例

```json
{"id": "0001", "audio": "raw_wavs/zhangsan/0001.wav", "text": "今天天气真不错，我们去散步吧。", "speaker": "zhangsan", "language": "zh"}
{"id": "0002", "audio": "raw_wavs/zhangsan/0002.wav", "text": "晚上想吃点什么呢？", "speaker": "zhangsan", "language": "zh"}
{"id": "0003", "audio": "raw_wavs/yue_01/0003.wav", "text": "今日天氣真係好正呀！", "speaker": "yue_01", "language": "yue"}
{"id": "0004", "audio": "raw_wavs/en_01/0004.wav", "text": "The quick brown fox jumps cleanly.", "speaker": "en_01", "language": "en"}
```

### 1.2 核心字段详细说明

| 字段名 | 类型 | 必填阶段 | 含义与格式要求 |
| :--- | :--- | :--- | :--- |
| **`id`** | `string` | 全阶段必填 | 音频样本的全局唯一序号或标识符（如 `"0001"`、`"SSB00050001"`），用于日志追踪、缓存文件命名和推理结果对齐。 |
| **`audio`** | `string` | 全阶段必填 | 音频文件路径（**强烈建议写相对于数据根目录的相对路径**，方便在不同机器之间迁移数据集）。支持 `.wav` / `.flac`。 |
| **`text`** | `string` | Stage 2/3 必填<br>*(Stage 1 可为空或省略)* | 音频对应的精确文字内容。**保留自然标点符号**（`，。？！、` 等），因为标点直接决定了停顿与句末语调；Stage 1 纯音频预训练时可不读此字段。 |
| **`speaker`** | `string` | 全阶段建议保留 | **说话人的名称或唯一身份代号**（详见下文 1.3 节核心规则）。 |
| **`language`** | `string` | 多语种/方言模式<br>Stage 2/3 必填 | **语种或方言代码**（如 `zh` 普通话、`en` 英语、`ja` 日语、`ko` 韩语、`yue` 粤语、`wuu` 吴语、`nan` 闽南语、`sc` 西南官话等）。同一串汉字在不同方言中发音完全不同，`text_frontend.py` 必须依靠该字段路由对应的音素规则与口音标签。 |

---

### 1.3 重点说明：`speaker` 字段的来源与使用铁律

> **⚠️ 核心铁律（务必牢记）：**
> 1. **`speaker` 绝对不是随机生成的字符串！** 它代表“说话人的名称 / 身份证号（到底是谁在说话）”。
> 2. **同一个人说的所有音频，无论有多少条、`id` 如何变化，`speaker` 的值必须完全一模一样！**
> 3. 如果每条音频随机生成一个值，模型会误以为 1 万条录音来自 1 万个毫无关联的陌生人，导致音色和声纹彻底学乱。

#### 在实际准备数据时，`speaker` 从哪里来？

根据你的原始数据来源，分以下 **3 种标准写法**：

1. **情况 A：使用公开的多说话人数据集（最常见）**
   - 例如中文 **AISHELL-3**（目录结构 `SSB0005/SSB00050001.wav`）、英文 **LibriTTS / VCTK**（目录结构 `p225/p225_001.wav`）。
   - 这些数据集本身就是按说话人分文件夹存放的，`prepare_manifest.py` **直接把说话人文件夹名（或文件名前缀）写入 `"speaker"`** 即可（如 `"speaker": "SSB0005"` 或 `"speaker": "p225"`）。
2. **情况 B：使用单人高质量数据集（如单一主播录音、标贝中文女声、个人自录声音）**
   - 全库从头到尾都是**同一个人**的声音，不需要区分多个人物。
   - **全部样本统一写成同一个固定名称**即可，例如 `"speaker": "default"` 或 `"speaker": "zhubo_xiaomei"`。
3. **情况 C：网上收集的“野生无标注音频”（如播客、影视片段、混剪音频）**
   - 如果已知某一段长音频（如某期单口播客 `podcast_ep01`）是同一个人讲的，切分后的所有片段可统一标为 `"speaker": "podcast_ep01"`。
   - 如果完全混杂未知是谁说的：
     - 可先使用开源声纹工具（如 CAM++ / WeSpeaker）按声纹聚类生成 `"spk_cluster_001"`、`"spk_cluster_002"`；
     - 若实在无法区分，可统一标注为 `"speaker": "unknown"`（注意：标为 `"unknown"` 的样本仅用于 Stage 1 无监督训练，或仅用自身片段做自提示，不参与跨句说话人配对）。

#### 训练时模型到底拿 `speaker` 做什么？

* **阶段 1（Speech-JEPA）**：不使用 `speaker` 字段，纯靠音频内部遮挡自学。
* **阶段 2 / 3（单人模式）**：如果全库只有 1 个 `speaker`，模型无需额外的跨句音色条件，所有网络容量专心打磨这一个人的极高音色还原度。
* **阶段 2 / 3（多人 / 声音克隆模式）**：Dataset 在读取某条样本（如张三的 `"0001.wav"`）时，会按 `"speaker": "zhangsan"` 在清单中**随机抓取张三的另一条录音**（如 `"0002.wav"`）截取约 3 秒钟，作为“音色参考（Reference Prompt）”喂给解码器——**拿同一个人说的不同句子当参考，才能逼模型真正提取“嗓音质感”而不是偷懒复制当前句子的语气与底噪。**

---

### 1.4 允许的可选扩展字段

随着数据过滤与缓存优化，可在每行 JSON 中按需追加以下可选字段（脚本未读取时自动忽略）：

```json
{
  "id": "0001",
  "audio": "raw_wavs/zhangsan/0001.wav",
  "text": "今天天气真不错，我们去散步吧。",
  "speaker": "zhangsan",
  "language": "zh",
  "duration": 4.02,
  "qwen_feat_path": "cache/qwen_feats/0001.safetensors"
}
```

* `duration`：音频时长（秒），用于提前过滤过短（`< 1.2s`）或过长（`> 15.0s`）样本，以及按长度分桶组 Batch 提高训练效率。
* `qwen_feat_path`：方案 2 离线提取的 Qwen 文本语境特征文件路径。

> **📌 数据集拉取与清洗细节**：请查阅 [docs/data_plan.md](docs/data_plan.md)，内含 Hugging Face 数据集目录、3,000 条首批验证配比与五道清洗过滤规范。

---

## 二、音频预处理规范（`data/audio_frontend.py`）

为保障高频气声、齿音和声音质感不被前端物理削弱，音频统一采用以下标准：

| 参数项 | 规范值 | 原因说明 |
| :--- | :--- | :--- |
| **采样率** | `24,000 Hz` | `16kHz` 会截断 `8kHz` 以上高频空气感与齿音，`24kHz` 是追求细腻真实人声的最低门槛 |
| **声道数** | 单声道（Mono） | 立体声混音取均值转为单声道 |
| **切片时长范围** | `1.5 秒 ~ 15.0 秒` | 太短无法提供完整上下文遮挡块；太长显存占用呈平方级上升 |
| **FFT 窗长 / 帧长** | `n_fft = 1024`, `win_length = 1024` | 兼顾频率分辨率与瞬态响应 |
| **帧移 (`hop_length`)** | `256` 采样点 | `256 / 24000 ≈ 10.67ms` 一帧（`93.75 Hz`），严格对齐开源 24kHz Vocos 频域声码器标准 |
| **梅尔频带数 (`n_mels`)** | `100` | 频率范围 `0 ~ 12,000 Hz`（`f_max = null`），保留细腻齿音与泛音泛频 |
| **对数变换与归一化** | `log(clamp(mel, min=1e-7))` 后减均值除标准差 | 在训练集上统计全局 `mel_mean` 和 `mel_std`，保证输入分布稳定在 `N(0, 1)` 附近 |

---

## 三、切块（Patch）与遮挡（Mask）数据结构约定

### 3.1 帧到 JEPA Token 的切块对应关系

```text
原始音频 (4.0s @ 24kHz) :  [96,000]
       │ audio_frontend.py (hop=256, ~10.67ms/帧)
       ▼
Log-Mel 频谱 `mel`      :  [T_mel=376, 100]
       │ speech_jepa.py -> PatchEmbed (patch_size=2, ~21.3ms/Token)
       ▼
JEPA Token 序列         :  [N=188, D=256~512]
```

* 若音频总帧数 `T_mel` 不能被 `patch_size (2)` 整除：在尾部补静音帧（Pad）使 `T_mel % 2 == 0`，并在 `attention_mask` 中标记有效长度，避免无效尾帧参与 Loss 计算。

### 3.2 `masking.py` 输出的数据约定

在长度 `N` 的 Token 序列上生成掩码索引（不修改原频谱，只在编码前筛选索引）：

* `context_mask` (`bool Tensor, [B, N]` 或索引列表)：`True` 表示学生可见的上下文位置（约 45%~55%）。
* `target_mask` (`bool Tensor, [B, N]` 或索引列表)：`True` 表示被遮挡、需要预测考题的目标位置（由若干 `10~28` Token 的连续时间块 + 概率性末尾块组成）。
* `pad_mask` (`bool Tensor, [B, N]`)：标记哪些 Token 属于真实语音，哪些属于 Batch 对齐补零（Padding 位置既不作为 Context，也不计入 Target Loss）。

---

## 四、文本前端与 Qwen 离线特征缓存规范（方案 1 vs 方案 2）

### 4.1 方案 1：多语种与方言音素前端规范（`data/text_frontend.py`）

1. **文本清洗**：全角转半角、数字与年份口语化展开（按 `language` 对应语种展开，如中文 `"2026年"` → `"二零二六年"`，英文按英语读法展开）、清理非法控制符。
2. **按 `language` 路由转为统一音素空间**：
   - 中文普通话 (`zh`)：`pypinyin` / `g2pW` 转声母 + 带调韵母；
   - 粤语 (`yue`)：`pycantonese` / `jyutping` 转粤拼带调音素；
   - 英语 (`en`)：`g2p_en` / `phonemizer` 转 ARPAbet 或 IPA；
   - 日语 (`ja`)：`pyopenjtalk` 转音素与高低音调边界；
   - 韩语 (`ko`)：`g2pk` 转韩语音素；
   - 其它中国方言（如 `wuu`、`nan`、`sc` 等）：有专用 G2P 时优先转国际音标（IPA），无专用 G2P 时保留字符/音节与**显式方言标签 Token（如 `<LANG_SC>`）**，交由声学模型与 Stage 2 学习发音映射。
   - 保留韵律边界标点映射：`,` / `，` → `<PAUSE_SHORT>`，`。？！` → `<PAUSE_LONG>`。
   - 固定特殊符号：`<PAD>=0`, `<BOS>=1`, `<EOS>=2`, `<SIL>=3`，以及各语种前缀标签 `<LANG_ZH>` 等。
3. **输出张量**：`phoneme_ids: [B, L_phn]`（整数 ID 序列）与 `phoneme_mask: [B, L_phn]`。

### 4.2 方案 2：Qwen 语境特征离线缓存规范（`data/extract_qwen_feats.py`）

为保证与方案 1 公平对比且不占用大量训练显存，使用冻结的 Qwen 模型预先对每条 `text` 抽取一次特征并存盘：

* 抽取方式：将原始 `text` 送入冻结 Qwen（例如取倒数第 2 层或最后一层 `hidden_states`），保存为半精度浮点张量（`float16` / `bfloat16`）至 `cache/qwen_feats/{id}.safetensors`。
* 单个缓存文件结构（张量 + metadata）：
  ```python
  # tensors: {"qwen_hidden": Tensor}  # shape: [L_qwen, D_qwen]，如 [14, 1024]
  # metadata: {"id": "0001", "text": "今天天气真不错，我们去散步吧。"}
  ```
* 训练 Stage 2 方案 2 时，`dataset.py` 直接按 `qwen_feat_path` 读取张量，无需在训练显存中常驻大语言模型。
