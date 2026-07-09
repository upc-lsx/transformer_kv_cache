# 基于 Transformer 的中英机器翻译系统：从零实现与 KV Cache 推理加速机制研究
**Transformer-based Chinese-English Machine Translation System: From-Scratch Implementation and KV Cache Inference Acceleration**

## 📖 项目简介 (Introduction)
本项目旨在脱离高级深度学习框架的底层封装，基于 PyTorch 从零构建并训练标准 Transformer 模型，以完成 WMT 2018 中英文新闻翻译任务。在此基础上，项目深入探究了自回归生成中的键值缓存（KV Cache）加速机制，并针对多并发场景下的状态管理问题进行了架构重构。本项目不仅是对经典自然语言处理（NLP）架构的理论复现，更是对深度学习模型工程化部署与并发状态管理的深度实践。

## 📊 数据来源与预处理 (Dataset & Preprocessing)
*   **数据来源**：2018 年机器翻译研讨会 (WMT 2018) 新闻翻译任务 (News Translation Task) 数据集。
*   **语言对**：中文 ↔ 英文 (Chinese ↔ English) 双向翻译。
*   **数据预处理**：采用 `SentencePiece` 训练基于字节对编码 (BPE) 的子词 (Subword) 分词器。其中，中文字符覆盖率 (`character_coverage`) 设定为 `0.9995` 以覆盖低频汉字，英文设定为 `1.0`。源语言与目标语言共享词表，词表大小 (Vocabulary Size) 统一设定为 32,000。

## 🏗️ 模型架构与解码策略 (Architecture & Decoding)

在实现 Transformer 的推理加速时，本项目经历了从“基于实例属性的状态管理”到“基于函数式传参的无状态设计”的架构演进，为后续搭建异步推理 API 提供了关键的工程经验。

### 1. Model 1: 标准 Transformer (Baseline)
采用标准的编码器-解码器 (Encoder-Decoder) 架构。在自回归解码阶段，每一步生成新 Token 均需将完整的历史序列输入解码器，导致大量重复的矩阵乘法运算，推理计算复杂度随序列长度呈平方级增长。

### 2. Model 2: 基于实例属性的 KV Cache 实现 (KV Cache v1)
为加速推理，引入 KV Cache 机制。在初步实现中，将 `key_cache` 和 `value_cache` 作为 `MultiHeadAttention` 类的实例属性（`self.key_cache`），在 `forward` 函数中直接进行增量拼接。
*   **⚠️ 架构缺陷**：在后续尝试将模型封装为异步 API 或进行多批次并发推理时，发现基于实例绑定的状态会导致严重的**上下文污染 (Context Contamination)**。前序请求的 KV Cache 会残留在内存中，干扰后续请求的计算，且极难进行内存回收与线程安全隔离。

### 3. Model 3: 基于函数式传参的无状态 KV Cache 实现 (KV Cache v2)
参考 HuggingFace 等现代大语言模型 (LLM) 框架的设计范式，对代码进行了彻底重构。
*   **💡 核心改进**：剥离了模型内部的实例缓存状态，改为通过参数 `past_key_value` 在函数调用间显式传递，并在每次 `forward` 计算结束后返回更新后的 `present_key_value`。
*   **✅ 架构优势**：模型推理转化为纯粹的“输入-输出”映射（无状态设计）。彻底解决了异步 API 调用时的状态污染问题，显著提升了模型的线程安全性 (Thread Safety)、可移植性与横向扩展能力。

## 🔍 解码策略 (Decoding Strategies)
*   **贪心解码 (Greedy Decoding)**：每步选择条件概率最高的 Token。推理速度最快，但易陷入局部最优。已在 Model 1/2/3 上完整实现。
*   **集束搜索 (Beam Search)**：保留 Top-K 个候选路径，能有效提升翻译质量。目前仅在 Model 1 上实现 (`utils/beam_search.py`)。
*   **🚧 未来工作 (Future Work)**：计划将集束搜索与 Model 3 的无状态 KV Cache 机制相结合，以期在维持高翻译质量的同时，实现高效的并发推理。

## 📂 目录结构 (Directory Structure)
```text
├── main1_beam.py           # Model 1 + 集束搜索 (Beam Search) 训练与验证入口
├── main1_greedy.py         # Model 1 + 贪心解码 (Greedy Decoding) 训练与验证入口
├── main2_cache_greedy.py   # Model 2 (基于实例属性的 KV Cache) + 贪心解码入口
├── main3_cache_greedy.py   # Model 3 (基于函数式传参的 KV Cache) + 贪心解码入口
├── data/                   # 数据预处理与分词器训练 (SentencePiece)
├── model1/                 # 标准 Transformer 架构实现 (Baseline)
├── model2_kv_cache/        # KV Cache 实现 v1 (基于实例属性)
├── model3_kv_cache/        # KV Cache 实现 v2 (基于函数式传参)
└── utils/                  # 工具模块 (DataLoader, Beam Search, 优化器等)
```

## 🛠️ 环境配置与运行指南 (Setup & Usage)

### 1. 依赖安装
建议使用 Conda 创建独立虚拟环境，并参考项目根目录下的 `requirements.txt` 进行配置。
```bash
conda create -n transformer_mt python=3.8
conda activate transformer_mt
pip install -r requirements.txt
```

### 2. 数据预处理与分词器训练
使用 SentencePiece 训练 BPE 分词器（词表大小 32,000）：
```bash
python data/preprocessing/tokenizer.py
```

### 3. 模型训练与验证
以 Model 3 (KV Cache v2) + 贪心解码为例：
```bash
python main3_cache_greedy.py --gpu_id 0 --batch_size 64 --epoch_num 30
```

## 📈 实验结果与性能分析 (Experimental Results)

*注：以下推理耗时基于验证集/测试集在相同单卡硬件环境下的完整评估记录。*

| 模型架构 | 解码策略 | BLEU 分数 | 总耗时 | 性能与工程分析 |
| :--- | :--- | :---: | :--- | :--- |
| **Model 1** | 标准贪心解码 (Greedy) | **27.13** | ~16.8 h | **基准线**。自回归逐词计算，存在大量冗余算力，计算复杂度随序列长度显著增加。 |
| **Model 1** | 标准集束搜索 (Beam) | **28.00** | ~29.7 h | **精度提升** (+0.87)，但因维护多个 Beam 分支，计算量大幅增加，耗时近乎翻倍。 |
| **Model 2** | KV Cache v1 + 贪心解码 | **27.11** | **~11.1 h** | **推理加速**。精度与基准持平，但通过消除历史序列的重复计算，推理耗时降低 **33.9%**。 |
| **Model 3** | KV Cache v2 + 贪心解码 | **27.16** | **~10.6 h** | **架构最优**。耗时进一步降低 **36.9%**。无状态设计消除了实例状态干扰，数值表现更稳定，且具备生产环境并发部署能力。 |

## 💡 技术总结与工程思考 (Technical Insights)

1. **KV Cache 是自回归推理加速的核心机制**  
   对比 Model 1 与 Model 2 可知，在 BLEU 分数几乎一致的前提下，KV Cache 将验证集推理耗时从 16.8 小时压缩至 11.1 小时。这证明在长序列生成任务中，优化底层计算图、消除冗余计算，比单纯调整模型超参数具有更高的性能收益。
   
2. **解码策略的性能权衡 (Trade-off)**  
   集束搜索能有效提升 BLEU 分数（27.13 -> 28.00），但在缺乏 KV Cache 加速的架构下，其耗时几乎翻倍。这表明，**“底层加速机制 (KV Cache) + 高级解码策略 (Beam Search)”** 才是构建工业级翻译系统的最优解。
   
3. **工程架构决定系统上限**  
   从 Model 2 到 Model 3 的重构过程表明，深度学习算法的工程落地不仅是数学公式的代码化。**状态管理 (State Management)** 与**无状态 API 设计**往往决定了系统能否从“实验室脚本”演进为“高并发生产环境”中的可靠服务。

## 📚 参考与致谢 (References & Acknowledgements)
本项目的早期架构与数据处理逻辑参考了以下优秀的开源工作：
- [Transformer-Translation-Chinese-English](https://github.com/HaoYuanxinn/Transformer-Translation-Chinese-English-/tree/main)
