# Transformer 十年演变完整画面提取

## 文档信息

- 来源：抖音 @黑娃学长
- 作品：PaperMark Transformer 十年换了多少零件
- 视频时长：12 分 17 秒
- 关键画面数量：75
- 原始链接：[https://www.douyin.com/user/self?from_tab_name=main&modal_id=7711360743303646479&showTab=like](https://www.douyin.com/user/self?from_tab_name=main&modal_id=7711360743303646479&showTab=like)

本文档按视频顺序保留各知识点的最终画面，以及理解机制所需的关键中间步骤；已移除连续动画过程、转场帧和近重复画面。图内字幕、高亮、圈注均保持原样。

## 章节导航

- [引言](#引言)
- [2017 至 2020 年](#2017-至-2020-年)
- [2019 至 2023 年](#2019-至-2023-年)
- [2022 至 2024 年](#2022-至-2024-年)
- [2024 至 2025 年](#2024-至-2025-年)
- [2022 至 2026 年](#2022-至-2026-年)
- [结语](#结语)

## 引言

以 2017 年原始 Transformer 与 2026 年前沿模型为起点，说明十年间核心组件的变化。

本节保留 4 张关键画面。


### 原文解说词（按原声逐段转写）

> 说明：内容按原声顺序完整转写；仅规范标点、英文大小写和技术名词，不做摘要改写。
>
> 2017年6月，谷歌发表了那篇改变整个AI世界的论文，提出了Transformer。
>
> 转眼到了2026年，将近十年过去，最前沿的大语言模型依然叫Transformer。
>
> 但如果你把2017年的原版论文架构图和今天的前沿模型并排摊开，
>
> 就会发现除了自注意力的核心直觉和残差骨架，里面的零件几乎全被换了一遍。
>
> 今天这十分钟，我们不背论文流水账，而是直接对照经典论文原图，
>
> 顺着工程上最真实的六道瓶颈，从模型骨架一路拆到推理引擎。
>
> 再看到2025到2026年的最新架构前沿。

### 关键画面 001

![Transformer 十年演变关键画面 001](assets/key_frames/keyframe-001-0000000ms.jpg)

### 关键画面 002

![Transformer 十年演变关键画面 002](assets/key_frames/keyframe-002-0022000ms.jpg)

### 关键画面 003

![Transformer 十年演变关键画面 003](assets/key_frames/keyframe-003-0032000ms.jpg)

### 关键画面 004

![Transformer 十年演变关键画面 004](assets/key_frames/keyframe-004-0040000ms.jpg)

## 2017 至 2020 年

架构从 Encoder Decoder 走向 Decoder Only，Pre Norm 改善深层网络的训练稳定性。

本节保留 11 张关键画面。


### 原文解说词（按原声逐段转写）

> 说明：内容按原声顺序完整转写；仅规范标点、英文大小写和技术名词，不做摘要改写。
>
> 先看最初三年，2017到2020年，这一阶段只解决两个根本问题，
>
> 骨架怎么选，以及网络怎么叠到上百层还不炸。
>
> 看2017年原版论文里那张著名的图，
>
> 它其实是为机器翻译设计的Encoder-Decoder双塔结构。
>
> 左边编码器通读原句，右边解码器逐词吐出译文。
>
> 2018年，社区很快分化，BERT拿走编码器，
>
> 靠双向完形填空称霸理解任务，
>
> GPT拿走解码器，只用单向因果掩码预测下一个词。
>
> 后来的T5则尝试用双塔统一任务。
>
> 但到2020年后，Decoder-Only，纯解码器一统天下。
>
> 原因很现实，所有任务都能统一成，
>
> 给前文，续后文，输入里每个词都在预测下一个词，
>
> 训练梯度利用率极高。
>
> 更重要的是，GPT-3在千亿规模上证明，
>
> 纯解码器的扩展律最干脆，上下文学习涌现得最自然。
>
> 同一时期，结构图里一个不起眼的位移，
>
> 决定了百层大模型能不能训起来。
>
> 归一化从Post-Norm挪到了Pre-Norm。
>
> 原版把LayerNorm放在残差相加之后，
>
> 叠到上百层后，
>
> 反向梯度每层都要穿过归一化层，
>
> 极易衰减或剧烈震荡。
>
> Pre-Norm把归一化移进残差支路内部，
>
> 给主干留出一条无阻挡的恒等高速公路。
>
> 梯度从顶层直通底层，
>
> 换来了至关重要的训练稳定性。

### 关键画面 005

![Transformer 十年演变关键画面 005](assets/key_frames/keyframe-005-0042867ms.jpg)

### 关键画面 006

![Transformer 十年演变关键画面 006](assets/key_frames/keyframe-006-0052783ms.jpg)

### 关键画面 007

![Transformer 十年演变关键画面 007](assets/key_frames/keyframe-007-0056383ms.jpg)

### 关键画面 008

![Transformer 十年演变关键画面 008](assets/key_frames/keyframe-008-0063600ms.jpg)

### 关键画面 009

![Transformer 十年演变关键画面 009](assets/key_frames/keyframe-009-0080000ms.jpg)

### 关键画面 010

![Transformer 十年演变关键画面 010](assets/key_frames/keyframe-010-0100000ms.jpg)

### 关键画面 011

![Transformer 十年演变关键画面 011](assets/key_frames/keyframe-011-0106000ms.jpg)

### 关键画面 012

![Transformer 十年演变关键画面 012](assets/key_frames/keyframe-012-0108883ms.jpg)

### 关键画面 013

![Transformer 十年演变关键画面 013](assets/key_frames/keyframe-013-0116000ms.jpg)

### 关键画面 014

![Transformer 十年演变关键画面 014](assets/key_frames/keyframe-014-0126000ms.jpg)

### 关键画面 015

![Transformer 十年演变关键画面 015](assets/key_frames/keyframe-015-0130000ms.jpg)

## 2019 至 2023 年

归一化、前馈网络和位置编码先后演进为 RMSNorm、SwiGLU 与 RoPE。

本节保留 9 张关键画面。


### 原文解说词（按原声逐段转写）

> 说明：内容按原声顺序完整转写；仅规范标点、英文大小写和技术名词，不做摘要改写。
>
> 骨架稳住后，
>
> 2019到2023年，
>
> 单层模块里的三个核心零件全部大换血。
>
> 到2023年，
>
> LLaMA开源，
>
> 这套组合正式定型为现代标准Transformer。
>
> 第一刀，LayerNorm换成RMSNorm。
>
> 2019年的研究发现，
>
> LayerNorm里真正稳住训练的是幅度缩放，
>
> 减均值几乎白算。
>
> RMSNorm直接砍掉均值，
>
> 按均方根缩放，
>
> 公式减半，
>
> 算子更好融合，
>
> 精度几乎无损。
>
> 第二刀，
>
> 前馈网络 FFN，
>
> 从 ReLU 换成 SwiGLU，
>
> 2020 年引入的 SwiGLU，
>
> 把输入送进两条支路，
>
> 一条过 Swish 激活当门控，
>
> 一条保线性特征，
>
> 逐元素相乘，
>
> 由输入动态筛出关键通道。
>
> 为了抵消多出来的一个矩阵，
>
> 工程上把隐层宽度从4倍缩到大约三分之八，
>
> 同样参数预算下，
>
> 表达力明显更强。
>
> 第三刀影响最深远，
>
> 正弦绝对位置编码换成 RoPE，
>
> 旋转位置编码，
>
> 原版把位置向量硬加在词向量上，
>
> 长度一超训练窗口，
>
> 注意力就乱。
>
> 2021年的RoFormer论文，
>
> 把每对特征当成二维向量，
>
> 按位置编号给Q和K各自旋转一个角度，
>
> 两者做点积时绝对角度相减，
>
> 天然只剩相对距离。
>
> 配合NTK缩放和YaRN 插值，
>
> 上下文才一路外推到几十万甚至百万级。
>
> 此外，
>
> 行业还普遍打上了QK-Norm补丁，
>
> 点积前先归一化Q和K，
>
> 按住超大模型训练时的注意力分数爆炸。
>
> 模型能训稳，

### 关键画面 016

![Transformer 十年演变关键画面 016](assets/key_frames/keyframe-016-0148000ms.jpg)

### 关键画面 017

![Transformer 十年演变关键画面 017](assets/key_frames/keyframe-017-0164000ms.jpg)

### 关键画面 018

![Transformer 十年演变关键画面 018](assets/key_frames/keyframe-018-0166567ms.jpg)

### 关键画面 019

![Transformer 十年演变关键画面 019](assets/key_frames/keyframe-019-0180000ms.jpg)

### 关键画面 020

![Transformer 十年演变关键画面 020](assets/key_frames/keyframe-020-0190000ms.jpg)

### 关键画面 021

![Transformer 十年演变关键画面 021](assets/key_frames/keyframe-021-0200000ms.jpg)

### 关键画面 022

![Transformer 十年演变关键画面 022](assets/key_frames/keyframe-022-0202000ms.jpg)

### 关键画面 023

![Transformer 十年演变关键画面 023](assets/key_frames/keyframe-023-0222000ms.jpg)

### 关键画面 024

![Transformer 十年演变关键画面 024](assets/key_frames/keyframe-024-0230000ms.jpg)

## 2022 至 2024 年

FlashAttention、MQA、GQA 与 MLA 针对显存带宽和 KV Cache 压力优化注意力计算。

本节保留 13 张关键画面。


### 原文解说词（按原声逐段转写）

> 说明：内容按原声顺序完整转写；仅规范标点、英文大小写和技术名词，不做摘要改写。
>
> 能读长之后，
>
> 2022到2024年，
>
> 行业撞上了更硬的显存墙。
>
> GPU算力极强，
>
> 但显存容量和带宽涨得慢得多，
>
> 芯片常常空转着等，
>
> 数据从慢速HBM搬进来。
>
> 算子层的破局者是FlashAttention，
>
> 传统实现把完整的N×N 矩阵，
>
> 反复写回慢速HBM，
>
> 带宽瞬间堵死。
>
> 2022年的FlashAttention靠硬件IO感知，
>
> 把Q、K、V分块搬进极快的片上SRAM，
>
> 用在线Softmax边算边合并，
>
> 数学完全等价，
>
> 却从不让大矩阵落盘。
>
> 2024年的FlashAttention 3，
>
> 更是吃透了Hopper的异步搬运和FP8 低精度，
>
> 把硬件利用率拉满。
>
> 架构层则打响了KV Cache瘦身战，
>
> 自回归推理必须缓存历史词的K和V，
>
> 长文本高并发下，
>
> 轻松吃掉几十上百GB显存。
>
> 看论文里经典的对比图，
>
> 注意力头走出四级压缩阶梯。
>
> 原版MHA多头注意力每个头独享一套KV，
>
> 最胖。
>
> 2019年的MQA让全部头共用一套KV，
>
> 极省，但易掉点。
>
> 2023年的GQA分组查询，
>
> 注意力按组共享，
>
> 找到甜点，
>
> 成了LLaMA 2、LLaMA 3标配。
>
> 而2024年，
>
> DeepSeek-V2的MLA多头潜在注意力直接换维度破局，
>
> 把K和V联合压缩成极窄的低秩潜向量存进缓存。
>
> 计算时再靠矩阵吸收技巧融进查询权重，
>
> 并解耦携带位置编码的分量，
>
> 显存砍掉九成以上，
>
> 效果还能逼近甚至反超全量MHA。

### 关键画面 025

![Transformer 十年演变关键画面 025](assets/key_frames/keyframe-025-0240000ms.jpg)

### 关键画面 026

![Transformer 十年演变关键画面 026](assets/key_frames/keyframe-026-0246000ms.jpg)

### 关键画面 027

![Transformer 十年演变关键画面 027](assets/key_frames/keyframe-027-0252000ms.jpg)

### 关键画面 028

![Transformer 十年演变关键画面 028](assets/key_frames/keyframe-028-0268000ms.jpg)

### 关键画面 029

![Transformer 十年演变关键画面 029](assets/key_frames/keyframe-029-0276000ms.jpg)

### 关键画面 030

![Transformer 十年演变关键画面 030](assets/key_frames/keyframe-030-0286000ms.jpg)

### 关键画面 031

![Transformer 十年演变关键画面 031](assets/key_frames/keyframe-031-0292000ms.jpg)

### 关键画面 032

![Transformer 十年演变关键画面 032](assets/key_frames/keyframe-032-0293967ms.jpg)

### 关键画面 033

![Transformer 十年演变关键画面 033](assets/key_frames/keyframe-033-0302517ms.jpg)

### 关键画面 034

![Transformer 十年演变关键画面 034](assets/key_frames/keyframe-034-0308000ms.jpg)

### 关键画面 035

![Transformer 十年演变关键画面 035](assets/key_frames/keyframe-035-0315483ms.jpg)

### 关键画面 036

![Transformer 十年演变关键画面 036](assets/key_frames/keyframe-036-0320000ms.jpg)

### 关键画面 037

![Transformer 十年演变关键画面 037](assets/key_frames/keyframe-037-0334000ms.jpg)

## 2024 至 2025 年

稀疏 MoE 与多 Token 预测在扩大总参数量的同时控制单次计算量。

本节保留 7 张关键画面。


### 原文解说词（按原声逐段转写）

> 说明：内容按原声顺序完整转写；仅规范标点、英文大小写和技术名词，不做摘要改写。
>
> 显存喘口气后，
>
> 稠密模型的死结浮出水面，
>
> 总参数量和单次计算量是锁死的，
>
> 参数翻倍，
>
> 每吐一个词的算力成本就得翻倍。
>
> 破局方案是MoE混合专家架构，
>
> 把庞大的FFN拆成几十上百个小专家，
>
> 路由器对每个词只激活少数几个，
>
> 彻底解耦总容量和单步算力。
>
> 从2020年的GShard，
>
> 2021年的Switch Transformer，
>
> 到2023年底Mixtral点燃开源热潮，
>
> 真正把MoE打磨成工业标配的，
>
> 是2024到2025年，
>
> 以DeepSeek MoE和DeepSeek-V3为代表的三板斧。
>
> 第一，
>
> 细粒度专家加常驻共享专家，
>
> 既扩大组合空间，
>
> 又用共享专家承接通用语法，
>
> 减少重复学习。
>
> 第二，
>
> 无辅助损失负载均衡，
>
> 撤掉伤害质量的硬惩罚项，
>
> 改用动态偏置，
>
> 微调路由门槛。
>
> 第三，
>
> 引入MTP多词元预测，
>
> 一步预测后续多个词，
>
> 既加厚训练信号，
>
> 又能直接服务推理加速。
>
> 到2025年，
>
> 连长期坚持稠密的Meta，
>
> 也在LLaMA 4全面切进 MoE。
>
> 光改模型结构还不够，

### 关键画面 038

![Transformer 十年演变关键画面 038](assets/key_frames/keyframe-038-0346000ms.jpg)

### 关键画面 039

![Transformer 十年演变关键画面 039](assets/key_frames/keyframe-039-0360000ms.jpg)

### 关键画面 040

![Transformer 十年演变关键画面 040](assets/key_frames/keyframe-040-0370350ms.jpg)

### 关键画面 041

![Transformer 十年演变关键画面 041](assets/key_frames/keyframe-041-0378000ms.jpg)

### 关键画面 042

![Transformer 十年演变关键画面 042](assets/key_frames/keyframe-042-0388000ms.jpg)

### 关键画面 043

![Transformer 十年演变关键画面 043](assets/key_frames/keyframe-043-0396000ms.jpg)

### 关键画面 044

![Transformer 十年演变关键画面 044](assets/key_frames/keyframe-044-0411583ms.jpg)

## 2022 至 2026 年

连续批处理、PagedAttention、RadixAttention、Prefill Decode 分离、投机解码和量化推动推理系统演进。

本节保留 26 张关键画面。


### 原文解说词（按原声逐段转写）

> 说明：内容按原声顺序完整转写；仅规范标点、英文大小写和技术名词，不做摘要改写。
>
> 真正让大模型大规模商用落地的，
>
> 是2022到2026年同样剧烈的推理端系统革命。
>
> 第一刀砍向显存碎片与调度。
>
> 早期静态批处理要等一批里最长那条回复说完才放人，
>
> 还会给每条请求预划死一大块连续KV显存，
>
> 一半以上空间白白闲置。
>
> 2022年的连续批处理改成词元级随时插队，
>
> 紧接着2023年vLLM论文提出PagedAttention，
>
> 把操作系统的虚拟内存分页搬进GPU，
>
> 将KV Cache切成固定小块按需分配，几乎消灭碎片浪费。
>
> 同年底，SGLang的RadixAttention更进一步，
>
> 用基数树管理缓存，
>
> 让多轮对话和系统提示词自动复用公共前缀，
>
> 大幅砍掉重复预填充。
>
> 第二刀砍向阶段互相拖累。
>
> 大模型推理天然裂成两半：
>
> Prefill 预填充并行吞下整段输入，吃的是算力；
>
> Decode 解码逐词生成，
>
> 卡的是显存带宽。
>
> 混在同一张卡上，
>
> 一个长输入就会把所有正在吐字的用户瞬间卡住。
>
> 2024年以DistServe为代表的PD分离架构，
>
> 直接把预填充和解码拆到不同GPU集群各司其职，
>
> 首字延迟和吐字速度双双稳住。
>
> 第三刀，
>
> 打破自回归的一次一词魔咒，
>
> 就是投机解码与低比特量化。
>
> 投机解码用极小的草稿模型，
>
> 或者模型自带的MTP头，
>
> 一口气先猜出好几个词，
>
> 再让大模型单次并行验证，
>
> 数学输出，
>
> 分布完全等价，
>
> 却把带宽受限的逐词解码，
>
> 变成算力友好的批量验证，
>
> 速度成倍提升。
>
> 再加上从INT8，
>
> INT4一路演进到Hopper与Blackwell世代的原生FP8乃至FP4量化。
>
> 推理端把每百万词元的成本硬生生打下了两个数量级。
>
> 模型算子，
>
> 显存与推理系统全都逼近极限后，
>
> 2025到2026年，
>
> 前沿架构开始直接改造Transformer十年未动的三块底层地基。
>
> 第一块，
>
> 直面自注意力最顽固的O(N²)复杂度魔咒。
>
> 智能体和代码库任务动辄上百万词元，
>
> 层层两两互看，
>
> 终究扛不住。
>
> 工业界跑出两条路线，
>
> 一条是混合线性注意力。
>
> 继MiniMax-01用Lightning Attention验证超大规模可行性后，
>
> Qwen3-Next与Qwen3.5把3比1混合结构推成新范式。
>
> 每四层里三层用Gated DeltaNet线性注意力，
>
> 把历史压进固定状态矩阵，
>
> 以 O(N) 高速推进，
>
> 第四层插一层全注意力，
>
> 负责精准回查。
>
> 随后，
>
> Kimi Linear推出KDA，
>
> 把衰减门细化到每个特征通道，
>
> 超长文解码提速数倍。
>
> 同期，
>
> LLaMA 4则用交错的iRoPE，
>
> 把局部窗口和无位置编码的全局层交替排布，
>
> 分摊长文负担。
>
> 另一条是动态稀疏注意力，
>
> 2025年底DeepSeek V3.2引入的DSA，
>
> 在词元维度动态挑出最相关的历史块去算注意力，
>
> 把长文计算开销同样压向近线性。
>
> 第二块地基动到注意力输出本身，
>
> Gated Attention，
>
> 门控注意力。
>
> 千问团队凭它在NeurIPS 2025斩获最佳论文，
>
> 只需在点积注意力输出后，
>
> 加一道依赖查询的Sigmoid门控，
>
> 就注入了稀疏非线性过滤，
>
> 一举根治困扰多年的注意力汇聚与极端激活尖峰。
>
> 第三块，
>
> 更是直接动到十年未改的残差流与静态记忆。
>
> 2025年底DeepSeek提出mHC 流形约束超连接，
>
> 把单车道残差拓宽为多通道交互，
>
> 同时用双随机矩阵流形约束锁死信号增益，
>
> 让更宽的残差高速路也能稳稳训到万亿级。
>
> 紧接着，
>
> 2026年初的Engram条件记忆开辟了MoE之外的第二条稀疏轴，
>
> 把人名、事实和固定搭配剥离进O(1) 可扩展查表记忆，
>
> 甚至卸载到主机内存，
>
> 把宝贵的GPU算力真正腾给深层推理。
>
> 把2017到2026年串成一条线，

### 关键画面 045

![Transformer 十年演变关键画面 045](assets/key_frames/keyframe-045-0418000ms.jpg)

### 关键画面 046

![Transformer 十年演变关键画面 046](assets/key_frames/keyframe-046-0422000ms.jpg)

### 关键画面 047

![Transformer 十年演变关键画面 047](assets/key_frames/keyframe-047-0432000ms.jpg)

### 关键画面 048

![Transformer 十年演变关键画面 048](assets/key_frames/keyframe-048-0452000ms.jpg)

### 关键画面 049

![Transformer 十年演变关键画面 049](assets/key_frames/keyframe-049-0462000ms.jpg)

### 关键画面 050

![Transformer 十年演变关键画面 050](assets/key_frames/keyframe-050-0474000ms.jpg)

### 关键画面 051

![Transformer 十年演变关键画面 051](assets/key_frames/keyframe-051-0480000ms.jpg)

### 关键画面 052

![Transformer 十年演变关键画面 052](assets/key_frames/keyframe-052-0488250ms.jpg)

### 关键画面 053

![Transformer 十年演变关键画面 053](assets/key_frames/keyframe-053-0496000ms.jpg)

### 关键画面 054

![Transformer 十年演变关键画面 054](assets/key_frames/keyframe-054-0506000ms.jpg)

### 关键画面 055

![Transformer 十年演变关键画面 055](assets/key_frames/keyframe-055-0525183ms.jpg)

### 关键画面 056

![Transformer 十年演变关键画面 056](assets/key_frames/keyframe-056-0536000ms.jpg)

### 关键画面 057

![Transformer 十年演变关键画面 057](assets/key_frames/keyframe-057-0546000ms.jpg)

### 关键画面 058

![Transformer 十年演变关键画面 058](assets/key_frames/keyframe-058-0552000ms.jpg)

### 关键画面 059

![Transformer 十年演变关键画面 059](assets/key_frames/keyframe-059-0560000ms.jpg)

### 关键画面 060

![Transformer 十年演变关键画面 060](assets/key_frames/keyframe-060-0562917ms.jpg)

### 关键画面 061

![Transformer 十年演变关键画面 061](assets/key_frames/keyframe-061-0572000ms.jpg)

### 关键画面 062

![Transformer 十年演变关键画面 062](assets/key_frames/keyframe-062-0586000ms.jpg)

### 关键画面 063

![Transformer 十年演变关键画面 063](assets/key_frames/keyframe-063-0596000ms.jpg)

### 关键画面 064

![Transformer 十年演变关键画面 064](assets/key_frames/keyframe-064-0596250ms.jpg)

### 关键画面 065

![Transformer 十年演变关键画面 065](assets/key_frames/keyframe-065-0602000ms.jpg)

### 关键画面 066

![Transformer 十年演变关键画面 066](assets/key_frames/keyframe-066-0616000ms.jpg)

### 关键画面 067

![Transformer 十年演变关键画面 067](assets/key_frames/keyframe-067-0632000ms.jpg)

### 关键画面 068

![Transformer 十年演变关键画面 068](assets/key_frames/keyframe-068-0642000ms.jpg)

### 关键画面 069

![Transformer 十年演变关键画面 069](assets/key_frames/keyframe-069-0658000ms.jpg)

### 关键画面 070

![Transformer 十年演变关键画面 070](assets/key_frames/keyframe-070-0676617ms.jpg)

## 结语

混合线性注意力、DSA、Gated Attention、mHC 与 Engram 展示下一阶段的架构方向。

本节保留 5 张关键画面。


### 原文解说词（按原声逐段转写）

> 说明：内容按原声顺序完整转写；仅规范标点、英文大小写和技术名词，不做摘要改写。
>
> 双塔变单塔，
>
> Post-Norm变Pre-Norm，
>
> 三件套换血，
>
> MHA进化到GQA、MLA，混合线性与动态稀疏，
>
> 稠密前馈变细粒度MoE，
>
> 推理端叠满分页缓存，
>
> PD分离，
>
> 投机解码与低比特量化。
>
> 到今天，
>
> 连门控注意力，
>
> 多通道残差和条件查表记忆都已经登场。
>
> 零件几乎全换了，
>
> 为什么它还叫Transformer？
>
> 因为最底层的两个信仰十年没变，
>
> 极致的硬件并行友好性，
>
> 以及在序列里动态路由信息的统一框架。
>
> 过去十年的所有进化，
>
> 都是在表达力、
>
> 显存带宽、
>
> 计算复杂度和训练稳定性之间，
>
> 把工程边界一寸一寸往外推。
>
> 站在2026年往后看，
>
> 当记忆、
>
> 检索和推理被拆得越来越干净，
>
> 大模型架构的下一场大戏才刚刚开始。

### 关键画面 071

![Transformer 十年演变关键画面 071](assets/key_frames/keyframe-071-0700000ms.jpg)

### 关键画面 072

![Transformer 十年演变关键画面 072](assets/key_frames/keyframe-072-0704000ms.jpg)

### 关键画面 073

![Transformer 十年演变关键画面 073](assets/key_frames/keyframe-073-0716000ms.jpg)

### 关键画面 074

![Transformer 十年演变关键画面 074](assets/key_frames/keyframe-074-0726000ms.jpg)

### 关键画面 075

![Transformer 十年演变关键画面 075](assets/key_frames/keyframe-075-0737067ms.jpg)
