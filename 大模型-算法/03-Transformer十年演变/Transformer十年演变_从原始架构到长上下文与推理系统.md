# Transformer 十年演变：从原始架构到长上下文与推理系统

原始 Transformer 是为机器翻译设计的双塔模型；现代大语言模型通常在一条因果序列里继续生成。十年的变化不只是换零件，而是不断解决三个问题：**单层怎么算、历史怎么存和读、多个请求怎样共享硬件**。阅读下面的图时，先识别每项改动作用在哪一层，再看它节省了哪笔开销。

![原版与现代模块对照](assets/key_frames/keyframe-002-0022000ms.jpg)

左图把源句编码与目标句生成分开；右图把归一化、注意力和前馈块组织进现代语言模型。右图展示一种常见组合，不代表所有模型都采用同一套架构。

<details>
<summary>发展路线与整体对照</summary>

![封面与时间范围](assets/key_frames/keyframe-001-0000000ms.jpg)

![序列位置之间的信息交互](assets/key_frames/keyframe-003-0032000ms.jpg)

![六类瓶颈](assets/key_frames/keyframe-004-0040000ms.jpg)

</details>

## 一、架构骨架与深层训练

### Encoder–Decoder、BERT、GPT 与 T5

![编码器与解码器的数据流](assets/key_frames/keyframe-008-0063600ms.jpg)

![BERT、GPT 与 T5 的选型](assets/key_frames/keyframe-009-0080000ms.jpg)

沿第一张图从输入走：编码器可以读取完整源句；解码器对已生成的译文做因果自注意力，再通过交叉注意力读取源句表示。前者决定目标前缀如何接续，后者提供翻译条件。BERT 复用双向编码思路；GPT 的 Decoder-only 去掉独立编码器及交叉注意力；T5 保留双塔，把多种任务统一成文本到文本。

![因果语言模型的训练方式](assets/key_frames/keyframe-010-0100000ms.jpg)

用 Decoder-only 做问答时，可以把问题与答案串在一起。训练时，由于正确前缀已知，可以并行计算各位置的下一词元损失；生成时必须先得到上一步输出再走下一步。指令微调还可能屏蔽提示词的损失，所以不能把训练方式理解成每个输入词元都直接提供监督。GPT-3 验证了规模化因果语言模型的上下文学习能力，而不是证明其他骨架不能扩展。

<details>
<summary>早期双塔和两类训练问题</summary>

![早期发展阶段](assets/key_frames/keyframe-005-0042867ms.jpg)

![架构选型与深层训练](assets/key_frames/keyframe-006-0052783ms.jpg)

![原始双塔结构](assets/key_frames/keyframe-007-0056383ms.jpg)

</details>

### Post-Norm 与 Pre-Norm

![Post-Norm 的残差路径](assets/key_frames/keyframe-013-0116000ms.jpg)

![Pre-Norm 的残差路径](assets/key_frames/keyframe-014-0126000ms.jpg)

记子层为 $F$、归一化为 $N$。Post-Norm 是 $N(x+F(x))$：图中两个分支先合并，连原输入也要经过归一化。Pre-Norm 是 $x+F(N(x))$：沿图里的直线可从输入直接到加法节点，归一化只处理子层支路。反向传播因此多了一条不经过子层和归一化的恒等梯度分量，解释了它为何常让深层训练更容易。这不保证任意深度都稳定，也不意味着可以一概取消 warm-up。

![残差直通与支路计算](assets/key_frames/keyframe-015-0130000ms.jpg)
<details>
<summary>深层堆叠和归一化位置对照</summary>

![深层网络的结构差异](assets/key_frames/keyframe-011-0106000ms.jpg)

![归一化位置迁移](assets/key_frames/keyframe-012-0108883ms.jpg)

</details>

## 二、单层内部：RMSNorm、SwiGLU 与 RoPE

![三类组件的替换](assets/key_frames/keyframe-016-0148000ms.jpg)

![LayerNorm 和 RMSNorm 的统计区别](assets/key_frames/keyframe-017-0164000ms.jpg)

LayerNorm 先减均值、再按标准差缩放。RMSNorm 不做中心化，直接用 $\sqrt{\operatorname{mean}(x_i^2)+\epsilon}$ 缩放，再乘可学习增益。给一组输入每一项都加同一个常数，LayerNorm 的中心化会抵消这个偏移，RMSNorm 不会；两者并非数学等价。**Pre-Norm 说放在哪里，RMSNorm 说怎样算。**

![SwiGLU 的两条支路](assets/key_frames/keyframe-019-0180000ms.jpg)

![相近参数预算下的 FFN 宽度](assets/key_frames/keyframe-020-0190000ms.jpg)

在 SwiGLU 图中追踪两条支路：一路投影后用 SiLU 生成门值，另一路保留线性特征；逐元素相乘后，再投影回模型宽度。门随输入改变，不是静态剪枝。普通 FFN 的两张矩阵若中间宽度为 $4d$，共有约 $8d^2$ 个参数；门控 FFN 有三张矩阵，把中间宽度取到约 $8d/3$ 可使预算相近。实际宽度还要满足硬件对齐。

<details>
<summary>传统前馈计算对照</summary>

![普通 FFN 的升维和降维](assets/key_frames/keyframe-018-0166567ms.jpg)

</details>

![RoPE 下 Q 与 K 的相对旋转](assets/key_frames/keyframe-023-0222000ms.jpg)

RoPE 对 Q、K 的特征分对做二维旋转。查询位置为 $m$、键位置为 $n$ 时，点积中旋转部分是 $R_m^\top R_n=R_{n-m}$：位置因素依赖相对位移，却不抹去 Q、K 的内容。YaRN 等方法可以调整旋转频率或幅度；支持更长输入不等同于模型能可靠召回其中的信息。

![点积前控制 Q、K 的尺度](assets/key_frames/keyframe-024-0230000ms.jpg)

QK-Norm 是另一项改动：在点积前限制 Q、K 的尺度，避免分数随向量幅度变得过大。它不负责位置编码，也不同于注意力聚合后的输出门控。

<details>
<summary>加法式位置编码与打分对照</summary>

![绝对位置向量加入输入](assets/key_frames/keyframe-021-0200000ms.jpg)

![位置机制改变注意力打分](assets/key_frames/keyframe-022-0202000ms.jpg)

</details>

## 三、显存账本：FlashAttention 与 KV Cache

### FlashAttention 省的是搬运

![片上存储与 HBM 之间的搬运](assets/key_frames/keyframe-026-0246000ms.jpg)

![分块计算与在线 Softmax](assets/key_frames/keyframe-028-0268000ms.jpg)

![FlashAttention-3 的流水与低精度](assets/key_frames/keyframe-029-0276000ms.jpg)

朴素实现可能把整张注意力分数与概率矩阵写回 HBM。FlashAttention 把 Q、K、V 分块放进较快的片上存储，按行更新最大值、指数和、加权和，最后合并 Softmax 输出，不必物化整张分数矩阵。它仍计算稠密注意力，没有消除随长度平方增长的两两交互。FlashAttention-3 的异步流水和低精度路径是进一步的硬件优化；低精度结果不应理解为与高精度逐位相同。

<details>
<summary>显存瓶颈和分块原理补图</summary>

![训练和长序列带来的显存压力](assets/key_frames/keyframe-025-0240000ms.jpg)

![FlashAttention 的分块流程](assets/key_frames/keyframe-027-0252000ms.jpg)

</details>

### MHA、MQA、GQA 与 MLA 省的是历史状态

![生成过程中 KV Cache 的增长](assets/key_frames/keyframe-031-0292000ms.jpg)

![MHA、GQA、MQA 的映射总览](assets/key_frames/keyframe-032-0293967ms.jpg)

图中每条 Q 到 KV 的连线代表读哪个 KV 头：MHA 每个查询头有独立 KV，MQA 所有查询头共用一套，GQA 每组共用一套。举例：32 个查询头、8 个 KV 头的 GQA，在其他条件相同的情况下，KV 张量是 MHA 的四分之一；MQA 是三十二分之一。这里算的是 KV 张量，不是包含模型权重等开销的总显存。

![引入低秩潜向量的 MLA](assets/key_frames/keyframe-036-0320000ms.jpg)

![联合压缩、矩阵吸收与位置分量](assets/key_frames/keyframe-037-0334000ms.jpg)

MLA 改变的不是共享组数：它把内容 K、V 的共同信息存为低维潜向量，解码时通过矩阵吸收调整查询或输出侧计算，避免显式恢复全部历史的逐头 K、V。携带 RoPE 的键分量另外处理。缓存能省多少，要看模型形状、缓存精度和比较基线。

<details>
<summary>KV Cache 数据流和三种共享粒度</summary>

![历史 K、V 的初始存放](assets/key_frames/keyframe-030-0286000ms.jpg)

![MHA 为每个头保留独立 KV](assets/key_frames/keyframe-033-0302517ms.jpg)

![MQA 的全局 KV 共享](assets/key_frames/keyframe-034-0308000ms.jpg)

![GQA 的组内 KV 共享](assets/key_frames/keyframe-035-0315483ms.jpg)

</details>

## 四、MoE 与 MTP：改变每个词元的计算与监督

![所有词元共用同一稠密 FFN](assets/key_frames/keyframe-038-0346000ms.jpg)

![路由器选择少数专家](assets/key_frames/keyframe-039-0360000ms.jpg)

左图中的每个词元都走相同 FFN；右图中的路由器只为当前词元执行少数专家。若 64 个同规格路由专家只选 2 个，执行的是这 2 个的专家计算，剩下的权重却仍要存储。评估吞吐还要计入共享专家、调度与跨卡通信，不能把激活专家的比例当作速度倍率。

![路由专家与共享专家](assets/key_frames/keyframe-042-0388000ms.jpg)

![负载反馈与动态路由偏置](assets/key_frames/keyframe-043-0396000ms.jpg)

把专家切细，可以让少量激活专家组合出更多路径；共享专家则为所有词元提供公共处理。如果请求同时涌入同一专家，最忙的设备仍会拖住整层。DeepSeek-V3 用随负载调整的路由偏置缓解这一问题；这不等于其训练配方里完全没有任何辅助约束。

![多词元预测分支](assets/key_frames/keyframe-044-0411583ms.jpg)

多词元预测（MTP）不是专家路由。主任务仍然预测下一个词元，附加模块也学习预测更后面的位置，为训练提供更多信号。推理可以用这些候选作草稿，但需要目标模型验证；增加预测头不会自动消除自回归依赖。

<details>
<summary>从 GShard、Switch 到现代 MoE 的结构对照</summary>

![从 GShard 到细粒度专家](assets/key_frames/keyframe-040-0370350ms.jpg)

![代表性 MoE 结构](assets/key_frames/keyframe-041-0378000ms.jpg)

</details>

## 五、推理服务：在请求之间调度计算和内存

![连续批处理替代整批等待](assets/key_frames/keyframe-047-0432000ms.jpg)

![PagedAttention 的物理块映射](assets/key_frames/keyframe-048-0452000ms.jpg)

![RadixAttention 的前缀树](assets/key_frames/keyframe-049-0462000ms.jpg)

假设 A 先完成、B 还在输出、C 刚到达：**连续批处理**让 C 在后续迭代加入；**PagedAttention**让 C 的连续逻辑词元映射到分散的物理 KV 块，存储按需分配；**RadixAttention**让 C 与其他请求在前缀一致且缓存兼容时复用已算好的 KV。三个机制分别解决调度、分配和复用，文本主题相似并不构成复用条件。

<details>
<summary>推理服务的整体路线</summary>

![模型优化延伸到推理服务](assets/key_frames/keyframe-045-0418000ms.jpg)

![多条服务优化路线](assets/key_frames/keyframe-046-0422000ms.jpg)

</details>

![预填充与解码的资源差异](assets/key_frames/keyframe-051-0480000ms.jpg)

![混跑时长输入干扰解码](assets/key_frames/keyframe-052-0488250ms.jpg)

![DistServe 分离资源池](assets/key_frames/keyframe-053-0496000ms.jpg)

Prefill 通常能一起处理多个输入位置；Decode 在单个请求中逐步推进，还要反复读权重和历史 KV，往往更受带宽约束。混跑时，一个大 Prefill 可能拖慢其他请求的词间速度。DistServe 把两阶段放进不同资源池，可分别针对首词元延迟和词间延迟配置，但还要付出 KV 传输成本并平衡两池负载，是否改善取决于真实流量。

<details>
<summary>预填充建立缓存的过程</summary>

![预填充处理输入](assets/key_frames/keyframe-050-0474000ms.jpg)

</details>

![草稿词元与目标模型验证](assets/key_frames/keyframe-055-0525183ms.jpg)

![不同低精度格式](assets/key_frames/keyframe-056-0536000ms.jpg)

投机解码先用小模型或 MTP 模块提议若干词元，再由目标模型批量计算这些位置的分数，接受合规的前缀并处理拒绝点。只有采用正确的接受与修正规则，才保持目标采样分布；提速取决于草稿成本与接受率。量化是另一条路线：降低权重、激活或 KV 的表示精度来减少容量与带宽开销。更低比特不保证跑得更快，还要看算子支持、精度误差和硬件。

<details>
<summary>投机解码与量化的分工</summary>

![投机解码和量化解决不同问题](assets/key_frames/keyframe-054-0506000ms.jpg)

</details>

## 六、长上下文：怎样读历史，又怎样让信息流动

### 递推状态、局部窗口和动态稀疏

![全注意力形成大量位置对](assets/key_frames/keyframe-059-0560000ms.jpg)

![线性递推与动态稀疏](assets/key_frames/keyframe-060-0562917ms.jpg)

![Qwen 混合线性与全注意力层](assets/key_frames/keyframe-062-0586000ms.jpg)

![Kimi Linear 的细粒度状态衰减](assets/key_frames/keyframe-063-0596000ms.jpg)

![Llama 4 交错安排局部与全局层](assets/key_frames/keyframe-065-0602000ms.jpg)

全注意力要处理大量位置对。**线性递推**把历史压进固定形状的状态，下一词元读取并更新这个状态；这类层不需要为每个历史词元保留独立 KV，但不能像全注意力那样直接回查任意位置。MiniMax-01、Qwen3-Next、Kimi Linear 采用不同的递推机制；Qwen 的混合结构仍包含全注意力层，不能将整个模型的算量都视为线性。**局部窗口**保留窗口内的词元并按需读取，Llama 4 的局部与全局层交错也不等于线性状态递推。

![DSA 的索引与细粒度选择](assets/key_frames/keyframe-066-0616000ms.jpg)

**动态稀疏**保留可选的历史条目。DeepSeek-V3.2 的 DSA 先为可见历史词元打索引分，再让主注意力访问 Top-K。省下来的是主注意力读的条目数，索引评分与选择自身仍有成本，不能直接说整个注意力严格线性。它可以与 MLA 同时使用：MLA 管每条记多宽，DSA 管这一轮读哪些条。

<details>
<summary>长上下文背景与状态更新</summary>

![长上下文和新架构的共同背景](assets/key_frames/keyframe-057-0546000ms.jpg)

![对注意力、残差和记忆的改造](assets/key_frames/keyframe-058-0552000ms.jpg)

![MiniMax-01 的 Lightning Attention](assets/key_frames/keyframe-061-0572000ms.jpg)

![KDA 的状态更新示意](assets/key_frames/keyframe-064-0596250ms.jpg)

</details>

### 门控注意力、mHC 和 Engram

![注意力输出后的门控](assets/key_frames/keyframe-067-0632000ms.jpg)

注意力权重决定读哪些位置，输出端的 Sigmoid 门决定已经读到的信息有多少传给后续层。例如聚合结果的两个通道都是 2，乘以 0.1 和 0.9 后变成 0.2 与 1.8。实验观察到的注意力汇聚或异常激活缓解，应限定在论文的设置；它与点积前控制尺度的 QK-Norm 不同。

![从单条残差流到多流交互](assets/key_frames/keyframe-068-0642000ms.jpg)

![mHC 约束多路残差混合](assets/key_frames/keyframe-069-0658000ms.jpg)

mHC 把单条残差流扩为多条，并约束残差混合矩阵近似双随机，即元素非负、各行各列之和接近 1。看图时重点是多条流之间重复混合的矩阵，不是把整个子层变为恒等映射。约束的目的，是让跨多层的信号混合更可控，减少无约束混合反复放大或削弱信号的风险。

![Engram 增加条件查表路径](assets/key_frames/keyframe-070-0676617ms.jpg)

Engram 根据局部词元组合构造索引，查到可学习的向量，再结合上下文使用。MoE 选择要执行的专家，Engram 选择要读的参数表项；二者都是条件访问，但节省的不是同一笔开销。查表不会遍历整张表，却仍受容量、带宽、冲突与上下文过滤影响，也不等于用显式知识库替代注意力。

## 七、读新架构时，先找到瓶颈在哪一层

![Transformer 十年技术路线](assets/key_frames/keyframe-071-0700000ms.jpg)

![稳定性、容量和成本的取舍](assets/key_frames/keyframe-074-0726000ms.jpg)

![记忆、检索与推理的进一步分工](assets/key_frames/keyframe-075-0737067ms.jpg)

如果长输入打断其他请求的输出，先检查调度和 Prefill 干扰；如果显存主要被历史状态吃掉，看 KV 头数、缓存形状与精度；如果长序列算量本身过高，再比较窗口、递推和稀疏选择。当一项优化宣称“更快”，进一步问它比较的是吞吐、首词元延迟、词间延迟，还是单个算子的耗时。这个区分比记住每个模型的组件清单更有用。

<details>
<summary>架构名称背后的共同原则</summary>

![变化之外的核心结构](assets/key_frames/keyframe-072-0704000ms.jpg)

![并行计算与序列信息交互](assets/key_frames/keyframe-073-0716000ms.jpg)

</details>
