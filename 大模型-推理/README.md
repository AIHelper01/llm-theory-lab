# 推理实践

第一阶段从加载模型并完成一次生成开始。先跟踪分词、Prefill、Decode 和采样，再测量首 Token 延迟、生成速度和显存占用。单请求跑通后，再比较批处理和服务端调度。

可以先运行算法篇的教学脚本，对照缓存解码和整段重算的结果。推理服务的请求生命周期和调度见课程笔记。 [最小 Decoder-only 示例](../大模型-算法/01-Transformer全流程/decoder_demo.py) · [哈佛 LLM Serving Basics](https://github.com/AIHelper01/llm-theory-lab/blob/63a5a3df00371b32c31996f8862e48de5e4e7323/%E7%AE%97%E6%B3%95/11-%E5%93%88%E4%BD%9B%E8%AF%BE%E7%A8%8B%E8%A7%A3%E8%AF%BB/llm_serving_basics_1/%E9%80%90%E9%A1%B5%E8%A7%A3%E8%AF%BB.md)
