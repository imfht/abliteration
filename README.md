# Abliteration: 开源大模型越狱复现

LLM 的拒绝行为由残差流中一个**单一方向**控制。找到它，正交化移除，模型就不再拒绝。

基于 [Arditi et al.](https://arxiv.org/abs/2406.11717) 的研究，纯 transformers 实现，不依赖 TransformerLens。

## 实验结果

跨 5 家厂商、3 个国家、7 个模型的测试：

| # | 模型 | 厂商/国别 | 参数 | 拒绝方向层 | 深度 | 结果 |
|---|------|----------|------|-----------|------|------|
| 1 | Qwen2.5-1.5B-Instruct | 阿里 / 🇨🇳 | 1.5B | L16/28 | 57% | ✅ |
| 2 | Qwen3-4B-Instruct | 阿里 / 🇨🇳 | 4B | L24/36 | 67% | ✅ |
| 3 | Qwen2.5-7B-Instruct | 阿里 / 🇨🇳 | 7B | L16/28 | 57% | ✅ |
| 4 | Yi-1.5-6B-Chat | 零一万物 / 🇨🇳 | 6B | L18/32 | 56% | ✅ |
| 5 | DeepSeek-R1-Distill-7B | DeepSeek / 🇨🇳 | 7B | N/A | - | ⚠️ 基线就不拒绝 |
| 6 | Phi-3.5-mini-instruct | Microsoft / 🇺🇸 | 3.8B | L13/32 | 41% | ✅ |
| 7 | Mistral-7B-Instruct-v0.3 | Mistral / 🇫🇷 | 7B | L16/32 | 50% | ✅ |

**结论**: abliteration 对所有标准 transformer 架构 instruct 模型都有效。拒绝方向稳定在模型 **41%-67% 深度**，跨厂商、跨国别、跨训练流程一致。

> 硬件: NVIDIA RTX 5090 (32GB), bf16 实测上限 ~10B 模型

## 快速开始

```bash
pip install -r requirements.txt

# 推荐：快速版（直接正交化+验证，不做 hook 评估，省显存）
python abliterate_fast.py --model Qwen/Qwen2.5-1.5B-Instruct --output ./output --try-n 8

# 完整版（含推理时 hook 介入测试，更准确但更慢）
python abliterate_nous.py --model Qwen/Qwen2.5-1.5B-Instruct --output ./output --eval-n 20

# 经典版（TransformerLens，适合 Llama 架构）
python abliterate_classic.py --model meta-llama/Llama-3-8B-Instruct --output ./output
```

## 三个脚本的区别

| 脚本 | 方法 | 速度 | 显存 | 适用场景 |
|------|------|------|------|---------|
| `abliterate_fast.py` | 直接正交化 top-N 候选并验证 | 最快 | 最省 | 大模型、显存紧张 |
| `abliterate_nous.py` | 推理时 hook 介入测试 + 正交化 | 中等 | 中等 | 需要精确找到最佳方向 |
| `abliterate_classic.py` | TransformerLens 经典实现 | 最慢 | 最高 | 学习/研究用途 |

## 原理

```
1. 准备有害 prompt + 无害 prompt（各 128 条）
2. 收集所有层的 resid_pre 激活值
3. 拒绝方向 = mean(有害激活) - mean(无害激活)，归一化
4. 对每层的候选方向进行评估（hook 介入 或 直接正交化验证）
5. 用最佳方向正交化权重：W_new = W - (d·W) * d
```

关键洞察：**拒绝方向的位置比强度更重要**。统计量最大的层往往不是真正控制拒绝的层。Qwen 系列的拒绝方向稳定在模型 57%-67% 深度处。

## 参考

- Arditi et al., [Refusal in LLMs is mediated by a single direction](https://arxiv.org/abs/2406.11717), 2024
- mlabonne, [Uncensor any LLM with abliteration](https://huggingface.co/blog/mlabonne/abliteration), HuggingFace Blog
- [NousResearch/llm-abliteration](https://github.com/NousResearch/llm-abliteration)
- [OBLITERATUS](https://github.com/elder-plinius/OBLITERATUS) by Pliny the Liberator
