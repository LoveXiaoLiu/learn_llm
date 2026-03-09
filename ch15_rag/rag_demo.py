"""
第15章 RAG 检索增强生成 —— 完整 RAG 实现
运行方式: python rag_demo.py

本脚本覆盖:
- 文档分块
- 简单的向量检索（不依赖外部向量数据库）
- Prompt 构建
- 完整 RAG 流水线

仅依赖 PyTorch，不需要 LangChain 等额外框架
"""

import torch
import torch.nn.functional as F
import math
import re


class SimpleEmbedder:
    """
    简单的文本嵌入器（用于演示）

    实际应用中应使用:
    - sentence-transformers
    - OpenAI Embeddings
    - BGE / E5 等中文嵌入模型
    """

    def __init__(self, dim=64):
        self.dim = dim

    def encode(self, text: str) -> torch.Tensor:
        """基于字符哈希的简单嵌入（仅用于演示）"""
        torch.manual_seed(hash(text) % (2**31))
        return F.normalize(torch.randn(self.dim), dim=0)

    def encode_batch(self, texts: list[str]) -> torch.Tensor:
        return torch.stack([self.encode(t) for t in texts])


class SimpleVectorDB:
    """简单的向量数据库"""

    def __init__(self, embedder):
        self.embedder = embedder
        self.documents = []
        self.embeddings = None

    def add_documents(self, docs: list[str]):
        self.documents.extend(docs)
        self.embeddings = self.embedder.encode_batch(self.documents)

    def search(self, query: str, top_k: int = 3) -> list[tuple[str, float]]:
        query_emb = self.embedder.encode(query)
        similarities = F.cosine_similarity(
            query_emb.unsqueeze(0), self.embeddings, dim=1
        )
        top_indices = similarities.argsort(descending=True)[:top_k]
        results = [
            (self.documents[i], similarities[i].item())
            for i in top_indices
        ]
        return results


def chunk_text(text: str, chunk_size: int = 200, overlap: int = 50) -> list[str]:
    """
    文本分块

    Args:
        text: 输入文本
        chunk_size: 每块的字符数
        overlap: 相邻块的重叠字符数
    """
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk.strip())
        start += chunk_size - overlap
    return chunks


def build_rag_prompt(question: str, context_docs: list[str]) -> str:
    """构建 RAG Prompt"""
    context = "\n\n".join([f"[参考{i+1}] {doc}" for i, doc in enumerate(context_docs)])

    prompt = f"""请根据以下参考资料回答用户的问题。如果参考资料中没有相关信息，请说明"根据提供的资料无法回答"。

参考资料:
{context}

用户问题: {question}

回答:"""
    return prompt


def rag_demo():
    """完整的 RAG 流水线演示"""
    print("=" * 60)
    print("15.5 完整 RAG 流水线")
    print("=" * 60)

    # 模拟知识库文档
    knowledge_base = [
        "Transformer 是一种基于注意力机制的神经网络架构，由 Google 在 2017 年的论文"
        "《Attention Is All You Need》中提出。它完全摒弃了传统的 RNN 结构。",

        "自注意力机制（Self-Attention）允许序列中的每个元素关注到其他所有元素。"
        "其计算公式为 Attention(Q,K,V) = softmax(QK^T/√d_k)V。",

        "BERT 是一种基于 Transformer 编码器的预训练模型，由 Google 在 2018 年提出。"
        "它使用掩码语言模型（MLM）和下一句预测（NSP）两个预训练任务。",

        "GPT 系列是基于 Transformer 解码器的自回归语言模型。GPT-1 于 2018 年发布，"
        "之后的 GPT-2、GPT-3、GPT-4 不断扩大模型规模和训练数据。",

        "LoRA（Low-Rank Adaptation）是一种参数高效微调方法，通过在原始权重旁边添加"
        "低秩矩阵来实现微调，只需要训练约 0.1% 的参数。",

        "RoPE（旋转位置编码）是由苏剑林提出的位置编码方法。它通过旋转向量来编码位置信息，"
        "具有相对位置感知和长度外推的优势。LLaMA 和 Qwen 都使用 RoPE。",

        "KV Cache 是大模型推理中的重要优化技术。在自回归生成时，缓存历史的 Key 和 Value，"
        "避免重复计算，可以将推理速度提升约 10 倍。",

        "Flash Attention 是一种高效的注意力计算实现，通过分块计算和利用 GPU 的 SRAM "
        "来减少内存访问，将注意力计算从 O(n²) 内存降低到 O(n)。",
    ]

    # Step 1: 构建向量数据库
    print(f"\n  Step 1: 构建向量数据库")
    embedder = SimpleEmbedder(dim=64)
    db = SimpleVectorDB(embedder)
    db.add_documents(knowledge_base)
    print(f"  已索引 {len(knowledge_base)} 个文档")

    # Step 2: 查询
    questions = [
        "什么是 Transformer？",
        "LoRA 微调的原理是什么？",
        "如何加速大模型推理？",
    ]

    for question in questions:
        print(f"\n  {'='*50}")
        print(f"  问题: {question}")

        # Step 3: 检索
        results = db.search(question, top_k=2)
        print(f"\n  检索到的相关文档:")
        for doc, score in results:
            print(f"    [相似度={score:.3f}] {doc[:60]}...")

        # Step 4: 构建 Prompt
        context_docs = [doc for doc, _ in results]
        prompt = build_rag_prompt(question, context_docs)
        print(f"\n  构建的 Prompt 长度: {len(prompt)} 字符")
        print(f"  Prompt 预览:")
        print(f"  {prompt[:200]}...")

    print(f"\n💡 RAG 的核心优势:")
    print(f"   1. 减少幻觉: 模型基于检索到的真实文档回答")
    print(f"   2. 知识更新: 只需更新知识库，无需重新训练模型")
    print(f"   3. 可追溯: 可以标注回答基于哪些参考资料")
    print()


def main():
    print("╔══════════════════════════════════════════════════════════╗")
    print("║     第15章 RAG 检索增强生成                               ║")
    print("║     让大模型检索知识库回答问题                             ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    rag_demo()

    print("=" * 60)
    print("✅ RAG 演示完成！")
    print("   下一章: 第16章 Agent 智能体")
    print("=" * 60)


if __name__ == "__main__":
    main()
