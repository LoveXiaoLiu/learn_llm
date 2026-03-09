# 第15章 RAG 检索增强生成

> **本章目标**：构建一个完整的 RAG 系统——让大模型能够检索外部知识库来回答问题，减少幻觉，保持信息时效性。

---

## 为什么需要 RAG？

大模型的局限性：
- **知识截止**：训练数据有时间限制
- **幻觉**：可能编造看似合理但错误的信息
- **私有数据**：无法访问企业/个人的私有知识

RAG = **Retrieval** (检索) + **Augmented** (增强) + **Generation** (生成)

```
用户问题 → 检索相关文档 → 拼接到 Prompt → LLM 生成答案
```

## 15.1 RAG 系统架构

```
┌──────────────────────────────────────────────┐
│                  RAG 系统                      │
│                                                │
│  ┌──────────┐   ┌──────────┐   ┌──────────┐  │
│  │ 文档处理  │→ │ 向量存储   │→ │ 检索引擎  │  │
│  │ 分块/嵌入 │   │ ChromaDB  │   │ 相似搜索  │  │
│  └──────────┘   └──────────┘   └──────────┘  │
│                                      │         │
│  ┌──────────┐                 ┌──────────┐    │
│  │ 用户问题  │ ────────────→ │ Prompt    │    │
│  └──────────┘    检索结果  → │ 组装      │    │
│                               └──────┬───┘    │
│                                      │         │
│                               ┌──────────┐    │
│                               │   LLM    │    │
│                               │ 生成回答  │    │
│                               └──────────┘    │
└──────────────────────────────────────────────┘
```

## 15.2 文档处理

```python
"""
文档分块与向量化
运行方式: python rag_demo.py
"""
# 1. 加载文档
# 2. 文本分块（Chunking）
# 3. 生成嵌入向量（Embedding）
# 4. 存入向量数据库

from langchain.text_splitter import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
)
chunks = splitter.split_text(document)
```

## 15.3 向量数据库

| 数据库 | 类型 | 特点 | 适合场景 |
|--------|------|------|---------|
| **ChromaDB** | 嵌入式 | 简单易用 | 本地开发 |
| **FAISS** | 库 | Meta 出品，高性能 | 大规模检索 |
| Qdrant | 服务 | 功能丰富 | 生产环境 |
| Milvus | 服务 | 分布式 | 企业级 |

## 15.4 检索策略

| 策略 | 原理 | 适用场景 |
|------|------|---------|
| 语义检索 | 向量相似度 | 通用问答 |
| 关键词检索 | BM25 | 精确匹配 |
| 混合检索 | 语义 + 关键词 | 最佳效果 |
| 重排序 | 用模型对结果重排 | 提高精度 |

## 15.5 完整 RAG 实现

```python
"""
完整的 RAG 流水线
运行方式: python rag_demo.py
"""
class SimpleRAG:
    def __init__(self, llm, embedder, vector_db):
        self.llm = llm
        self.embedder = embedder
        self.db = vector_db
    
    def query(self, question, top_k=3):
        # 1. 检索
        docs = self.db.search(self.embedder.encode(question), top_k)
        
        # 2. 构建 Prompt
        context = "\n".join(docs)
        prompt = f"根据以下参考资料回答问题:\n{context}\n\n问题: {question}"
        
        # 3. 生成
        return self.llm.generate(prompt)
```

---

## 📝 第15章练习题

1. **动手实践**：运行 `rag_demo.py`，构建一个基于本地文档的问答系统
2. **思考题**：分块大小（chunk_size）如何影响 RAG 的效果？

### 下一章预告

> 📖 **第16章：Agent 智能体**
