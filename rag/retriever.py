"""
ResearchFlow - 混合检索器
========================
结合语义检索（Chroma）和关键词检索（BM25），加权融合结果。

为什么需要混合检索？
  - 语义检索：擅长理解含义（"AI 写作"能匹配到"自动文本生成"）
  - BM25 关键词检索：擅长精确匹配（专有名词、公式名、方法名）
  - 两者互补，加权融合后效果显著优于单一方式
"""

import re
from collections import defaultdict
from typing import List, Optional

from langchain.schema import Document
from rank_bm25 import BM25Okapi

from rag.vector_store import VectorStore
from config import RAGConfig, LLMConfig
from utils.logger import logger


class HybridRetriever:
    """混合检索器：语义检索 + BM25 关键词检索"""

    def __init__(self, vector_store: VectorStore):
        """
        Args:
            vector_store: 向量数据库实例
        """
        self.vector_store = vector_store
        self.bm25_docs: List[Document] = []   # BM25 索引中保存的文档
        self.bm25_index: Optional[BM25Okapi] = None  # BM25 索引对象

    # --------------------------------------------------
    # 分词工具
    # --------------------------------------------------
    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """
        简易分词：将文本按非字母数字字符拆分，并统一转为小写。
        适用于中英文混合的学术文本。
        """
        return re.findall(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]+", text.lower())

    # --------------------------------------------------
    # BM25 索引构建
    # --------------------------------------------------
    def build_bm25_index(self, documents: List[Document]):
        """
        构建 BM25 索引。

        BM25 是一种经典的关键词相关性打分算法，
        它基于 TF-IDF 的改进版本，考虑了文档长度归一化。

        Args:
            documents: 用于构建索引的文档列表
        """
        if not documents:
            logger.warning("传入的文档列表为空，跳过 BM25 索引构建")
            return

        self.bm25_docs = documents
        # 对每个文档进行分词
        tokenized_corpus = [self._tokenize(doc.page_content) for doc in documents]
        # 构建 BM25 索引
        self.bm25_index = BM25Okapi(tokenized_corpus)
        logger.info(f"BM25 索引构建完成: {len(documents)} 个文档")

    # --------------------------------------------------
    # BM25 检索
    # --------------------------------------------------
    def bm25_search(self, query: str, top_k: int = RAGConfig.TOP_K) -> List[Document]:
        """
        BM25 关键词检索。

        Args:
            query: 查询文本
            top_k: 返回结果数量

        Returns:
            BM25 打分最高的文档列表（附带相关性分数）
        """
        if self.bm25_index is None:
            logger.warning("BM25 索引未构建，请先调用 build_bm25_index()")
            return []

        # 对查询分词并计算 BM25 分数
        tokenized_query = self._tokenize(query)
        scores = self.bm25_index.get_scores(tokenized_query)

        # 按分数降序排列，取 top_k
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # 只返回有匹配的结果
                doc = self.bm25_docs[idx]
                # 在 metadata 中记录 BM25 分数
                results.append(
                    Document(
                        page_content=doc.page_content,
                        metadata={**doc.metadata, "bm25_score": float(scores[idx])},
                    )
                )

        logger.info(f"BM25 检索完成: query='{query[:50]}...' → {len(results)} 个结果")
        return results

    # --------------------------------------------------
    # 混合检索（核心方法）
    # --------------------------------------------------
    def hybrid_search(
        self,
        query: str,
        top_k: int = RAGConfig.TOP_K,
        semantic_weight: float = 0.6,
        keyword_weight: float = 0.4,
    ) -> List[Document]:
        """
        混合检索：使用 RRF（Reciprocal Rank Fusion）融合语义检索和 BM25 结果。

        RRF 原理：
          对每个文档在各检索结果中的排名取倒数，然后加权求和。
          score(d) = Σ weight_i / (k + rank_i(d))
          其中 k 是平滑常数（通常取 60）

        这种方法不需要对不同检索方式的分数做归一化，鲁棒性好。

        Args:
            query: 查询文本
            top_k: 返回结果数量
            semantic_weight: 语义检索权重（默认 0.6，语义更重要）
            keyword_weight: 关键词检索权重（默认 0.4）

        Returns:
            融合排序后的文档列表
        """
        k = 60  # RRF 平滑常数

        # 1. 分别执行两种检索
        semantic_results = self.vector_store.similarity_search(query, top_k=top_k * 2)
        bm25_results = self.bm25_search(query, top_k=top_k * 2)

        # 2. 用字典记录每个文档的 RRF 分数
        #    以文档内容的前 200 字符作为去重 key
        rrf_scores: dict[str, float] = defaultdict(float)
        doc_map: dict[str, Document] = {}

        # 语义检索结果的 RRF 贡献
        for rank, doc in enumerate(semantic_results):
            doc_key = doc.page_content[:200]
            rrf_scores[doc_key] += semantic_weight / (k + rank + 1)
            doc_map[doc_key] = doc

        # BM25 检索结果的 RRF 贡献
        for rank, doc in enumerate(bm25_results):
            doc_key = doc.page_content[:200]
            rrf_scores[doc_key] += keyword_weight / (k + rank + 1)
            if doc_key not in doc_map:
                doc_map[doc_key] = doc

        # 3. 按 RRF 分数排序，取 top_k
        sorted_keys = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:top_k]

        results = []
        for key in sorted_keys:
            doc = doc_map[key]
            doc.metadata["rrf_score"] = round(rrf_scores[key], 6)
            results.append(doc)

        logger.info(
            f"混合检索完成: semantic={len(semantic_results)}, bm25={len(bm25_results)} "
            f"→ 融合后 {len(results)} 个结果"
        )
        return results

    # --------------------------------------------------
    # 重排序（可选增强）
    # --------------------------------------------------
    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: int = 3,
        method: str = "cohere",
    ) -> List[Document]:
        """
        对检索结果进行二次排序，进一步提高精度。

        支持两种方式：
          - cohere: 使用 Cohere Rerank API（效果好但需要 API Key）
          - llm: 使用 LLM 判断相关性（备选方案）

        Args:
            query: 查询文本
            documents: 初步检索结果
            top_k: 重排序后保留的数量
            method: 重排序方式

        Returns:
            重排序后的文档列表
        """
        if not documents:
            return []

        if method == "cohere" and LLMConfig.COHERE_API_KEY:
            try:
                import cohere

                client = cohere.ClientV2(api_key=LLMConfig.COHERE_API_KEY)
                # 构造 Cohere Rerank 所需的文档列表
                texts = [doc.page_content for doc in documents]
                response = client.rerank(
                    model="rerank-v3.5",
                    query=query,
                    documents=texts,
                    top_n=top_k,
                )
                # 按 Cohere 返回的排序重组结果
                results = []
                for item in response.results:
                    doc = documents[item.index]
                    doc.metadata["rerank_score"] = item.relevance_score
                    results.append(doc)
                logger.info(f"Cohere Rerank 完成: {len(results)} 个结果")
                return results
            except Exception as e:
                logger.warning(f"Cohere Rerank 失败，回退到直接截断: {e}")

        # 回退方案：直接取前 top_k 个
        return documents[:top_k]
