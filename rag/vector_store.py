"""
ResearchFlow - 向量数据库管理
============================
基于 Chroma 的向量存储与检索，支持增量更新。

核心概念：
  - Embeddings：将文本转换为高维向量，语义相近的文本向量也相近
  - Chroma：轻量级向量数据库，支持本地持久化，无需额外服务
  - Collection：Chroma 中的文档集合，类似数据库中的"表"
"""

import hashlib
from typing import List, Optional
from pathlib import Path

import chromadb
from langchain.schema import Document
from langchain_openai import OpenAIEmbeddings

from config import ChromaConfig, LLMConfig, RAGConfig
from utils.logger import logger


class VectorStore:
    """Chroma 向量数据库封装"""

    def __init__(self):
        """
        初始化向量数据库。
        三步走：创建 Embedding 模型 → 连接 Chroma → 获取/创建 collection
        """
        # 1. 初始化 Embeddings（用于将文本转为向量）
        #    使用独立的 Embedding API（DeepSeek 不提供 Embedding 服务）
        self.embeddings = OpenAIEmbeddings(
            model=RAGConfig.EMBEDDING_MODEL,
            openai_api_key=RAGConfig.EMBEDDING_API_KEY,
            openai_api_base=RAGConfig.EMBEDDING_API_BASE if RAGConfig.EMBEDDING_API_BASE else None,
        )

        # 2. 初始化 Chroma 客户端（数据持久化到磁盘）
        Path(ChromaConfig.PERSIST_DIR).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=ChromaConfig.PERSIST_DIR)

        # 3. 获取或创建 collection
        self.collection = self.client.get_or_create_collection(
            name=ChromaConfig.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},  # 使用余弦相似度
        )

        logger.info(
            f"向量数据库初始化完成 | collection: {ChromaConfig.COLLECTION_NAME} | "
            f"已有文档数: {self.collection.count()}"
        )

    # --------------------------------------------------
    # 辅助方法：生成文档块的唯一 ID
    # --------------------------------------------------
    @staticmethod
    def _make_doc_id(doc: Document) -> str:
        """
        根据文档内容和元数据生成唯一 hash ID。
        这样相同内容的文档块会生成相同 ID，实现"增量更新"（自动去重）。
        """
        content = doc.page_content + str(doc.metadata.get("source", ""))
        return hashlib.md5(content.encode("utf-8")).hexdigest()

    # --------------------------------------------------
    # 添加文档
    # --------------------------------------------------
    def add_documents(self, documents: List[Document]) -> int:
        """
        将文档块批量添加到向量数据库，支持增量更新。

        工作流程：
          1. 为每个文档块生成唯一 ID（基于内容 hash）
          2. 检查 Chroma 中是否已存在该 ID（跳过重复）
          3. 对新文档块生成 embedding 向量
          4. 存入 Chroma

        Args:
            documents: 分块后的文档列表

        Returns:
            实际新增的文档数量
        """
        if not documents:
            return 0

        # 筛选出尚未入库的文档
        new_docs = []
        for doc in documents:
            doc_id = self._make_doc_id(doc)
            # 查询 Chroma 是否已存在此 ID
            existing = self.collection.get(ids=[doc_id])
            if not existing["ids"]:
                new_docs.append((doc_id, doc))

        if not new_docs:
            logger.info("所有文档已存在于知识库中，无需重复添加")
            return 0

        # 批量处理（每批最多 100 个，避免 API 超限）
        batch_size = 100
        added_count = 0

        for i in range(0, len(new_docs), batch_size):
            batch = new_docs[i : i + batch_size]
            ids = [item[0] for item in batch]
            docs = [item[1] for item in batch]
            texts = [doc.page_content for doc in docs]
            metadatas = [doc.metadata for doc in docs]

            # 调用 OpenAI 生成 embedding 向量
            embeddings_list = self.embeddings.embed_documents(texts)

            # 批量添加到 Chroma
            self.collection.add(
                ids=ids,
                embeddings=embeddings_list,
                documents=texts,
                metadatas=metadatas,
            )
            added_count += len(batch)
            logger.info(f"已添加 {added_count}/{len(new_docs)} 个文档块到知识库")

        logger.info(f"文档入库完成: 新增 {added_count} 个块，跳过 {len(documents) - len(new_docs)} 个重复块")
        return added_count

    # --------------------------------------------------
    # 语义检索
    # --------------------------------------------------
    def similarity_search(self, query: str, top_k: int = RAGConfig.TOP_K) -> List[Document]:
        """
        语义相似度检索：将查询文本转为向量，找到最相似的文档块。

        Args:
            query: 用户查询文本
            top_k: 返回结果数量

        Returns:
            最相关的 Document 列表
        """
        if self.collection.count() == 0:
            logger.warning("知识库为空，无法进行检索")
            return []

        # 将查询文本转为向量
        query_embedding = self.embeddings.embed_query(query)

        # 在 Chroma 中查询最相似的文档
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        # 将结果封装为 Document 对象
        documents = []
        if results["documents"] and results["documents"][0]:
            for text, metadata, distance in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                metadata["similarity_score"] = 1 - distance  # cosine distance → similarity
                documents.append(Document(page_content=text, metadata=metadata))

        logger.info(f"语义检索完成: query='{query[:50]}...' → 返回 {len(documents)} 个结果")
        return documents

    # --------------------------------------------------
    # 管理操作
    # --------------------------------------------------
    def delete_collection(self):
        """清空整个知识库（删除并重建 collection）"""
        collection_name = ChromaConfig.COLLECTION_NAME
        self.client.delete_collection(name=collection_name)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(f"知识库已清空: {collection_name}")

    def delete_by_source(self, source: str) -> int:
        """
        按文件来源删除文档块。

        Args:
            source: 文件路径（匹配 metadata 中的 source 字段）

        Returns:
            删除的文档块数量
        """
        # 查找匹配来源的所有文档
        results = self.collection.get(where={"source": source})
        if results["ids"]:
            self.collection.delete(ids=results["ids"])
            logger.info(f"已删除 {len(results['ids'])} 个来自 {source} 的文档块")
            return len(results["ids"])
        return 0

    def get_collection_info(self) -> dict:
        """
        获取知识库统计信息。

        Returns:
            包含文档数量、collection 名称等信息的字典
        """
        count = self.collection.count()
        return {
            "collection_name": ChromaConfig.COLLECTION_NAME,
            "total_documents": count,
            "persist_dir": ChromaConfig.PERSIST_DIR,
            "embedding_model": RAGConfig.EMBEDDING_MODEL,
        }
