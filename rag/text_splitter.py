"""
ResearchFlow - 文本分块器
========================
针对学术文献优化的分块策略：语义分块 + 保留章节标题。
"""

from typing import List
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

from config import RAGConfig
from utils.logger import logger


class AcademicTextSplitter:
    """学术文献专用文本分块器"""

    def __init__(
        self,
        chunk_size: int = RAGConfig.CHUNK_SIZE,
        chunk_overlap: int = RAGConfig.CHUNK_OVERLAP,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # 使用 RecursiveCharacterTextSplitter 作为基础分块器
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n## ", "\n### ", "\n#### ", "\n\n", "\n", "。", ".", " ", ""],
            length_function=len,
        )

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        对文档列表进行分块，保留元数据并添加章节信息。

        Args:
            documents: 原始文档列表

        Returns:
            分块后的文档列表
        """
        split_docs = []
        for doc in documents:
            chunks = self.splitter.split_text(doc.page_content)
            for i, chunk in enumerate(chunks):
                # 尝试从文本中提取章节标题
                section = self._extract_section_title(chunk)
                new_doc = Document(
                    page_content=chunk,
                    metadata={
                        **doc.metadata,
                        "chunk_index": i,
                        "section": section,
                    },
                )
                split_docs.append(new_doc)

        logger.info(
            f"文本分块完成: {len(documents)} 个文档 → {len(split_docs)} 个块 "
            f"(chunk_size={self.chunk_size}, overlap={self.chunk_overlap})"
        )
        return split_docs

    @staticmethod
    def _extract_section_title(text: str) -> str:
        """从文本块的开头尝试提取章节标题"""
        lines = text.strip().split("\n")
        if lines:
            first_line = lines[0].strip()
            if first_line.startswith("#"):
                # 去掉 Markdown 标题符号
                return first_line.lstrip("#").strip()
        return ""
