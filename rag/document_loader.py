"""
ResearchFlow - 文档加载器
========================
支持 PDF、Word、Markdown 三种格式的文档加载。
"""

from pathlib import Path
from typing import List
from langchain.schema import Document

from utils.logger import logger


class DocumentLoader:
    """统一文档加载器，支持多种文件格式"""

    # 支持的文件扩展名与对应加载方法
    SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".md", ".txt"}

    def load_file(self, file_path: str | Path) -> List[Document]:
        """
        加载单个文件，根据扩展名自动选择解析方式。

        Args:
            file_path: 文件路径

        Returns:
            解析后的 Document 列表（每个元素为一个文本块）
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        ext = file_path.suffix.lower()
        if ext == ".pdf":
            return self._load_pdf(file_path)
        elif ext == ".docx":
            return self._load_docx(file_path)
        elif ext in (".md", ".txt"):
            return self._load_text(file_path)
        else:
            raise ValueError(f"不支持的文件格式: {ext}")

    def load_directory(self, dir_path: str | Path) -> List[Document]:
        """批量加载目录下的所有支持文件"""
        dir_path = Path(dir_path)
        documents = []
        for file_path in dir_path.iterdir():
            if file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                try:
                    docs = self.load_file(file_path)
                    documents.extend(docs)
                    logger.info(f"成功加载: {file_path.name} ({len(docs)} 个文本块)")
                except Exception as e:
                    logger.error(f"加载失败 {file_path.name}: {e}")
        return documents

    # --------------------------------------------------
    # 各格式具体实现
    # --------------------------------------------------
    def _load_pdf(self, file_path: Path) -> List[Document]:
        """使用 PDFPlumber 解析 PDF 文件（对学术文献效果较好）"""
        import pdfplumber

        documents = []
        with pdfplumber.open(file_path) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text()
                if text and text.strip():
                    doc = Document(
                        page_content=text,
                        metadata={
                            "source": str(file_path),
                            "filename": file_path.name,
                            "page": i + 1,
                            "total_pages": len(pdf.pages),
                        },
                    )
                    documents.append(doc)
        logger.info(f"PDF 解析完成: {file_path.name}, 共 {len(documents)} 页")
        return documents

    def _load_docx(self, file_path: Path) -> List[Document]:
        """使用 python-docx 解析 Word 文件"""
        from docx import Document as DocxDocument

        docx = DocxDocument(str(file_path))
        full_text = "\n".join([p.text for p in docx.paragraphs if p.text.strip()])

        return [
            Document(
                page_content=full_text,
                metadata={
                    "source": str(file_path),
                    "filename": file_path.name,
                },
            )
        ]

    def _load_text(self, file_path: Path) -> List[Document]:
        """加载 Markdown / 纯文本文件"""
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        return [
            Document(
                page_content=content,
                metadata={
                    "source": str(file_path),
                    "filename": file_path.name,
                },
            )
        ]
