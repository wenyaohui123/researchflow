"""
ResearchFlow - PDF 解析工具
===========================
专门针对学术 PDF 文件的解析工具，提取文本、元数据和表格。
"""

from pathlib import Path
from typing import List, Dict, Optional

from utils.logger import logger


class PDFParser:
    """学术 PDF 解析器"""

    def extract_text(self, file_path: str | Path) -> str:
        """
        提取 PDF 全文。

        使用 pdfplumber 库（对学术文献的表格和排版支持较好）。

        Args:
            file_path: PDF 文件路径

        Returns:
            提取的全文文本
        """
        import pdfplumber

        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        full_text = []
        try:
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    text = page.extract_text()
                    if text:
                        full_text.append(text)
        except Exception as e:
            logger.error(f"PDF 文本提取失败 {file_path.name}: {e}")
            return ""

        result = "\n\n".join(full_text)
        logger.info(f"PDF 文本提取完成: {file_path.name}, {len(result)} 字符")
        return result

    def extract_metadata(self, file_path: str | Path) -> Dict:
        """
        提取 PDF 元数据（标题、作者、关键词等）。

        从两个来源获取：
          1. PDF Info 对象（PDF 内置元数据）
          2. 首页文本头部（启发式提取）

        Args:
            file_path: PDF 文件路径

        Returns:
            元数据字典
        """
        import pdfplumber

        file_path = Path(file_path)
        metadata = {
            "filename": file_path.name,
            "title": "",
            "author": "",
            "subject": "",
            "keywords": "",
            "creator": "",
            "page_count": 0,
        }

        try:
            with pdfplumber.open(file_path) as pdf:
                metadata["page_count"] = len(pdf.pages)

                # 从 PDF Info 提取元数据
                pdf_info = pdf.metadata or {}
                for key in ["Title", "Author", "Subject", "Keywords", "Creator"]:
                    value = pdf_info.get(key, "")
                    if value:
                        metadata[key.lower()] = str(value)

                # 如果 PDF Info 没有标题，尝试从首页提取
                if not metadata["title"] and pdf.pages:
                    first_page_text = pdf.pages[0].extract_text() or ""
                    lines = [l.strip() for l in first_page_text.split("\n") if l.strip()]
                    if lines:
                        # 假设首页第一个较长的非空行是标题
                        for line in lines[:5]:
                            if 10 < len(line) < 200:
                                metadata["title"] = line
                                break

        except Exception as e:
            logger.error(f"PDF 元数据提取失败 {file_path.name}: {e}")

        return metadata

    def extract_tables(self, file_path: str | Path) -> List[Dict]:
        """
        提取 PDF 中的表格数据。

        Args:
            file_path: PDF 文件路径

        Returns:
            表格数据列表，每个元素包含 page 和 data
        """
        import pdfplumber

        file_path = Path(file_path)
        tables = []

        try:
            with pdfplumber.open(file_path) as pdf:
                for i, page in enumerate(pdf.pages):
                    page_tables = page.extract_tables()
                    for j, table in enumerate(page_tables):
                        if table:
                            tables.append({
                                "page": i + 1,
                                "table_index": j,
                                "data": table,
                                "row_count": len(table),
                                "col_count": len(table[0]) if table else 0,
                            })

        except Exception as e:
            logger.error(f"PDF 表格提取失败 {file_path.name}: {e}")

        logger.info(f"表格提取完成: {file_path.name}, 共 {len(tables)} 个表格")
        return tables
