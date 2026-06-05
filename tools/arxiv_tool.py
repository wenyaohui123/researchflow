"""
ResearchFlow - ArXiv 搜索工具
=============================
通过 ArXiv API 搜索和下载学术论文。

ArXiv 是最大的开放获取预印本仓库，覆盖 CS、数学、物理等领域。
arxiv 库是对官方 API 的 Python 封装。
"""

import os
from pathlib import Path
from typing import List, Dict, Optional

import arxiv

from config import PathConfig
from utils.logger import logger


class ArxivTool:
    """ArXiv 论文搜索与下载工具"""

    # 常用学科类别映射
    CATEGORIES = {
        "ai": "cs.AI",
        "ml": "cs.LG",
        "nlp": "cs.CL",
        "cv": "cs.CV",
        "robotics": "cs.RO",
        "database": "cs.DB",
        "security": "cs.CR",
        "general_cs": "cs",
    }

    def search(
        self,
        query: str,
        max_results: int = 10,
        sort_by: str = "relevance",
        category: str = "",
    ) -> List[Dict]:
        """
        搜索 ArXiv 论文。

        Args:
            query: 搜索关键词（支持 AND/OR/NOT 布尔逻辑）
            max_results: 最大返回数量
            sort_by: 排序方式
                - "relevance": 按相关性
                - "lastUpdatedDate": 按最近更新时间
                - "submittedDate": 按提交时间
            category: 限定搜索类别（如 "cs.AI"）

        Returns:
            论文信息列表
        """
        # 构造查询字符串
        search_query = query
        if category:
            cat = self.CATEGORIES.get(category, category)
            search_query = f"cat:{cat} AND ({query})"

        # 映射排序方式
        sort_criterion = {
            "relevance": arxiv.SortCriterion.Relevance,
            "lastUpdatedDate": arxiv.SortCriterion.LastUpdatedDate,
            "submittedDate": arxiv.SortCriterion.SubmittedDate,
        }.get(sort_by, arxiv.SortCriterion.Relevance)

        try:
            client = arxiv.Client()
            search = arxiv.Search(
                query=search_query,
                max_results=max_results,
                sort_by=sort_criterion,
            )

            papers = []
            for result in client.results(search):
                paper = {
                    "title": result.title,
                    "authors": [author.name for author in result.authors[:5]],
                    "abstract": result.summary,
                    "published": result.published.strftime("%Y-%m-%d"),
                    "updated": result.updated.strftime("%Y-%m-%d"),
                    "categories": result.categories,
                    "primary_category": result.primary_category,
                    "url": result.entry_id,
                    "pdf_url": result.pdf_url,
                    "source": "arxiv",
                    "arxiv_id": result.entry_id.split("/abs/")[-1],
                }
                papers.append(paper)

            logger.info(f"ArXiv 搜索完成: '{query}' → {len(papers)} 篇论文")
            return papers

        except Exception as e:
            logger.error(f"ArXiv 搜索失败: {e}")
            return []

    def download_pdf(self, paper_id: str, save_dir: str | None = None) -> Optional[str]:
        """
        下载指定论文的 PDF 文件。

        Args:
            paper_id: ArXiv 论文 ID（如 "2301.01234"）
            save_dir: 保存目录（默认使用 data/uploads）

        Returns:
            下载后的文件路径，失败返回 None
        """
        save_dir = Path(save_dir or PathConfig.UPLOADS_DIR)
        save_dir.mkdir(parents=True, exist_ok=True)

        try:
            client = arxiv.Client()
            search = arxiv.Search(id_list=[paper_id])
            paper = next(client.results(search), None)

            if paper is None:
                logger.error(f"未找到论文: {paper_id}")
                return None

            # 下载 PDF
            filename = f"{paper_id.replace('/', '_')}.pdf"
            filepath = save_dir / filename
            paper.download_pdf(dirpath=str(save_dir), filename=filename)

            if filepath.exists():
                logger.info(f"PDF 下载成功: {filepath}")
                return str(filepath)
            else:
                logger.error(f"PDF 下载失败: 文件未生成")
                return None

        except Exception as e:
            logger.error(f"PDF 下载失败: {e}")
            return None

    @staticmethod
    def expand_query_with_synonyms(topic: str) -> str:
        """
        手动构建扩展查询（无需 LLM）。
        添加常见的同义词和缩写。

        Args:
            topic: 用户输入的原始主题

        Returns:
            扩展后的搜索查询
        """
        # 常见的学术术语同义词映射
        synonym_map = {
            "large language model": ["LLM", "foundation model"],
            "reinforcement learning": ["RL", "reward learning"],
            "natural language processing": ["NLP", "text processing"],
            "computer vision": ["CV", "image recognition"],
            "neural network": ["deep learning", "deep neural network"],
            "大语言模型": ["LLM", "large language model"],
            "强化学习": ["reinforcement learning", "RL"],
        }

        topic_lower = topic.lower()
        extensions = []
        for key, synonyms in synonym_map.items():
            if key in topic_lower:
                extensions.extend(synonyms)

        if extensions:
            expanded = f"({topic}) OR ({' OR '.join(extensions[:3])})"
            return expanded
        return topic
