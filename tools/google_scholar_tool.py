"""
ResearchFlow - Google Scholar 搜索工具
======================================
通过 scholarly 库搜索 Google Scholar 上的学术论文。

注意：Google Scholar 有反爬虫机制，频繁请求可能触发验证码。
建议作为 ArXiv 的补充来源使用。
"""

import time
from typing import List, Dict, Optional

from utils.logger import logger


class GoogleScholarTool:
    """Google Scholar 论文搜索工具"""

    def search(
        self,
        query: str,
        max_results: int = 10,
        year_low: Optional[int] = None,
        year_high: Optional[int] = None,
    ) -> List[Dict]:
        """
        搜索 Google Scholar 论文。

        Args:
            query: 搜索关键词
            max_results: 最大返回数量
            year_low: 起始年份（如 2021）
            year_high: 截止年份（如 2024）

        Returns:
            论文信息列表
        """
        try:
            from scholarly import scholarly, SearchQueryBuilder

            # 构造搜索参数
            search_query = scholarly.search_pubs(
                query,
                year_low=year_low,
                year_high=year_high,
            )

            papers = []
            for i, result in enumerate(search_query):
                if i >= max_results:
                    break

                # 提取论文信息
                paper = {
                    "title": result.get("bib", {}).get("title", "Unknown Title"),
                    "authors": result.get("bib", {}).get("author", []),
                    "abstract": result.get("bib", {}).get("abstract", ""),
                    "year": result.get("bib", {}).get("pub_year", "N/A"),
                    "venue": result.get("bib", {}).get("venue", ""),
                    "citations": result.get("num_citations", 0),
                    "url": result.get("pub_url", result.get("eprint_url", "")),
                    "source": "google_scholar",
                }
                papers.append(paper)

                # 添加延时，避免触发反爬
                time.sleep(1)

            logger.info(f"Google Scholar 搜索完成: '{query}' → {len(papers)} 篇论文")
            return papers

        except Exception as e:
            logger.error(f"Google Scholar 搜索失败: {e}")
            logger.info("提示：Google Scholar 有反爬限制，建议优先使用 ArXiv 搜索")
            return []

    def get_paper_details(self, paper_title: str) -> Optional[Dict]:
        """
        获取单篇论文的详细引用信息。

        Args:
            paper_title: 论文标题

        Returns:
            论文详细信息，未找到返回 None
        """
        try:
            from scholarly import scholarly

            # 搜索论文
            search_query = scholarly.search_pubs(paper_title)
            result = next(search_query, None)

            if result is None:
                return None

            return {
                "title": result.get("bib", {}).get("title", ""),
                "authors": result.get("bib", {}).get("author", []),
                "year": result.get("bib", {}).get("pub_year", "N/A"),
                "venue": result.get("bib", {}).get("venue", ""),
                "citations": result.get("num_citations", 0),
                "abstract": result.get("bib", {}).get("abstract", ""),
                "url": result.get("pub_url", ""),
                "cited_by_url": result.get("citedby_url", ""),
            }

        except Exception as e:
            logger.error(f"获取论文详情失败: {e}")
            return None
