"""
ResearchFlow - 文献检索 Agent
==============================
集成 ArXiv 和 Google Scholar，执行智能学术文献检索。

工作流程：
  1. 接收用户查询
  2. 使用 LLM 扩展关键词（同义词、缩写）
  3. 从多个来源并行搜索
  4. 合并去重 + 排序
  5. 生成结构化摘要
  6. 可选：下载 PDF 并索引到 RAG 知识库
"""

from typing import List, Dict, Optional

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from tools.arxiv_tool import ArxivTool
from tools.google_scholar_tool import GoogleScholarTool
from config import LLMConfig, PathConfig
from utils.logger import logger


class LiteratureSearchAgent:
    """文献检索 Agent：搜索、筛选、排序学术文献"""

    def __init__(self):
        self.arxiv_tool = ArxivTool()
        self.scholar_tool = GoogleScholarTool()
        self.llm = ChatOpenAI(
            model=LLMConfig.DEFAULT_MODEL,
            temperature=0.1,  # 低温度保证稳定性
            api_key=LLMConfig.OPENAI_API_KEY,
            base_url=LLMConfig.OPENAI_API_BASE,
        )

    # --------------------------------------------------
    # 智能搜索（核心方法）
    # --------------------------------------------------
    def search(
        self,
        query: str,
        max_results: int = 20,
        sources: List[str] | None = None,
        year_range: Optional[tuple] = None,
    ) -> List[Dict]:
        """
        执行多源文献检索。

        Args:
            query: 搜索主题
            max_results: 最大返回数量
            sources: 搜索来源列表，默认 ["arxiv", "google_scholar"]
            year_range: 年份范围 (起始年, 截止年)

        Returns:
            合并去重后的论文列表
        """
        if sources is None:
            sources = ["arxiv", "google_scholar"]

        # 1. 使用 LLM 扩展关键词
        expanded_query = self.expand_query(query)
        logger.info(f"扩展查询: '{query}' → '{expanded_query}'")

        all_papers = []

        # 2. 从各来源搜索
        if "arxiv" in sources:
            arxiv_papers = self.arxiv_tool.search(
                query=expanded_query,
                max_results=max_results,
                sort_by="relevance",
            )
            all_papers.extend(arxiv_papers)

        if "google_scholar" in sources:
            year_low = year_range[0] if year_range else None
            year_high = year_range[1] if year_range else None
            scholar_papers = self.scholar_tool.search(
                query=query,
                max_results=max_results // 2,
                year_low=year_low,
                year_high=year_high,
            )
            all_papers.extend(scholar_papers)

        # 3. 合并去重（基于标题相似度）
        unique_papers = self._deduplicate(all_papers)

        # 4. 按引用量 / 年份排序
        unique_papers.sort(
            key=lambda p: (p.get("citations", 0), p.get("year", "0")),
            reverse=True,
        )

        logger.info(f"文献检索完成: 共 {len(unique_papers)} 篇去重后的论文")
        return unique_papers[:max_results]

    # --------------------------------------------------
    # LLM 查询扩展
    # --------------------------------------------------
    def expand_query(self, original_query: str) -> str:
        """
        使用 LLM 生成扩展搜索关键词。

        原理：让 LLM 生成 3-5 个相关的英文搜索术语，
        用 OR 连接，扩大检索覆盖率。
        """
        prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一个学术搜索关键词扩展助手。
给定一个研究主题，生成 3 个相关的英文搜索关键词或短语，用 OR 连接。
只输出搜索查询，不要输出其他内容。
示例：
输入："大语言模型 Agent"
输出：(LLM Agent) OR (Large Language Model autonomous agent) OR (AI agent framework)"""),
            ("user", "{query}"),
        ])

        try:
            chain = prompt | self.llm
            response = chain.invoke({"query": original_query})
            expanded = response.content.strip().strip('"')
            return expanded if expanded else original_query
        except Exception as e:
            logger.warning(f"LLM 查询扩展失败: {e}，使用原始查询")
            # 回退到 ArXiv 工具的内置扩展
            return ArxivTool.expand_query_with_synonyms(original_query)

    # --------------------------------------------------
    # 去重
    # --------------------------------------------------
    @staticmethod
    def _deduplicate(papers: List[Dict]) -> List[Dict]:
        """
        基于标题去重（标题转小写后比较）。
        """
        seen_titles = set()
        unique = []
        for paper in papers:
            title_key = paper.get("title", "").lower().strip()
            if title_key and title_key not in seen_titles:
                seen_titles.add(title_key)
                unique.append(paper)
        return unique

    # --------------------------------------------------
    # 生成搜索结果摘要
    # --------------------------------------------------
    def generate_summary(self, papers: List[Dict]) -> str:
        """
        将搜索结果格式化为 Markdown 摘要。

        每篇论文包含：序号、标题、作者、年份、来源、摘要片段。
        """
        if not papers:
            return "未找到相关文献。请尝试调整搜索关键词或扩大搜索范围。"

        lines = [f"## 文献检索结果\n\n共找到 **{len(papers)}** 篇相关论文：\n"]

        for i, paper in enumerate(papers, 1):
            title = paper.get("title", "Unknown")
            authors = paper.get("authors", [])
            if isinstance(authors, list):
                authors_str = ", ".join(authors[:3])
                if len(authors) > 3:
                    authors_str += " et al."
            else:
                authors_str = str(authors)

            year = paper.get("year", paper.get("published", "N/A")[:4])
            source = paper.get("source", "unknown")
            citations = paper.get("citations", "N/A")
            abstract = paper.get("abstract", "")[:200]

            lines.append(f"### {i}. {title}\n")
            lines.append(f"- **作者**: {authors_str}")
            lines.append(f"- **年份**: {year}")
            lines.append(f"- **来源**: {source}")
            lines.append(f"- **引用量**: {citations}")
            if abstract:
                lines.append(f"- **摘要**: {abstract}...")
            lines.append("")

        return "\n".join(lines)

    # --------------------------------------------------
    # 下载并索引到 RAG
    # --------------------------------------------------
    def download_and_index(self, papers: List[Dict], rag_pipeline=None) -> int:
        """
        下载论文 PDF 并添加到 RAG 知识库。

        Args:
            papers: 论文列表
            rag_pipeline: RAG 处理管道（DocumentLoader + TextSplitter + VectorStore）

        Returns:
            成功处理的论文数量
        """
        if rag_pipeline is None:
            logger.warning("未提供 RAG pipeline，跳过下载索引")
            return 0

        success_count = 0
        for paper in papers:
            arxiv_id = paper.get("arxiv_id")
            if not arxiv_id:
                continue

            # 下载 PDF
            pdf_path = self.arxiv_tool.download_pdf(arxiv_id)
            if pdf_path:
                try:
                    from rag.document_loader import DocumentLoader
                    from rag.text_splitter import AcademicTextSplitter

                    loader = DocumentLoader()
                    splitter = AcademicTextSplitter()

                    docs = loader.load_file(pdf_path)
                    chunks = splitter.split_documents(docs)

                    # 添加论文元数据到每个 chunk
                    for chunk in chunks:
                        chunk.metadata["paper_title"] = paper.get("title", "")
                        chunk.metadata["paper_authors"] = str(paper.get("authors", []))

                    rag_pipeline.add_documents(chunks)
                    success_count += 1
                    logger.info(f"已索引: {paper.get('title', 'Unknown')[:60]}")
                except Exception as e:
                    logger.error(f"索引失败: {e}")

        logger.info(f"下载并索引完成: {success_count}/{len(papers)} 篇论文")
        return success_count
