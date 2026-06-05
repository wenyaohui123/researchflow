"""
ResearchFlow - 综述写作 Agent
==============================
基于 RAG 知识库自动生成学术综述文档。

工作流程：
  1. 根据主题生成综述大纲
  2. 用户可修改大纲（可选）
  3. 按章节从知识库检索相关内容
  4. 逐章节撰写正文
  5. 添加引用标记 + 生成参考文献列表
  6. 拼接为完整 Markdown 文档
"""

import re
from typing import List, Dict, Optional

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from config import LLMConfig
from utils.logger import logger


class ReviewWritingAgent:
    """综述写作 Agent：大纲生成、分章节撰写、引用管理"""

    def __init__(self, retriever=None):
        """
        Args:
            retriever: HybridRetriever 实例
        """
        self.retriever = retriever
        self.llm = ChatOpenAI(
            model=LLMConfig.DEFAULT_MODEL,
            temperature=0.4,  # 写作需要一定创造性
            max_tokens=LLMConfig.DEFAULT_MAX_TOKENS,
            api_key=LLMConfig.OPENAI_API_KEY,
            base_url=LLMConfig.OPENAI_API_BASE,
        )
        self.citations: List[Dict] = []  # 引用记录

    # --------------------------------------------------
    # 生成综述大纲
    # --------------------------------------------------
    def generate_outline(self, topic: str, requirements: str = "") -> str:
        """
        根据主题生成综述大纲。

        大纲结构通常包含：
          - 引言（背景、意义、范围）
          - 多个主题章节
          - 总结与展望
          - 参考文献
        """
        prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一位学术综述写作专家。请为以下主题生成一份详细的综述大纲。
大纲应包含 4-6 个主要章节，每个章节下有 2-3 个子节。
使用 Markdown 标题格式（## 和 ###）。
要求逻辑清晰，覆盖全面。"""),
            ("user", "主题：{topic}\n\n额外要求：{requirements}"),
        ])

        try:
            chain = prompt | self.llm
            response = chain.invoke({
                "topic": topic,
                "requirements": requirements or "无",
            })
            outline = response.content
            logger.info(f"综述大纲生成完成")
            return outline
        except Exception as e:
            logger.error(f"大纲生成失败: {e}")
            return f"大纲生成失败: {e}"

    # --------------------------------------------------
    # 撰写单个章节
    # --------------------------------------------------
    def write_section(
        self,
        section_title: str,
        outline_context: str,
        relevant_content: str,
        previous_sections: str = "",
    ) -> str:
        """
        撰写综述的单个章节。

        Args:
            section_title: 章节标题
            outline_context: 整体大纲（用于保持上下文一致）
            relevant_content: 从 RAG 检索到的相关内容
            previous_sections: 已写好的章节（避免重复）
        """
        prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一位学术综述写作专家。请根据以下信息撰写综述的一个章节。
要求：
1. 学术性强，语言规范
2. 逻辑清晰，段落之间有过渡
3. 适当引用文献（使用 [作者, 年份] 格式）
4. 约 500-800 字
5. 不要重复已有章节的内容"""),
            ("user", """章节标题：{title}

综述大纲：
{outline}

相关内容：
{content}

已完成章节摘要：
{previous}"""),
        ])

        try:
            chain = prompt | self.llm
            response = chain.invoke({
                "title": section_title,
                "outline": outline_context[:1000],
                "content": relevant_content[:4000],
                "previous": previous_sections[:500] if previous_sections else "（这是第一个章节）",
            })
            return response.content
        except Exception as e:
            logger.error(f"章节写作失败 [{section_title}]: {e}")
            return f"（{section_title} 写作失败）"

    # --------------------------------------------------
    # 引用管理
    # --------------------------------------------------
    def add_citation(self, title: str, authors: str, year: str, source: str = ""):
        """添加一条引用记录"""
        self.citations.append({
            "title": title,
            "authors": authors,
            "year": year,
            "source": source,
        })

    def generate_references(self, format_style: str = "APA") -> str:
        """
        生成参考文献列表。

        支持 APA、MLA、GB/T 7714 三种格式。
        """
        if not self.citations:
            return "*（无引用记录）*"

        lines = ["## 参考文献\n"]
        for i, cite in enumerate(self.citations, 1):
            title = cite.get("title", "Unknown")
            authors = cite.get("authors", "Unknown")
            year = cite.get("year", "N/A")
            source = cite.get("source", "")

            if format_style == "APA":
                lines.append(f"[{i}] {authors} ({year}). {title}. *{source}*." if source else f"[{i}] {authors} ({year}). {title}.")
            elif format_style == "MLA":
                lines.append(f"[{i}] {authors}. \"{title}.\" *{source}*, {year}." if source else f"[{i}] {authors}. \"{title}.\" {year}.")
            elif format_style == "GB/T 7714":
                lines.append(f"[{i}] {authors}. {title}[J]. {source}, {year}." if source else f"[{i}] {authors}. {title}. {year}.")
            else:
                lines.append(f"[{i}] {authors}. {title}. {year}.")

        return "\n".join(lines)

    # --------------------------------------------------
    # 完整综述生成（主入口）
    # --------------------------------------------------
    def write_full_review(self, query: str, outline: str = "") -> str:
        """
        完整综述生成流程。
        接收用户请求，自动完成大纲 → 章节撰写 → 引用 → 完整文档。

        Args:
            query: 用户请求（如 "写一篇关于 LLM Agent 的综述"）
            outline: 用户指定的大纲（可选，为空则自动生成）

        Returns:
            完整的 Markdown 格式综述文档
        """
        # 1. 生成大纲（如果未提供）
        if not outline:
            outline = self.generate_outline(query)

        logger.info("开始按章节撰写综述...")

        # 2. 解析大纲中的章节标题
        section_titles = self._extract_section_titles(outline)
        if not section_titles:
            section_titles = ["引言", "研究现状", "关键技术", "应用与挑战", "总结与展望"]

        # 3. 逐章节撰写
        full_review_parts = [f"# {query}\n", outline, "\n\n---\n"]
        previous_sections = ""

        for title in section_titles:
            logger.info(f"正在撰写: {title}")

            # 从 RAG 知识库检索相关内容
            relevant_content = ""
            if self.retriever:
                results = self.retriever.hybrid_search(title, top_k=3)
                relevant_content = "\n".join([doc.page_content for doc in results])

            if not relevant_content:
                # 没有 RAG 内容，用 LLM 的知识来写
                relevant_content = "（知识库中无相关内容，请基于你的知识撰写）"

            section_content = self.write_section(
                section_title=title,
                outline_context=outline,
                relevant_content=relevant_content,
                previous_sections=previous_sections,
            )

            full_review_parts.append(section_content)
            previous_sections += f"\n- {title}: {section_content[:100]}"

        # 4. 生成参考文献
        references = self.generate_references("APA")
        full_review_parts.append("\n---\n")
        full_review_parts.append(references)

        # 5. 拼接为完整文档
        full_review = "\n\n".join(full_review_parts)
        logger.info(f"综述写作完成，共 {len(full_review)} 字符")
        return full_review

    # --------------------------------------------------
    # 辅助方法
    # --------------------------------------------------
    @staticmethod
    def _extract_section_titles(outline: str) -> List[str]:
        """从大纲中提取 ## 级别的章节标题"""
        titles = []
        for line in outline.split("\n"):
            line = line.strip()
            # 匹配 ## 标题（不匹配 # 和 ###）
            if line.startswith("## ") and not line.startswith("### "):
                title = line.lstrip("#").strip()
                # 去掉序号
                title = re.sub(r"^\d+[\.\、]\s*", "", title)
                if title:
                    titles.append(title)
        return titles
