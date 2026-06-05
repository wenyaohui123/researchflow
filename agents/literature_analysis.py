"""
ResearchFlow - 文献分析 Agent
==============================
基于 RAG 系统对学术文献进行深度分析。

核心能力：
  - 单篇文献关键信息提取（结构化输出）
  - 多篇文献对比分析
  - 研究空白识别
  - 思维导图生成（文本格式）
"""

from typing import List, Dict, Optional

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from config import LLMConfig
from utils.logger import logger


class LiteratureAnalysisAgent:
    """文献分析 Agent：提取关键信息、对比分析、生成报告"""

    def __init__(self, retriever=None):
        """
        Args:
            retriever: HybridRetriever 实例（用于从知识库检索内容）
        """
        self.retriever = retriever
        self.llm = ChatOpenAI(
            model=LLMConfig.DEFAULT_MODEL,
            temperature=LLMConfig.DEFAULT_TEMPERATURE,
            max_tokens=LLMConfig.DEFAULT_MAX_TOKENS,
            api_key=LLMConfig.OPENAI_API_KEY,
            base_url=LLMConfig.OPENAI_API_BASE,
        )

    # --------------------------------------------------
    # 单篇文献分析
    # --------------------------------------------------
    def analyze_single_paper(self, paper_content: str) -> Dict:
        """
        分析单篇文献，提取结构化信息。

        使用精心设计的 prompt 引导 LLM 从论文全文中提取
        五个维度的信息。
        """
        prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一位资深的学术论文分析专家。请对以下论文进行深度分析，
按照以下结构提取信息（使用 JSON 格式输出）：

{{
    "research_background": "研究背景与核心问题（2-3句话）",
    "methodology": "研究方法与技术路线（3-5句话）",
    "experiments": "实验设计与关键结果（3-5句话）",
    "conclusions": "核心结论与创新点（2-3句话）",
    "limitations": "局限性与未来方向（1-2句话）",
    "key_terms": ["关键词1", "关键词2", "关键词3"]
}}"""),
            ("user", "请分析以下论文：\n\n{content}"),
        ])

        try:
            chain = prompt | self.llm
            response = chain.invoke({"content": paper_content[:8000]})  # 截断避免超 token

            # 尝试解析 JSON
            import json
            result_text = response.content.strip()
            # 去掉可能的 markdown 代码块标记
            if result_text.startswith("```"):
                result_text = result_text.split("\n", 1)[1]
                if result_text.endswith("```"):
                    result_text = result_text[:-3]
            result = json.loads(result_text)
            return result

        except Exception as e:
            logger.error(f"论文分析失败: {e}")
            return {
                "research_background": "分析失败",
                "methodology": "",
                "experiments": "",
                "conclusions": "",
                "limitations": "",
                "key_terms": [],
                "error": str(e),
            }

    # --------------------------------------------------
    # 多篇文献对比分析
    # --------------------------------------------------
    def compare_papers(self, papers_content: List[str], topic: str = "") -> str:
        """
        多篇文献对比分析。

        从研究方法、实验结果、研究趋势等维度进行横向对比。
        """
        # 合并多篇论文的内容（每篇取前 2000 字符）
        combined = "\n\n---\n\n".join([
            f"【论文 {i+1}】\n{content[:2000]}"
            for i, content in enumerate(papers_content)
        ])

        prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一位学术研究分析专家。请对以下多篇论文进行对比分析，
生成一份结构化的对比报告（Markdown 格式），包含以下部分：

## 研究方法对比
对比各论文的方法论异同

## 实验结果对比
对比各论文的实验设置和关键结果

## 研究趋势分析
识别该领域的发展趋势和演变

## 研究空白
指出现有研究尚未解决的问题"""),
            ("user", "主题：{topic}\n\n{content}"),
        ])

        try:
            chain = prompt | self.llm
            response = chain.invoke({"content": combined, "topic": topic})
            return response.content
        except Exception as e:
            logger.error(f"对比分析失败: {e}")
            return f"对比分析失败: {e}"

    # --------------------------------------------------
    # 生成思维导图
    # --------------------------------------------------
    def generate_mind_map(self, paper_content: str) -> str:
        """
        生成文献思维导图（Markdown 缩进格式）。

        以树形结构展示论文的研究脉络。
        """
        prompt = ChatPromptTemplate.from_messages([
            ("system", """请将以下论文内容整理为思维导图格式。
使用 Markdown 的缩进列表表示层级关系，结构如下：

# 论文标题
## 研究背景
### 问题1
### 问题2
## 方法
### 步骤1
### 步骤2
## 实验
### 实验1
### 结果
## 结论"""),
            ("user", "{content}"),
        ])

        try:
            chain = prompt | self.llm
            response = chain.invoke({"content": paper_content[:6000]})
            return response.content
        except Exception as e:
            logger.error(f"思维导图生成失败: {e}")
            return f"思维导图生成失败: {e}"

    # --------------------------------------------------
    # 研究空白识别
    # --------------------------------------------------
    def identify_research_gaps(self, papers_content: List[str], topic: str = "") -> str:
        """
        识别现有研究中的空白和未来方向。
        """
        combined = "\n\n".join([c[:1500] for c in papers_content])

        prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一位资深研究顾问。基于以下论文内容，
识别该领域的主要研究空白和潜在的未来研究方向。
请给出 3-5 个具体的研究方向建议，并简要说明理由。"""),
            ("user", "领域：{topic}\n\n论文内容：\n{content}"),
        ])

        try:
            chain = prompt | self.llm
            response = chain.invoke({"content": combined, "topic": topic})
            return response.content
        except Exception as e:
            logger.error(f"研究空白识别失败: {e}")
            return f"分析失败: {e}"

    # --------------------------------------------------
    # 从查询直接生成报告（供 Orchestrator 调用）
    # --------------------------------------------------
    def generate_report_from_query(self, query: str) -> str:
        """
        接收用户查询，从 RAG 知识库检索内容并生成分析报告。
        这是 Orchestrator 调用的主入口。
        """
        # 1. 从知识库检索相关内容
        context = ""
        if self.retriever:
            results = self.retriever.hybrid_search(query, top_k=5)
            context = "\n\n".join([doc.page_content for doc in results])

        if not context:
            # 没有 RAG 内容，直接用 LLM 回答
            prompt = ChatPromptTemplate.from_messages([
                ("system", "你是科研文献分析专家。请基于你的知识回答以下问题。"),
                ("user", "{query}"),
            ])
            chain = prompt | self.llm
            response = chain.invoke({"query": query})
            return response.content

        # 2. 基于检索内容生成分析报告
        prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一位科研文献分析专家。基于以下检索到的文献内容，
对用户的查询进行深度分析。生成结构化的分析报告（Markdown 格式）。"""),
            ("user", "查询：{query}\n\n文献内容：\n{context}"),
        ])

        chain = prompt | self.llm
        response = chain.invoke({"query": query, "context": context})
        return response.content

    # --------------------------------------------------
    # 生成分析报告
    # --------------------------------------------------
    def generate_report(self, analysis_results: Dict) -> str:
        """
        将分析结果字典格式化为 Markdown 报告。
        """
        report_lines = ["## 文献分析报告\n"]

        if "research_background" in analysis_results:
            report_lines.append(f"### 研究背景与问题\n{analysis_results['research_background']}\n")
        if "methodology" in analysis_results:
            report_lines.append(f"### 研究方法\n{analysis_results['methodology']}\n")
        if "experiments" in analysis_results:
            report_lines.append(f"### 实验设计与结果\n{analysis_results['experiments']}\n")
        if "conclusions" in analysis_results:
            report_lines.append(f"### 核心结论与创新点\n{analysis_results['conclusions']}\n")
        if "limitations" in analysis_results:
            report_lines.append(f"### 局限性\n{analysis_results['limitations']}\n")
        if "key_terms" in analysis_results:
            terms = ", ".join(analysis_results["key_terms"])
            report_lines.append(f"### 关键词\n{terms}\n")

        return "\n".join(report_lines)
