"""
ResearchFlow - 实验设计 Agent
==============================
基于现有研究文献，辅助设计实验方案。

核心能力：
  - 实验方案设计（假设、方法、变量、步骤）
  - 可行性分析与风险评估
  - 数据记录模板生成
  - 分析代码自动生成
"""

from typing import List, Dict, Optional

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from config import LLMConfig
from utils.logger import logger


class ExperimentDesignAgent:
    """实验设计 Agent：方案设计、可行性分析、代码生成"""

    def __init__(self, retriever=None):
        """
        Args:
            retriever: HybridRetriever 实例
        """
        self.retriever = retriever
        self.llm = ChatOpenAI(
            model=LLMConfig.DEFAULT_MODEL,
            temperature=0.3,
            max_tokens=LLMConfig.DEFAULT_MAX_TOKENS,
            api_key=LLMConfig.OPENAI_API_KEY,
            base_url=LLMConfig.OPENAI_API_BASE,
        )

    # --------------------------------------------------
    # 实验方案设计
    # --------------------------------------------------
    def design_experiment(
        self,
        research_question: str,
        literature_context: str = "",
    ) -> Dict:
        """
        基于研究问题和文献背景设计实验方案。

        Returns:
            结构化的实验方案字典
        """
        prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一位资深的科研实验设计专家。请根据研究问题和文献背景，
设计一个详细且可行的实验方案。以 JSON 格式输出：

{{
    "hypothesis": "研究假设（明确、可验证）",
    "methodology": "实验方法概述",
    "variables": {{
        "independent": ["自变量1", "自变量2"],
        "dependent": ["因变量1", "因变量2"],
        "control": ["控制变量1", "控制变量2"]
    }},
    "steps": ["步骤1", "步骤2", "步骤3", "..."],
    "expected_outcomes": ["预期结果1", "预期结果2"],
    "risks": ["风险1", "风险2"],
    "timeline": "预计时间线",
    "required_resources": ["所需资源1", "所需资源2"]
}}"""),
            ("user", "研究问题：{question}\n\n相关文献背景：\n{context}"),
        ])

        try:
            chain = prompt | self.llm
            response = chain.invoke({
                "question": research_question,
                "context": literature_context[:4000] or "（无特定文献背景）",
            })

            import json
            result_text = response.content.strip()
            if result_text.startswith("```"):
                result_text = result_text.split("\n", 1)[1]
                if result_text.endswith("```"):
                    result_text = result_text[:-3]
            return json.loads(result_text)

        except Exception as e:
            logger.error(f"实验设计失败: {e}")
            return {
                "hypothesis": "实验设计失败",
                "methodology": "",
                "variables": {},
                "steps": [],
                "expected_outcomes": [],
                "risks": [],
                "error": str(e),
            }

    # --------------------------------------------------
    # 可行性分析
    # --------------------------------------------------
    def analyze_feasibility(self, experiment_plan: Dict) -> str:
        """
        分析实验方案的可行性和潜在风险。
        """
        import json

        prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一位科研顾问。请对以下实验方案进行可行性分析，
从以下维度评估（Markdown 格式）：

## 技术可行性
方法和技术路线是否合理？

## 资源可行性
所需资源是否可获得？

## 时间可行性
时间线是否合理？

## 风险评估
主要风险及缓解建议

## 总体评价
给出 1-10 分的可行性评分"""),
            ("user", "实验方案：\n{plan}"),
        ])

        try:
            chain = prompt | self.llm
            response = chain.invoke({"plan": json.dumps(experiment_plan, ensure_ascii=False, indent=2)})
            return response.content
        except Exception as e:
            logger.error(f"可行性分析失败: {e}")
            return f"分析失败: {e}"

    # --------------------------------------------------
    # 数据记录模板
    # --------------------------------------------------
    def generate_data_template(self, experiment_plan: Dict) -> str:
        """
        生成实验数据记录模板（Markdown 表格）。
        """
        prompt = ChatPromptTemplate.from_messages([
            ("system", """根据以下实验方案，生成数据记录模板（使用 Markdown 表格）。
包含：
1. 实验条件记录表
2. 实验数据记录表
3. 观察记录表"""),
            ("user", "实验方案：\n{plan}"),
        ])

        try:
            chain = prompt | self.llm
            response = chain.invoke({
                "plan": str(experiment_plan.get("steps", [])) + "\n" +
                        str(experiment_plan.get("variables", {})),
            })
            return response.content
        except Exception as e:
            logger.error(f"模板生成失败: {e}")
            return f"模板生成失败: {e}"

    # --------------------------------------------------
    # 生成分析代码
    # --------------------------------------------------
    def generate_analysis_code(self, experiment_plan: Dict) -> str:
        """
        生成实验数据分析的 Python 代码。
        包含：数据读取、描述性统计、可视化。
        """
        prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一位数据科学家。根据以下实验方案，生成完整的 Python 数据分析代码。
要求：
1. 使用 pandas 进行数据处理
2. 使用 matplotlib/seaborn 进行可视化
3. 包含描述性统计和推断性统计
4. 代码有详细注释
5. 代码可直接运行（使用示例数据）"""),
            ("user", "实验方案：\n变量: {variables}\n步骤: {steps}\n预期结果: {outcomes}"),
        ])

        try:
            chain = prompt | self.llm
            response = chain.invoke({
                "variables": str(experiment_plan.get("variables", {})),
                "steps": str(experiment_plan.get("steps", [])),
                "outcomes": str(experiment_plan.get("expected_outcomes", [])),
            })
            return response.content
        except Exception as e:
            logger.error(f"代码生成失败: {e}")
            return f"# 代码生成失败: {e}"

    # --------------------------------------------------
    # 完整报告（主入口，供 Orchestrator 调用）
    # --------------------------------------------------
    def generate_full_report_from_query(self, query: str) -> str:
        """
        从用户查询直接生成完整的实验设计报告。
        """
        # 1. 从 RAG 知识库检索相关文献
        literature_context = ""
        if self.retriever:
            results = self.retriever.hybrid_search(query, top_k=5)
            literature_context = "\n\n".join([doc.page_content for doc in results])

        # 2. 设计实验方案
        plan = self.design_experiment(query, literature_context)

        # 3. 生成各部分内容
        feasibility = self.analyze_feasibility(plan)
        data_template = self.generate_data_template(plan)
        analysis_code = self.generate_analysis_code(plan)

        # 4. 拼接完整报告
        import json
        report_parts = [
            f"# 实验设计方案：{query}\n",
            "## 1. 实验方案\n",
            f"**研究假设**: {plan.get('hypothesis', '')}\n",
            f"**研究方法**: {plan.get('methodology', '')}\n",
            f"**实验变量**:\n",
            f"- 自变量: {plan.get('variables', {}).get('independent', [])}\n",
            f"- 因变量: {plan.get('variables', {}).get('dependent', [])}\n",
            f"- 控制变量: {plan.get('variables', {}).get('control', [])}\n",
            f"**实验步骤**:\n",
        ]

        for i, step in enumerate(plan.get("steps", []), 1):
            report_parts.append(f"{i}. {step}")

        report_parts.append(f"\n**预期结果**: {plan.get('expected_outcomes', [])}\n")
        report_parts.append(f"**潜在风险**: {plan.get('risks', [])}\n")

        report_parts.append("\n---\n")
        report_parts.append(f"## 2. 可行性分析\n{feasibility}\n")
        report_parts.append(f"\n---\n")
        report_parts.append(f"## 3. 数据记录模板\n{data_template}\n")
        report_parts.append(f"\n---\n")
        report_parts.append(f"## 4. 数据分析代码\n{analysis_code}\n")

        return "\n".join(report_parts)

    def generate_full_report(self, experiment_plan: Dict) -> str:
        """
        从已有实验方案字典生成报告（兼容旧接口）。
        """
        feasibility = self.analyze_feasibility(experiment_plan)
        data_template = self.generate_data_template(experiment_plan)
        analysis_code = self.generate_analysis_code(experiment_plan)

        report_parts = [
            "# 实验设计报告\n",
            f"**研究假设**: {experiment_plan.get('hypothesis', '')}\n",
            f"**研究方法**: {experiment_plan.get('methodology', '')}\n",
            f"## 可行性分析\n{feasibility}\n",
            f"## 数据模板\n{data_template}\n",
            f"## 分析代码\n{analysis_code}\n",
        ]
        return "\n".join(report_parts)
