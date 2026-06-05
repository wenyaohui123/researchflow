"""
ResearchFlow - 中央协调 Agent (Orchestrator)
============================================
基于 LangGraph StateGraph 实现多 Agent 协作。
负责：意图识别 → 任务分解 → Agent 调度 → 结果整合。

LangGraph 核心概念：
  - State：全局共享状态，所有节点都可以读写
  - Node：处理函数，接收 State 并返回更新
  - Edge：节点之间的连接（固定边 / 条件边）
  - 条件边：根据当前状态决定下一步走哪个节点（即"路由"）

工作流图：
  START → classify_intent → route_decision → (search/analysis/review/experiment/qa) → integrate → END
"""

from typing import TypedDict, List, Optional, Dict, Annotated
from enum import Enum

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END, START

from config import LLMConfig
from utils.logger import logger


# ==========================================
# 任务类型枚举
# ==========================================
class TaskType(str, Enum):
    """用户意图分类"""
    LITERATURE_SEARCH = "文献检索"
    LITERATURE_ANALYSIS = "文献分析"
    REVIEW_WRITING = "综述写作"
    EXPERIMENT_DESIGN = "实验设计"
    GENERAL_QA = "通用问答"


# ==========================================
# 全局状态定义（所有节点共享此结构）
# ==========================================
class AgentState(TypedDict):
    """LangGraph 全局状态"""
    # 用户输入
    user_query: str
    task_type: str

    # 各 Agent 的执行结果
    search_results: Optional[str]
    analysis_results: Optional[str]
    review_results: Optional[str]
    experiment_results: Optional[str]
    qa_results: Optional[str]

    # 最终输出
    final_output: str
    status: str
    error_message: str


# ==========================================
# 中央协调 Agent
# ==========================================
class OrchestratorAgent:
    """中央协调 Agent：管理整个多 Agent 工作流"""

    def __init__(self, agents: Optional[Dict] = None):
        """
        Args:
            agents: 各功能 Agent 实例的字典
                    如 {"search": LiteratureSearchAgent(), ...}
        """
        # 初始化 LLM（兼容 DeepSeek 等 OpenAI 兼容 API）
        self.llm = ChatOpenAI(
            model=LLMConfig.DEFAULT_MODEL,
            temperature=LLMConfig.DEFAULT_TEMPERATURE,
            max_tokens=LLMConfig.DEFAULT_MAX_TOKENS,
            api_key=LLMConfig.OPENAI_API_KEY,
            base_url=LLMConfig.OPENAI_API_BASE,
        )

        # 保存各功能 Agent 引用
        self.agents = agents or {}

        # 构建并编译工作流图
        self.graph = self._build_graph()

    # --------------------------------------------------
    # 构建 LangGraph 工作流图
    # --------------------------------------------------
    def _build_graph(self):
        """
        构建状态机工作流。
        节点：classify_intent → route → (各Agent节点) → integrate → END
        """
        # 创建 StateGraph，指定全局状态类型
        graph = StateGraph(AgentState)

        # 添加节点（每个节点是一个处理函数）
        graph.add_node("classify_intent", self._classify_intent_node)
        graph.add_node("run_search", self._run_search_node)
        graph.add_node("run_analysis", self._run_analysis_node)
        graph.add_node("run_review", self._run_review_node)
        graph.add_node("run_experiment", self._run_experiment_node)
        graph.add_node("run_qa", self._run_qa_node)
        graph.add_node("integrate", self._integrate_node)

        # 入口边：START → classify_intent
        graph.add_edge(START, "classify_intent")

        # 条件边：classify_intent → 根据任务类型路由
        graph.add_conditional_edges(
            "classify_intent",
            self._route_decision,
            {
                TaskType.LITERATURE_SEARCH.value: "run_search",
                TaskType.LITERATURE_ANALYSIS.value: "run_analysis",
                TaskType.REVIEW_WRITING.value: "run_review",
                TaskType.EXPERIMENT_DESIGN.value: "run_experiment",
                TaskType.GENERAL_QA.value: "run_qa",
            },
        )

        # 所有 Agent 节点都连接到 integrate
        for node in ["run_search", "run_analysis", "run_review", "run_experiment", "run_qa"]:
            graph.add_edge(node, "integrate")

        # integrate → END
        graph.add_edge("integrate", END)

        # 编译工作流图
        compiled = graph.compile()
        logger.info("工作流图编译完成")
        return compiled

    # --------------------------------------------------
    # 节点1：意图识别
    # --------------------------------------------------
    def _classify_intent_node(self, state: AgentState) -> Dict:
        """
        使用 LLM 对用户请求进行意图分类。
        将自然语言请求映射到 5 种任务类型之一。
        """
        user_query = state["user_query"]
        logger.info(f"开始意图识别: '{user_query[:80]}...'")

        # 构造分类 prompt
        prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一个科研任务分类器。请将用户请求分类为以下类型之一：

1. 文献检索 - 搜索、查找、下载论文或文献
2. 文献分析 - 分析、对比、总结已有文献的内容
3. 综述写作 - 撰写综述、文献回顾、研究总结
4. 实验设计 - 设计实验方案、生成代码、分析可行性
5. 通用问答 - 其他一般性问题

只回复类型名称，不要回复其他内容。"""),
            ("user", "{query}"),
        ])

        try:
            chain = prompt | self.llm
            response = chain.invoke({"query": user_query})
            result_text = response.content.strip()

            # 映射到 TaskType
            intent_map = {
                "文献检索": TaskType.LITERATURE_SEARCH.value,
                "文献分析": TaskType.LITERATURE_ANALYSIS.value,
                "综述写作": TaskType.REVIEW_WRITING.value,
                "实验设计": TaskType.EXPERIMENT_DESIGN.value,
                "通用问答": TaskType.GENERAL_QA.value,
            }

            task_type = intent_map.get(result_text, TaskType.GENERAL_QA.value)

            logger.info(f"意图识别结果: {task_type}")
            return {
                "task_type": task_type,
                "status": "running",
            }

        except Exception as e:
            logger.error(f"意图识别失败: {e}")
            return {
                "task_type": TaskType.GENERAL_QA.value,
                "status": "error",
                "error_message": str(e),
            }

    # --------------------------------------------------
    # 路由决策
    # --------------------------------------------------
    def _route_decision(self, state: AgentState) -> str:
        """根据意图分类结果决定走哪个 Agent 节点"""
        task_type = state.get("task_type", TaskType.GENERAL_QA.value)
        logger.info(f"路由决策: → {task_type}")
        return task_type

    # --------------------------------------------------
    # 节点2-5：各 Agent 执行节点
    # --------------------------------------------------
    def _run_search_node(self, state: AgentState) -> Dict:
        """执行文献检索 Agent"""
        logger.info("执行文献检索 Agent...")
        query = state["user_query"]

        if "search" in self.agents:
            try:
                agent = self.agents["search"]
                papers = agent.search(query)
                summary = agent.generate_summary(papers)
                return {
                    "search_results": summary,
                    "status": "running",
                }
            except Exception as e:
                logger.error(f"文献检索失败: {e}")
                return {"search_results": f"检索失败: {e}", "status": "error"}
        else:
            return {
                "search_results": "文献检索 Agent 未初始化。请确保系统已正确配置。",
                "status": "running",
            }

    def _run_analysis_node(self, state: AgentState) -> Dict:
        """执行文献分析 Agent"""
        logger.info("执行文献分析 Agent...")
        query = state["user_query"]

        if "analysis" in self.agents:
            try:
                agent = self.agents["analysis"]
                report = agent.generate_report_from_query(query)
                return {"analysis_results": report, "status": "running"}
            except Exception as e:
                logger.error(f"文献分析失败: {e}")
                return {"analysis_results": f"分析失败: {e}", "status": "error"}
        else:
            return {
                "analysis_results": "文献分析 Agent 未初始化。请确保系统已正确配置。",
                "status": "running",
            }

    def _run_review_node(self, state: AgentState) -> Dict:
        """执行综述写作 Agent"""
        logger.info("执行综述写作 Agent...")
        query = state["user_query"]

        if "review" in self.agents:
            try:
                agent = self.agents["review"]
                review = agent.write_full_review(query)
                return {"review_results": review, "status": "running"}
            except Exception as e:
                logger.error(f"综述写作失败: {e}")
                return {"review_results": f"综述生成失败: {e}", "status": "error"}
        else:
            return {
                "review_results": "综述写作 Agent 未初始化。请确保系统已正确配置。",
                "status": "running",
            }

    def _run_experiment_node(self, state: AgentState) -> Dict:
        """执行实验设计 Agent"""
        logger.info("执行实验设计 Agent...")
        query = state["user_query"]

        if "experiment" in self.agents:
            try:
                agent = self.agents["experiment"]
                report = agent.generate_full_report_from_query(query)
                return {"experiment_results": report, "status": "running"}
            except Exception as e:
                logger.error(f"实验设计失败: {e}")
                return {"experiment_results": f"实验设计失败: {e}", "status": "error"}
        else:
            return {
                "experiment_results": "实验设计 Agent 未初始化。请确保系统已正确配置。",
                "status": "running",
            }

    def _run_qa_node(self, state: AgentState) -> Dict:
        """通用问答（直接使用 LLM 回答）"""
        logger.info("执行通用问答...")
        query = state["user_query"]

        prompt = ChatPromptTemplate.from_messages([
            ("system", """你是 ResearchFlow 智能科研助手，专门帮助科研工作者。
请用专业但易懂的语言回答问题。如果问题涉及学术研究，请提供有据可查的信息。"""),
            ("user", "{query}"),
        ])

        try:
            chain = prompt | self.llm
            response = chain.invoke({"query": query})
            return {"qa_results": response.content, "status": "running"}
        except Exception as e:
            logger.error(f"通用问答失败: {e}")
            return {"qa_results": f"回答生成失败: {e}", "status": "error"}

    # --------------------------------------------------
    # 节点6：结果整合
    # --------------------------------------------------
    def _integrate_node(self, state: AgentState) -> Dict:
        """
        整合各 Agent 的输出，生成最终结果。
        根据任务类型选择对应的输出。
        """
        task_type = state.get("task_type", TaskType.GENERAL_QA.value)

        # 根据任务类型获取主要结果
        result_map = {
            TaskType.LITERATURE_SEARCH.value: state.get("search_results", ""),
            TaskType.LITERATURE_ANALYSIS.value: state.get("analysis_results", ""),
            TaskType.REVIEW_WRITING.value: state.get("review_results", ""),
            TaskType.EXPERIMENT_DESIGN.value: state.get("experiment_results", ""),
            TaskType.GENERAL_QA.value: state.get("qa_results", ""),
        }

        primary_result = result_map.get(task_type, "")

        # 如果没有对应结果，尝试获取任何可用结果
        if not primary_result:
            for key in ["search_results", "analysis_results", "review_results",
                        "experiment_results", "qa_results"]:
                if state.get(key):
                    primary_result = state[key]
                    break

        # 构建最终输出
        final_output = primary_result or "抱歉，未能生成有效结果。请尝试重新描述你的请求。"

        status = state.get("status", "success")
        if status != "error":
            status = "success"

        logger.info(f"结果整合完成 | 任务类型: {task_type} | 状态: {status}")

        return {
            "final_output": final_output,
            "status": status,
        }

    # --------------------------------------------------
    # 公共接口
    # --------------------------------------------------
    def run(self, user_query: str) -> Dict:
        """
        执行完整的工作流。

        Args:
            user_query: 用户的自然语言请求

        Returns:
            包含 final_output、status、task_type 等的字典
        """
        logger.info(f"===== 新请求 =====\n{user_query[:100]}")

        # 初始化状态
        initial_state: AgentState = {
            "user_query": user_query,
            "task_type": "",
            "search_results": None,
            "analysis_results": None,
            "review_results": None,
            "experiment_results": None,
            "qa_results": None,
            "final_output": "",
            "status": "pending",
            "error_message": "",
        }

        try:
            # 执行工作流
            final_state = self.graph.invoke(initial_state)
            logger.info(f"===== 请求完成 | 状态: {final_state['status']} =====")
            return final_state

        except Exception as e:
            logger.error(f"工作流执行异常: {e}")
            return {
                **initial_state,
                "status": "error",
                "error_message": str(e),
                "final_output": f"系统错误: {e}",
            }
