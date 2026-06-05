"""
ResearchFlow - Streamlit 入口文件
=================================
运行方式: streamlit run main.py

前端架构：
  ┌─────────────────────────────────────────────┐
  │ 侧边栏            │ 主聊天区                 │
  │ ─────────         │ ─────────                │
  │ API 密钥配置       │ 聊天窗口（对话历史）      │
  │ 模型参数           │                          │
  │ RAG 参数          │ 文件上传                  │
  │ 知识库管理         │ 功能按钮（清空/导出）      │
  └─────────────────────────────────────────────┘
"""

import os
import sys
import streamlit as st
from pathlib import Path

# 将项目根目录添加到 Python 路径
project_root = Path(__file__).parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


# ==========================================
# 页面基础配置
# ==========================================
st.set_page_config(
    page_title="ResearchFlow - 智能科研文献助手",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 自定义 CSS（让界面更美观）
st.markdown("""
<style>
    .main-header {
        font-size: 2rem;
        font-weight: bold;
        color: #1a1a2e;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 0.9rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .stChatMessage {
        padding: 1rem;
    }
    .agent-status {
        background: #f0f2f6;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        margin: 0.5rem 0;
        font-size: 0.85rem;
        color: #555;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# 初始化 Session State
# ==========================================
def init_session_state():
    """初始化所有 session state 变量"""
    defaults = {
        "messages": [],                # 对话历史
        "orchestrator": None,          # 协调器实例
        "vector_store": None,          # 向量数据库实例
        "retriever": None,             # 检索器实例
        "long_term_memory": None,      # 长期记忆
        "knowledge_base_ready": False, # 知识库是否初始化
        "api_key_valid": False,        # API Key 是否已配置
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()


# ==========================================
# 初始化系统组件
# ==========================================
def initialize_system(config: dict):
    """
    根据用户配置的 API Key 初始化系统组件。
    只有在 API Key 有效时才初始化，避免启动时报错。
    """
    openai_key = config.get("openai_key", "")
    if not openai_key:
        return False

    # 设置环境变量（让 config.py 能读取到）
    os.environ["OPENAI_API_KEY"] = openai_key
    # 同步 API Base 地址（支持 DeepSeek 等兼容 API）
    api_base = config.get("api_base", "")
    if api_base:
        os.environ["OPENAI_API_BASE"] = api_base

    try:
        # 导入各模块
        from config import LLMConfig, RAGConfig
        LLMConfig.OPENAI_API_KEY = openai_key
        LLMConfig.OPENAI_API_BASE = api_base or "https://api.deepseek.com"
        LLMConfig.DEFAULT_MODEL = config.get("model_name", "deepseek-chat")
        LLMConfig.DEFAULT_TEMPERATURE = config.get("temperature", 0.3)
        LLMConfig.DEFAULT_MAX_TOKENS = config.get("max_tokens", 4096)

        from rag.vector_store import VectorStore
        from rag.retriever import HybridRetriever
        from memory.long_term_memory import LongTermMemory
        from agents.orchestrator import OrchestratorAgent
        from agents.literature_search import LiteratureSearchAgent
        from agents.literature_analysis import LiteratureAnalysisAgent
        from agents.review_writing import ReviewWritingAgent
        from agents.experiment_design import ExperimentDesignAgent

        # 初始化 RAG
        if st.session_state.vector_store is None:
            st.session_state.vector_store = VectorStore()

        if st.session_state.retriever is None:
            st.session_state.retriever = HybridRetriever(st.session_state.vector_store)

        # 初始化记忆
        if st.session_state.long_term_memory is None:
            st.session_state.long_term_memory = LongTermMemory()

        # 初始化各功能 Agent
        retriever = st.session_state.retriever
        agents = {
            "search": LiteratureSearchAgent(),
            "analysis": LiteratureAnalysisAgent(retriever=retriever),
            "review": ReviewWritingAgent(retriever=retriever),
            "experiment": ExperimentDesignAgent(retriever=retriever),
        }

        # 初始化协调器
        if st.session_state.orchestrator is None:
            st.session_state.orchestrator = OrchestratorAgent(agents=agents)

        st.session_state.api_key_valid = True
        st.session_state.knowledge_base_ready = True
        return True

    except Exception as e:
        st.error(f"系统初始化失败: {e}")
        return False


# ==========================================
# 处理文件上传
# ==========================================
def process_uploaded_files(uploaded_files, config: dict):
    """
    处理用户上传的文件：加载 → 分块 → 存入向量数据库。
    """
    if not uploaded_files or not st.session_state.knowledge_base_ready:
        return

    from rag.document_loader import DocumentLoader
    from rag.text_splitter import AcademicTextSplitter
    from config import PathConfig
    import tempfile

    loader = DocumentLoader()
    splitter = AcademicTextSplitter(
        chunk_size=config.get("chunk_size", 1000),
        chunk_overlap=200,
    )

    all_chunks = []
    for uploaded_file in uploaded_files:
        with st.spinner(f"正在处理: {uploaded_file.name}"):
            # 保存临时文件
            suffix = Path(uploaded_file.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=PathConfig.UPLOADS_DIR) as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name

            try:
                # 加载文档
                docs = loader.load_file(tmp_path)
                # 分块
                chunks = splitter.split_documents(docs)
                # 添加文件名元数据
                for chunk in chunks:
                    chunk.metadata["uploaded_filename"] = uploaded_file.name
                all_chunks.extend(chunks)
                st.success(f"✅ {uploaded_file.name}: 提取 {len(docs)} 页, 分块 {len(chunks)} 个")
            except Exception as e:
                st.error(f"❌ {uploaded_file.name}: 处理失败 - {e}")
            finally:
                # 清理临时文件
                Path(tmp_path).unlink(missing_ok=True)

    # 批量添加到向量数据库
    if all_chunks:
        with st.spinner(f"正在向量化 {len(all_chunks)} 个文档块..."):
            count = st.session_state.vector_store.add_documents(all_chunks)
            st.success(f"✅ 成功添加 {count} 个文档块到知识库")

            # 重建 BM25 索引（包含所有已索引文档）
            # 从向量数据库获取所有文档来构建 BM25
            info = st.session_state.vector_store.get_collection_info()
            st.info(f"📊 知识库统计: {info['total_documents']} 个文档块")


# ==========================================
# 侧边栏
# ==========================================
def render_sidebar():
    """渲染侧边栏"""
    # 从 .env 配置加载默认值
    from config import LLMConfig, RAGConfig

    with st.sidebar:
        # 标题
        st.markdown('<div class="main-header">⚙️ 系统设置</div>', unsafe_allow_html=True)
        st.markdown("---")

        # --- API 密钥配置 ---
        st.subheader("🔑 API 密钥")
        openai_key = st.text_input(
            "DeepSeek API Key",
            type="password",
            key="openai_key_input",
            value=st.session_state.get("config", {}).get("openai_key") or LLMConfig.OPENAI_API_KEY,
            help="必填，DeepSeek 开放平台: https://platform.deepseek.com",
        )
        api_base = st.text_input(
            "API Base URL",
            value=st.session_state.get("config", {}).get("api_base") or LLMConfig.OPENAI_API_BASE,
            key="api_base_input",
            help="DeepSeek: https://api.deepseek.com  |  OpenAI: https://api.openai.com/v1",
        )
        anthropic_key = st.text_input(
            "Anthropic API Key（可选）",
            type="password",
            key="anthropic_key",
            value=st.session_state.get("config", {}).get("anthropic_key") or LLMConfig.ANTHROPIC_API_KEY,
        )
        cohere_key = st.text_input(
            "Cohere API Key（可选）",
            type="password",
            key="cohere_key",
            value=st.session_state.get("config", {}).get("cohere_key") or LLMConfig.COHERE_API_KEY,
            help="用于检索结果重排序，可选",
        )

        # --- 模型配置 ---
        st.markdown("---")
        st.subheader("🤖 模型参数")
        model_name = st.selectbox(
            "选择模型",
            ["deepseek-chat", "deepseek-reasoner", "gpt-4o", "gpt-4o-mini"],
            key="model_name",
            index=0 if LLMConfig.DEFAULT_MODEL not in ["deepseek-chat", "deepseek-reasoner", "gpt-4o", "gpt-4o-mini"]
                  else ["deepseek-chat", "deepseek-reasoner", "gpt-4o", "gpt-4o-mini"].index(LLMConfig.DEFAULT_MODEL),
            help="deepseek-chat 性价比高，deepseek-reasoner 推理能力更强",
        )
        temperature = st.slider("Temperature（创造性）", 0.0, 1.0, LLMConfig.DEFAULT_TEMPERATURE, 0.05,
                                help="越高越有创造性，越低越稳定")
        max_tokens = st.slider("Max Tokens", 512, 8192, LLMConfig.DEFAULT_MAX_TOKENS, 256)

        # --- RAG 配置 ---
        st.markdown("---")
        st.subheader("📊 RAG 参数")
        top_k = st.slider("检索数量 (Top-K)", 1, 20, RAGConfig.TOP_K, help="每次检索返回的文档块数量")
        chunk_size = st.slider("分块大小", 500, 2000, RAGConfig.CHUNK_SIZE, 100, help="文档分块时的字符数")

        # --- 知识库管理 ---
        st.markdown("---")
        st.subheader("📂 知识库管理")

        if st.session_state.knowledge_base_ready and st.session_state.vector_store:
            info = st.session_state.vector_store.get_collection_info()
            st.metric("知识库文档块数", info["total_documents"])

            if st.button("🗑️ 清空知识库", type="secondary"):
                st.session_state.vector_store.delete_collection()
                st.success("知识库已清空")
                st.rerun()
        else:
            st.info("请先配置 API Key 并初始化系统")

        # 保存配置
        config = {
            "openai_key": openai_key,
            "api_base": api_base,
            "anthropic_key": anthropic_key,
            "cohere_key": cohere_key,
            "model_name": model_name,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_k": top_k,
            "chunk_size": chunk_size,
        }
        st.session_state["config"] = config

        # --- 文件上传 ---
        st.markdown("---")
        st.subheader("📎 上传文献")
        uploaded_files = st.file_uploader(
            "支持 PDF、Word、Markdown 文件",
            type=["pdf", "docx", "md", "txt"],
            accept_multiple_files=True,
            key="file_uploader",
        )

        if uploaded_files and st.button("📤 处理上传文件"):
            if not st.session_state.api_key_valid:
                st.warning("请先配置有效的 DeepSeek API Key")
            else:
                process_uploaded_files(uploaded_files, config)

        # --- 系统状态 ---
        st.markdown("---")
        if st.session_state.api_key_valid:
            st.success("✅ 系统已就绪")
        else:
            st.warning("⚠️ 未配置 API Key")


# ==========================================
# 主聊天界面
# ==========================================
def render_main():
    """渲染主聊天区域"""
    # 标题区域
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown('<div class="main-header">📚 ResearchFlow</div>', unsafe_allow_html=True)
        st.markdown('<div class="sub-header">智能科研文献助手 · 多Agent系统 | '
                     '支持文献检索、分析、综述写作和实验设计</div>', unsafe_allow_html=True)

    # 初始化系统
    config = st.session_state.get("config", {})
    if config.get("openai_key"):
        if not st.session_state.api_key_valid:
            with st.spinner("正在初始化系统..."):
                initialize_system(config)

    # 显示对话历史
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # 用户输入框
    if prompt := st.chat_input(
        "输入你的问题，例如：帮我检索关于 Transformer 架构的最新论文"
    ):
        # 显示用户消息
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # AI 回复
        with st.chat_message("assistant"):
            if not st.session_state.api_key_valid:
                response = "⚠️ 请先在左侧侧边栏配置有效的 DeepSeek API Key。"
                st.markdown(response)
            else:
                # 显示处理状态
                status_container = st.empty()
                status_container.markdown(
                    '<div class="agent-status">🔄 正在分析你的请求...</div>',
                    unsafe_allow_html=True,
                )

                try:
                    # 调用协调器
                    result = st.session_state.orchestrator.run(prompt)
                    task_type = result.get("task_type", "未知")

                    # 更新状态显示
                    status_container.markdown(
                        f'<div class="agent-status">'
                        f'📋 任务类型: <b>{task_type}</b> | '
                        f'状态: <b>{result.get("status", "unknown")}</b></div>',
                        unsafe_allow_html=True,
                    )

                    response = result.get("final_output", "未能生成有效结果。")
                    st.markdown(response)

                    # 记录到长期记忆
                    if st.session_state.long_term_memory:
                        st.session_state.long_term_memory.add_search_record(prompt, 1)

                except Exception as e:
                    response = f"❌ 系统错误: {e}\n\n请检查 API Key 是否有效，或稍后重试。"
                    st.markdown(response)

            st.session_state.messages.append({"role": "assistant", "content": response})

    # 底部功能按钮
    st.markdown("---")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        if st.button("🗑️ 清空对话"):
            st.session_state.messages = []
            st.rerun()

    with col2:
        if st.button("💾 导出为 Markdown"):
            if st.session_state.messages:
                content = "\n\n".join([
                    f"**{m['role'].upper()}**: {m['content']}"
                    for m in st.session_state.messages
                ])
                from utils.exporters import export_to_markdown
                from config import PathConfig
                path = export_to_markdown(content, str(PathConfig.OUTPUTS_DIR / "conversation.md"))
                st.success(f"已导出至: {path}")

    with col3:
        if st.button("📄 导出为 Word"):
            if st.session_state.messages:
                content = "\n\n".join([
                    f"**{m['role'].upper()}**: {m['content']}"
                    for m in st.session_state.messages
                ])
                from utils.exporters import export_to_word
                from config import PathConfig
                path = export_to_word(
                    content,
                    str(PathConfig.OUTPUTS_DIR / "conversation.docx"),
                    title="ResearchFlow 对话记录",
                )
                st.success(f"已导出至: {path}")

    with col4:
        # 快捷提问示例
        with st.popover("💡 示例提问"):
            st.markdown("""
**文献检索类：**
- 帮我检索关于 Transformer 架构的最新论文
- 搜索近3年关于 RAG 技术的高引用论文

**文献分析类：**
- 分析知识库中关于 LLM 对齐技术的文献
- 对比 RLHF 和 DPO 两种方法的异同

**综述写作类：**
- 帮我写一篇关于大语言模型 Agent 技术的综述
- 生成一份多模态大模型的研究综述大纲

**实验设计类：**
- 设计一个评估 RAG 检索效果的实验
- 帮我设计 LLM 微调实验方案
            """)


# ==========================================
# 程序入口
# ==========================================
if __name__ == "__main__":
    render_sidebar()
    render_main()
