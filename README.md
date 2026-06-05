# ResearchFlow - 智能科研文献助手

> 基于 LangChain + LangGraph 的多 Agent 科研文献助手系统，支持文献检索、深度分析、综述写作和实验设计。

## 项目概述

ResearchFlow 是一个模块化的多 Agent 系统，专为科研工作者设计。系统集成了 RAG（检索增强生成）、多 Agent 协作、向量数据库检索等当前 AI 工程领域的核心技术，能够自动化完成文献检索、文献分析、综述撰写和实验方案生成等科研任务。

## 系统架构

```
┌─────────────────────────────────────────────────────────┐
│                  用户交互层 (Streamlit)                  │
│          聊天窗口 | 文件上传 | 参数配置 | 结果导出          │
└───────────────────────────┬─────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────┐
│              中央协调 Agent (LangGraph StateGraph)       │
│       意图识别 → 任务路由 → Agent 调度 → 结果整合          │
└─┬─────────────┬─────────────┬─────────────┬─────────────┘
  │             │             │             │
┌─▼─────────┐ ┌─▼─────────┐ ┌─▼─────────┐ ┌─▼─────────┐
│ 文献检索   │ │ 文献分析   │ │ 综述写作   │ │ 实验设计   │
│ Agent     │ │ Agent     │ │ Agent     │ │ Agent     │
│ ArXiv +   │ │ RAG分析 + │ │ 大纲生成 + │ │ 方案 +    │
│ Scholar   │ │ 对比分析   │ │ 分章撰写   │ │ 代码生成   │
└─┬─────────┘ └─┬─────────┘ └─┬─────────┘ └─┬─────────┘
  │             │             │             │
┌─▼─────────────────────────────────────────▼─────────────┐
│                  共享工具集 & 记忆系统                    │
├─────────────────────────────────────────────────────────┤
│ 工具集：PDF 解析 | ArXiv API | Google Scholar | 导出工具 │
│ 记忆系统：短期对话记忆 | 长期研究记忆 | 向量知识库        │
│ RAG 系统：OpenAI Embedding + Chroma + BM25 混合检索      │
└─────────────────────────────────────────────────────────┘
```

## 技术栈

| 类别 | 技术 | 用途 |
|------|------|------|
| Agent 框架 | LangChain v0.2 | LLM 调用、Prompt 管理 |
| 多 Agent 协作 | LangGraph | 状态机工作流、任务编排 |
| 向量数据库 | Chroma | 本地向量存储与检索 |
| 文本向量化 | OpenAI Embeddings | 文本 → 向量 |
| LLM | GPT-4o | 核心推理与生成 |
| 混合检索 | BM25 + 向量检索 | RRF 加权融合 |
| 前端 | Streamlit | 交互式 Web 界面 |
| 文档处理 | PDFPlumber / python-docx | PDF/Word 解析 |
| 容器化 | Docker | 一键部署 |

## 核心功能

### 1. 高性能 RAG 系统
- 支持 PDF、Word、Markdown 三种文档格式解析
- 学术文献优化的分块策略（语义分块 + 保留章节标题）
- **混合检索**：语义检索（Chroma）+ BM25 关键词检索，RRF 融合排序
- 增量更新知识库，自动去重
- 可选 Cohere Rerank 二次排序

### 2. 中央协调 Agent
- 基于 LangGraph StateGraph 的状态管理工作流
- LLM 驱动的意图识别（自动分类为 5 种任务类型）
- 条件路由：根据意图自动分发到对应 Agent
- 异常处理与错误反馈

### 3. 文献检索 Agent
- 集成 ArXiv API 和 Google Scholar
- LLM 驱动的关键词自动扩展
- 多源搜索 + 去重 + 排序
- PDF 自动下载并索引到 RAG 知识库

### 4. 文献分析 Agent
- 单篇文献结构化信息提取（背景/方法/实验/结论/局限）
- 多篇文献横向对比分析
- 研究空白识别与未来方向建议
- 文本格式思维导图生成

### 5. 综述写作 Agent
- 自动生成综述大纲（支持用户修改）
- 基于 RAG 知识库分章节撰写
- 自动引用管理（APA/MLA/GB/T 7714 格式）
- 输出完整 Markdown 格式综述文档

### 6. 实验设计 Agent
- 基于文献生成完整实验方案
- 可行性分析与风险评估
- 数据记录模板自动生成
- Python 分析代码自动生成

### 7. 记忆系统
- **短期记忆**：对话历史管理，上下文窗口控制
- **长期记忆**：研究兴趣、已读文献、笔记持久化存储

## 快速开始

### 方式一：本地运行

#### 1. 克隆项目

```bash
cd researchflow
```

#### 2. 创建虚拟环境

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

#### 3. 安装依赖

```bash
pip install -r requirements.txt
```

#### 4. 配置环境变量

```bash
# 复制示例配置文件
cp .env.example .env

# 编辑 .env，填入你的 API Key
# 必填：OPENAI_API_KEY
# 可选：ANTHROPIC_API_KEY、COHERE_API_KEY
```

#### 5. 启动应用

```bash
streamlit run main.py
```

浏览器会自动打开 `http://localhost:8501`。

### 方式二：Docker 部署

#### 1. 准备 .env 文件

```bash
cp .env.example .env
# 编辑 .env 填入 API Key
```

#### 2. 一键启动

```bash
docker-compose up -d
```

访问 `http://localhost:8501`。

## 使用指南

### 第一步：配置 API Key
在左侧侧边栏填入 OpenAI API Key，系统会自动初始化所有组件。

### 第二步：上传文献（可选）
通过侧边栏上传 PDF/Word/Markdown 格式的文献，系统会自动解析并索引到知识库。

### 第三步：开始对话
直接在聊天窗口输入你的需求，系统会自动识别意图并调用对应的 Agent：

| 你说的话 | 触发的 Agent |
|---------|-------------|
| "搜索 Transformer 最新论文" | 文献检索 Agent |
| "分析知识库中关于 RAG 的文献" | 文献分析 Agent |
| "写一篇 LLM Agent 综述" | 综述写作 Agent |
| "设计一个模型评估实验" | 实验设计 Agent |
| "什么是 attention mechanism" | 通用问答 |

### 第四步：导出结果
使用底部按钮将对话或生成的文档导出为 Markdown 或 Word 格式。

## 项目结构

```
researchflow/
├── main.py                 # Streamlit 入口文件
├── config.py               # 配置管理（从 .env 读取）
├── requirements.txt        # Python 依赖
├── Dockerfile              # Docker 镜像定义
├── docker-compose.yml      # Docker Compose 编排
├── .env.example            # 环境变量模板
│
├── agents/                 # Agent 模块
│   ├── orchestrator.py     # 中央协调 Agent（LangGraph StateGraph）
│   ├── literature_search.py # 文献检索 Agent
│   ├── literature_analysis.py # 文献分析 Agent
│   ├── review_writing.py   # 综述写作 Agent
│   └── experiment_design.py # 实验设计 Agent
│
├── rag/                    # RAG 系统
│   ├── document_loader.py  # 文档加载（PDF/Word/Markdown）
│   ├── text_splitter.py    # 学术文献分块器
│   ├── vector_store.py     # Chroma 向量数据库
│   └── retriever.py        # 混合检索器（语义 + BM25）
│
├── memory/                 # 记忆系统
│   ├── short_term_memory.py # 短期对话记忆
│   └── long_term_memory.py  # 长期持久化记忆
│
├── tools/                  # 工具集
│   ├── arxiv_tool.py       # ArXiv API 工具
│   ├── google_scholar_tool.py # Google Scholar 工具
│   └── pdf_parser.py       # PDF 解析工具
│
└── utils/                  # 工具函数
    ├── logger.py           # 日志工具
    └── exporters.py        # 文件导出（MD/Word/PDF）
```

## 扩展开发

### 添加新的 Agent

1. 在 `agents/` 目录创建新文件（如 `code_generation.py`）
2. 实现 Agent 类，包含核心方法
3. 在 `orchestrator.py` 中添加新的 `TaskType` 和路由节点
4. 在 `main.py` 中初始化新 Agent

### 添加新的检索来源

1. 在 `tools/` 目录创建新的工具文件
2. 实现搜索接口
3. 在 `literature_search.py` 的 `sources` 参数中注册

### 自定义 Prompt

各 Agent 的 Prompt 模板使用 LangChain 的 `ChatPromptTemplate`，可以直接在对应文件中修改。

## 环境要求

- Python 3.10+
- OpenAI API Key（必需）
- 8GB+ 内存（Chroma + LLM 调用）
- Docker（可选，用于容器化部署）

## License

MIT License
