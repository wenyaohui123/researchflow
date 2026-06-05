"""
ResearchFlow 配置管理模块
========================
集中管理所有配置项，优先从环境变量读取，提供合理的默认值。
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# 加载 .env 文件（如果存在）
load_dotenv()


# ==========================================
# LLM 配置
# ==========================================
class LLMConfig:
    """大模型相关配置"""
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    # API 地址：DeepSeek = https://api.deepseek.com，OpenAI = https://api.openai.com/v1
    OPENAI_API_BASE: str = os.getenv("OPENAI_API_BASE", "https://api.deepseek.com")
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
    COHERE_API_KEY: str = os.getenv("COHERE_API_KEY", "")

    DEFAULT_MODEL: str = os.getenv("DEFAULT_MODEL", "deepseek-chat")
    DEFAULT_TEMPERATURE: float = float(os.getenv("DEFAULT_TEMPERATURE", "0.3"))
    DEFAULT_MAX_TOKENS: int = int(os.getenv("DEFAULT_MAX_TOKENS", "4096"))


# ==========================================
# RAG 配置
# ==========================================
class RAGConfig:
    """RAG 系统相关配置"""
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    TOP_K: int = int(os.getenv("TOP_K", "5"))
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    # Embedding API 可以独立配置（DeepSeek 不提供 Embedding，需要另外的服务）
    EMBEDDING_API_KEY: str = os.getenv("EMBEDDING_API_KEY", "") or os.getenv("OPENAI_API_KEY", "")
    EMBEDDING_API_BASE: str = os.getenv("EMBEDDING_API_BASE", "") or os.getenv("OPENAI_API_BASE", "")


# ==========================================
# 向量数据库配置
# ==========================================
class ChromaConfig:
    """Chroma 向量数据库配置"""
    PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    COLLECTION_NAME: str = os.getenv("CHROMA_COLLECTION_NAME", "researchflow_docs")


# ==========================================
# 项目路径配置
# ==========================================
class PathConfig:
    """项目路径配置"""
    BASE_DIR: Path = Path(__file__).parent
    DATA_DIR: Path = BASE_DIR / "data"
    UPLOADS_DIR: Path = DATA_DIR / "uploads"
    OUTPUTS_DIR: Path = DATA_DIR / "outputs"

    @classmethod
    def init_dirs(cls):
        """初始化必要的目录"""
        cls.DATA_DIR.mkdir(parents=True, exist_ok=True)
        cls.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        cls.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


# 初始化目录
PathConfig.init_dirs()
