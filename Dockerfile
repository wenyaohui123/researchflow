# ==========================================
# ResearchFlow Dockerfile
# ==========================================
FROM python:3.11-slim

# 设置工作目录
WORKDIR /app

# 安装系统依赖（weasyprint 需要）
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpango-1.0-0 \
    libpangocairo-1.0-0 \
    libgdk-pixbuf2.0-0 \
    libffi-dev \
    shared-mime-info \
    && rm -rf /var/lib/apt/lists/*

# 复制依赖文件并安装
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制项目文件
COPY . .

# 创建数据目录
RUN mkdir -p data/uploads data/outputs chroma_db

# 暴露 Streamlit 端口
EXPOSE 8501

# 健康检查
HEALTHCHECK CMD curl -f http://localhost:8501/_stcore/health || exit 1

# 启动应用
ENTRYPOINT ["streamlit", "run", "main.py", "--server.port=8501", "--server.address=0.0.0.0"]
