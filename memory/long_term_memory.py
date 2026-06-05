"""
ResearchFlow - 长期记忆
======================
持久化存储用户研究兴趣、已读文献、笔记等信息。
使用 JSON 文件实现简单持久化。
"""

import json
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime

from config import PathConfig
from utils.logger import logger


class LongTermMemory:
    """长期记忆：持久化存储用户的研究相关信息"""

    def __init__(self, storage_path: str | Path | None = None):
        """
        Args:
            storage_path: 长期记忆 JSON 文件路径
        """
        self.storage_path = Path(storage_path or PathConfig.DATA_DIR / "long_term_memory.json")
        self.data: Dict = self._load()

    def _load(self) -> Dict:
        """从文件加载长期记忆"""
        if self.storage_path.exists():
            try:
                with open(self.storage_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                logger.warning("长期记忆文件损坏，使用默认值")

        return {
            "research_interests": [],   # 用户研究兴趣
            "read_papers": [],          # 已读文献列表
            "notes": [],                # 用户笔记和标注
            "search_history": [],       # 搜索历史
            "created_at": datetime.now().isoformat(),
        }

    def save(self):
        """将当前数据保存到文件"""
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.storage_path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)

    # ---- 研究兴趣 ----
    def add_interest(self, interest: str):
        """添加研究兴趣"""
        if interest not in self.data["research_interests"]:
            self.data["research_interests"].append(interest)
            self.save()

    def get_interests(self) -> List[str]:
        """获取所有研究兴趣"""
        return self.data["research_interests"]

    # ---- 已读文献 ----
    def add_read_paper(self, paper_info: Dict):
        """
        记录已读文献。
        paper_info 应包含: title, authors, year, source 等
        """
        paper_info["read_at"] = datetime.now().isoformat()
        self.data["read_papers"].append(paper_info)
        self.save()

    def get_read_papers(self) -> List[Dict]:
        """获取已读文献列表"""
        return self.data["read_papers"]

    # ---- 笔记 ----
    def add_note(self, note: str, paper_title: str = ""):
        """添加笔记"""
        self.data["notes"].append({
            "content": note,
            "paper_title": paper_title,
            "created_at": datetime.now().isoformat(),
        })
        self.save()

    def get_notes(self, paper_title: str = "") -> List[Dict]:
        """获取笔记，可按论文标题筛选"""
        if paper_title:
            return [n for n in self.data["notes"] if n.get("paper_title") == paper_title]
        return self.data["notes"]

    # ---- 搜索历史 ----
    def add_search_record(self, query: str, results_count: int):
        """记录搜索历史"""
        self.data["search_history"].append({
            "query": query,
            "results_count": results_count,
            "searched_at": datetime.now().isoformat(),
        })
        self.save()

    def get_relevant_memories(self, query: str, top_k: int = 3) -> List[str]:
        """
        根据当前查询检索相关的长期记忆。
        简单实现：基于关键词匹配。

        Returns:
            相关的记忆片段列表
        """
        relevant = []
        query_lower = query.lower()

        # 从研究兴趣中匹配
        for interest in self.data["research_interests"]:
            if any(word in interest.lower() for word in query_lower.split()):
                relevant.append(f"研究兴趣: {interest}")

        # 从已读文献中匹配
        for paper in self.data["read_papers"]:
            title = paper.get("title", "")
            if any(word in title.lower() for word in query_lower.split()):
                relevant.append(f"已读文献: {title}")

        return relevant[:top_k]
