"""
ResearchFlow - 短期记忆
======================
保存当前对话历史，管理上下文窗口。
"""

from typing import List, Dict
from collections import deque

from utils.logger import logger


class ShortTermMemory:
    """短期对话记忆，管理当前会话的对话历史"""

    def __init__(self, max_turns: int = 20, max_tokens: int = 4000):
        """
        Args:
            max_turns: 最大保留的对话轮数
            max_tokens: 上下文最大 token 数
        """
        self.max_turns = max_turns
        self.max_tokens = max_tokens
        # 使用双端队列自动淘汰旧消息
        self.history: deque = deque(maxlen=max_turns * 2)

    def add_message(self, role: str, content: str):
        """
        添加一条消息到对话历史。

        Args:
            role: 消息角色 ("user" / "assistant" / "system")
            content: 消息内容
        """
        self.history.append({"role": role, "content": content})

    def get_history(self, last_n: int | None = None) -> List[Dict[str, str]]:
        """
        获取对话历史。

        Args:
            last_n: 只返回最近 N 条消息，None 表示全部

        Returns:
            消息列表
        """
        if last_n:
            return list(self.history)[-last_n:]
        return list(self.history)

    def get_context_string(self, last_n: int | None = None) -> str:
        """将对话历史格式化为字符串，用于注入 prompt"""
        messages = self.get_history(last_n)
        context_parts = []
        for msg in messages:
            prefix = "用户" if msg["role"] == "user" else "助手"
            context_parts.append(f"{prefix}: {msg['content']}")
        return "\n".join(context_parts)

    def clear(self):
        """清空对话历史"""
        self.history.clear()
        logger.info("短期记忆已清空")

    def __len__(self):
        return len(self.history)
