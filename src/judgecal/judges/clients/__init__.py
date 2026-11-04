"""Chat-completion clients used by :class:`~judgecal.judges.llm.LLMJudge`."""

from judgecal.judges.clients.base import ChatClient, Completion, JudgeCalClientError

__all__ = ["ChatClient", "Completion", "JudgeCalClientError"]
