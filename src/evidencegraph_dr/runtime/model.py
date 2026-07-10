import os

from langchain_openai import ChatOpenAI
from pydantic import BaseModel


class ModelSettings(BaseModel):
    api_key: str
    base_url: str
    model: str

    @classmethod
    def from_env(cls) -> "ModelSettings":
        return cls(
            api_key=os.getenv("OPENAI_API_KEY", ""),
            base_url=os.getenv("OPENAI_BASE_URL", ""),
            model=os.getenv("OPENAI_MODEL", ""),
        )


def build_chat_model(settings: ModelSettings, *, temperature: float = 0.0) -> ChatOpenAI:
    if not settings.api_key or not settings.model:
        raise RuntimeError("LangGraph 真实研究模式需要 OPENAI_API_KEY 和 OPENAI_MODEL。")
    return ChatOpenAI(
        api_key=settings.api_key,
        base_url=settings.base_url or None,
        model=settings.model,
        temperature=temperature,
        max_retries=3,
    )
