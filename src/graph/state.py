import operator
from typing import Annotated, Sequence, TypedDict

from langchain_core.messages import BaseMessage


class RAGState(TypedDict):
    query: str
    messages: Annotated[Sequence[BaseMessage], operator.add]
    retrieval_mode: str
    text_results: list[dict]
    image_results: list[dict]
    context: str
    conversation_context: str
    answer: str
    citations: list[dict]
    provider: str
    model: str
    temperature: float
