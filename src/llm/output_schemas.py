from __future__ import annotations

from pydantic import BaseModel, Field


class AnalystAnswer(BaseModel):
    answer: str = Field(description="Final planner-facing answer.")
    limitations: list[str] = Field(default_factory=list, description="Important limitations to show to the planner.")
    numbers_used: list[str] = Field(default_factory=list, description="Numbers or fields used from retrieved context.")
    scope_references: list[str] = Field(default_factory=list, description="Scope references used in the answer.")
