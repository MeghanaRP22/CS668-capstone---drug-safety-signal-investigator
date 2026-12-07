"""Structured outputs shared by every LLM method."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Claim(BaseModel):
    text: str = Field(description="One factual statement about the evidence.")
    evidence_ids: list[str] = Field(default_factory=list, description="IDs such as E1 of the evidence that supports it.")


class Report(BaseModel):
    verdict: Literal["new signal", "known", "insufficient"] = Field(
        description="'new signal' = evidence suggests an association not yet in the label; "
                    "'known' = already in the label at the cut-off; 'insufficient' = not enough evidence.")
    score: float = Field(ge=0, le=1, description="Confidence from 0 to 1 that this is a real, new safety signal.")
    claims: list[Claim] = Field(default_factory=list)
    summary: str = Field(default="", description="Two or three sentences explaining the verdict.")


class ClaimList(BaseModel):
    claims: list[Claim] = Field(default_factory=list)


class ClaimCheck(BaseModel):
    supported: bool = Field(description="True only if the evidence clearly states or directly implies the claim.")
    reason: str = ""
