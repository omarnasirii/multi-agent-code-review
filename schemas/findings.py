"""
Pydantic schemas for structured findings output.
"""
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from enum import Enum


class Severity(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class ReviewFinding(BaseModel):
    file: str
    line: int
    severity: Severity
    rule_id: str
    description: str
    suggestion: str = ""
    confidence: float = Field(ge=0.0, le=1.0, default=0.8)
    auto_fixable: bool = False
    agent: str = ""


class AgentOutput(BaseModel):
    agent: str
    findings: List[ReviewFinding]
    metadata: Dict[str, Any] = {}


class EvalCase(BaseModel):
    id: str
    file: str
    diff: str
    expected_findings: List[ReviewFinding]
    description: str = ""


class EvalResult(BaseModel):
    case_id: str
    agent: str
    predicted: List[ReviewFinding]
    expected: List[ReviewFinding]
    precision: float
    recall: float
    f1: float
    false_positives: int
    false_negatives: int