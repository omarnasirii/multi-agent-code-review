"""
Logic Agent: Bug patterns, edge cases, type safety, test coverage.
"""
from typing import List, Dict, Any
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from schemas.findings import ReviewFinding, AgentOutput
from tools.static_analysis import run_mypy


class LogicAgent:
    def __init__(self, llm: ChatOpenAI, rag: HybridRetriever):
        self.llm = llm
        self.rag = rag
    
    def analyze(self, diff: str, files: List[str], rag_context: Dict) -> AgentOutput:
        # Static type checking
        mypy_results = run_mypy(files)
        
        # LLM analysis for logic bugs
        prompt = self._build_prompt(diff, files, rag_context, mypy_results)
        response = self.llm.invoke(prompt)
        
        findings = self._parse_findings(response.content)
        findings.extend(self._convert_mypy(mypy_results))
        
        return AgentOutput(agent="logic", findings=findings)
    
    def _build_prompt(self, diff: str, files: List[str], rag_context: Dict, mypy: List) -> str:
        patterns = rag_context.get("bug_patterns", "No known bug patterns.")
        
        return f"""You are a logic/code correctness reviewer. Find bugs, edge cases, and type issues.

**Known Bug Patterns in Codebase:**
{patterns}

**Mypy Results:** {len(mypy)} type errors

**Files:** {', '.join(files)}

**PR Diff:**
```diff
{diff[:12000]}
```

**Look for:**
- Off-by-one errors
- Null/None handling
- Exception handling gaps
- Race conditions
- Incorrect loop bounds
- Missing validation
- Test coverage gaps
- Type mismatches not caught by mypy

Output JSON array: file, line, severity (medium/high), rule_id (LOGIC-XXX), description, suggestion, confidence."""
    
    def _parse_findings(self, content: str) -> List[ReviewFinding]:
        import json
        try:
            data = json.loads(content)
            return [ReviewFinding(**item) for item in data]
        except:
            return []
    
    def _convert_mypy(self, results: List) -> List[ReviewFinding]:
        findings = []
        for r in results:
            findings.append(ReviewFinding(
                file=r.get("file", ""),
                line=r.get("line", 0),
                severity="medium",
                rule_id=f"MYPY-{r.get('code', 'UNKNOWN')}",
                description=r.get("message", ""),
                suggestion="Add type annotations or fix type mismatch",
                confidence=0.9
            ))
        return findings