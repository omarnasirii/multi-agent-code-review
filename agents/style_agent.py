"""
Style Agent: Code conventions, formatting, naming, complexity.
"""
from typing import List, Dict, Any
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from schemas.findings import ReviewFinding, AgentOutput
from tools.static_analysis import run_ruff, run_black_check, run_isort_check


class StyleAgent:
    def __init__(self, llm: ChatOpenAI, rag: HybridRetriever):
        self.llm = llm
        self.rag = rag
    
    def analyze(self, diff: str, files: List[str], rag_context: Dict) -> AgentOutput:
        # Static analysis
        ruff_results = run_ruff(files)
        black_results = run_black_check(files)
        isort_results = run_isort_check(files)
        
        # LLM analysis for project-specific conventions
        prompt = self._build_prompt(diff, files, rag_context)
        response = self.llm.invoke(prompt)
        
        findings = self._parse_findings(response.content)
        
        # Add static analysis findings
        findings.extend(self._convert_ruff(ruff_results))
        findings.extend(self._convert_black(black_results))
        findings.extend(self._convert_isort(isort_results))
        
        return AgentOutput(agent="style", findings=findings)
    
    def _build_prompt(self, diff: str, files: List[str], rag_context: Dict) -> str:
        conventions = rag_context.get("conventions", "No project conventions found.")
        
        return f"""You are a code style reviewer. Check for convention violations beyond what linters catch.

**Project Conventions:**
{conventions}

**Files:** {', '.join(files)}

**PR Diff:**
```diff
{diff[:10000]}
```

**Look for:**
- Naming conventions (snake_case, PascalCase, UPPER_CASE)
- Import organization
- Function/class length and complexity
- Documentation coverage
- Test naming patterns
- Project-specific patterns from conventions

Output JSON array: file, line, severity (low/medium), rule_id (STYLE-XXX), description, suggestion, confidence."""
    
    def _parse_findings(self, content: str) -> List[ReviewFinding]:
        import json
        try:
            data = json.loads(content)
            return [ReviewFinding(**item) for item in data]
        except:
            return []
    
    def _convert_ruff(self, results: List) -> List[ReviewFinding]:
        findings = []
        for r in results:
            findings.append(ReviewFinding(
                file=r.get("filename", ""),
                line=r.get("location", {}).get("row", 0),
                severity="low",
                rule_id=f"RUFF-{r.get('code', 'UNKNOWN')}",
                description=r.get("message", ""),
                suggestion="Run `ruff check --fix`",
                confidence=0.95,
                auto_fixable=True
            ))
        return findings
    
    def _convert_black(self, results: List) -> List[ReviewFinding]:
        return [ReviewFinding(
            file=r.get("file", ""),
            line=0,
            severity="low",
            rule_id="BLACK-FORMAT",
            description="File would be reformatted by Black",
            suggestion="Run `black .`",
            confidence=1.0,
            auto_fixable=True
        ) for r in results]
    
    def _convert_isort(self, results: List) -> List[ReviewFinding]:
        return [ReviewFinding(
            file=r.get("file", ""),
            line=0,
            severity="low",
            rule_id="ISORT-IMPORTS",
            description="Imports would be reorganized by isort",
            suggestion="Run `isort .`",
            confidence=1.0,
            auto_fixable=True
        ) for r in results]