"""
Security Agent: Vulnerability detection, secrets, injection risks.
"""
from typing import List, Dict, Any
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from schemas.findings import ReviewFinding, AgentOutput
from tools.static_analysis import run_bandit, run_semgrep
from tools.rag_tools import HybridRetriever


class SecurityAgent:
    def __init__(self, llm: ChatOpenAI, rag: HybridRetriever):
        self.llm = llm
        self.rag = rag
        self.cwe_categories = [
            "CWE-79",   # XSS
            "CWE-89",   # SQL Injection
            "CWE-798",  # Hardcoded Credentials
            "CWE-200",  # Information Exposure
            "CWE-352",  # CSRF
            "CWE-22",   # Path Traversal
            "CWE-502",  # Deserialization
            "CWE-78",   # Command Injection
        ]
    
    def analyze(self, diff: str, files: List[str], rag_context: Dict) -> AgentOutput:
        # Static analysis
        bandit_results = run_bandit(files)
        semgrep_results = run_semgrep(files, ruleset="security")
        
        # LLM analysis with RAG context
        prompt = self._build_prompt(diff, files, rag_context, bandit_results, semgrep_results)
        response = self.llm.invoke(prompt)
        
        # Parse structured output
        findings = self._parse_findings(response.content, files)
        
        # Add static analysis findings
        findings.extend(self._convert_bandit(bandit_results))
        findings.extend(self._convert_semgrep(semgrep_results))
        
        return AgentOutput(agent="security", findings=findings)
    
    def _build_prompt(self, diff: str, files: List[str], rag_context: Dict, 
                      bandit: List, semgrep: List) -> str:
        context = "\n".join([
            f"### {k}\n{v}" for k, v in rag_context.items()
        ]) if rag_context else "No relevant context found."
        
        return f"""You are a security code reviewer. Analyze the following PR diff for vulnerabilities.

**Files changed:** {', '.join(files)}

**Static Analysis Results:**
- Bandit: {len(bandit)} issues
- Semgrep (security): {len(semgrep)} issues

**Codebase Context (RAG):**
{context}

**PR Diff:**
```diff
{diff[:15000]}
```

**Focus on:** {', '.join(self.cwe_categories)}

Output structured findings as JSON array with fields: file, line, severity (critical/high/medium/low), rule_id (CWE-XXX), description, suggestion, confidence (0-1)."""
    
    def _parse_findings(self, content: str, files: List[str]) -> List[ReviewFinding]:
        import json
        try:
            data = json.loads(content)
            return [ReviewFinding(**item) for item in data]
        except:
            return []
    
    def _convert_bandit(self, results: List) -> List[ReviewFinding]:
        findings = []
        for r in results:
            findings.append(ReviewFinding(
                file=r.get("file", ""),
                line=r.get("line", 0),
                severity=self._map_severity(r.get("severity", "medium")),
                rule_id=f"BANDIT-{r.get('test_id', 'UNKNOWN')}",
                description=r.get("message", ""),
                suggestion=r.get("fix", ""),
                confidence=0.8
            ))
        return findings
    
    def _convert_semgrep(self, results: List) -> List[ReviewFinding]:
        findings = []
        for r in results:
            findings.append(ReviewFinding(
                file=r.get("path", ""),
                line=r.get("start", {}).get("line", 0),
                severity=self._map_severity(r.get("extra", {}).get("severity", "medium")),
                rule_id=f"SEMGREP-{r.get('check_id', 'UNKNOWN')}",
                description=r.get("extra", {}).get("message", ""),
                suggestion="",
                confidence=0.75
            ))
        return findings
    
    def _map_severity(self, sev: str) -> str:
        mapping = {"critical": "critical", "high": "high", "medium": "medium", "low": "low", "error": "high", "warning": "medium", "info": "low"}
        return mapping.get(sev.lower(), "medium")