"""
LangGraph Supervisor Agent for Multi-Agent Code Review.
Routes PR diffs to specialist agents based on content analysis.
"""
from typing import Literal, Dict, Any, List
from dataclasses import dataclass, field
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
import yaml

from agents.security_agent import SecurityAgent
from agents.style_agent import StyleAgent
from agents.logic_agent import LogicAgent
from tools.github_tools import GitHubTools
from tools.rag_tools import HybridRetriever
from schemas.findings import ReviewFinding, AgentOutput


@dataclass
class SupervisorState:
    pr_number: int
    repo: str
    diff: str = ""
    files: List[str] = field(default_factory=list)
    security_findings: List[ReviewFinding] = field(default_factory=list)
    style_findings: List[ReviewFinding] = field(default_factory=list)
    logic_findings: List[ReviewFinding] = field(default_factory=list)
    rag_context: Dict[str, Any] = field(default_factory=dict)
    iteration: int = 0
    hitl_required: bool = False
    hitl_approved: bool = False


class SupervisorAgent:
    def __init__(self, config_path: str = "config/settings.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.github = GitHubTools()
        self.rag = HybridRetriever()
        
        self.security = SecurityAgent(self.llm, self.rag)
        self.style = StyleAgent(self.llm, self.rag)
        self.logic = LogicAgent(self.llm, self.rag)
        
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        workflow = StateGraph(SupervisorState)
        
        # Nodes
        workflow.add_node("fetch_pr", self._fetch_pr)
        workflow.add_node("route", self._route)
        workflow.add_node("security", self._run_security)
        workflow.add_node("style", self._run_style)
        workflow.add_node("logic", self._run_logic)
        workflow.add_node("aggregate", self._aggregate)
        workflow.add_node("hitl_gate", self._hitl_gate)
        workflow.add_node("post_results", self._post_results)
        
        # Edges
        workflow.set_entry_point("fetch_pr")
        workflow.add_edge("fetch_pr", "route")
        workflow.add_conditional_edges(
            "route",
            self._should_run_agent,
            {
                "security": "security",
                "style": "style",
                "logic": "logic",
                "aggregate": "aggregate"
            }
        )
        workflow.add_edge("security", "route")
        workflow.add_edge("style", "route")
        workflow.add_edge("logic", "route")
        workflow.add_edge("aggregate", "hitl_gate")
        workflow.add_conditional_edges(
            "hitl_gate",
            lambda s: "post_results" if s.hitl_approved or not s.hitl_required else "hitl_gate",
            {"post_results": "post_results", "hitl_gate": "hitl_gate"}
        )
        workflow.add_edge("post_results", END)
        
        return workflow.compile()
    
    def _fetch_pr(self, state: SupervisorState) -> SupervisorState:
        pr_data = self.github.get_pr_diff(state.repo, state.pr_number)
        state.diff = pr_data["diff"]
        state.files = pr_data["files"]
        return state
    
    def _route(self, state: SupervisorState) -> SupervisorState:
        """Determine which agents need to run based on diff content."""
        state.iteration += 1
        if state.iteration > self.config["supervisor"]["max_iterations"]:
            return state
        
        # Check if agents have already run
        agents_run = {
            "security": bool(state.security_findings),
            "style": bool(state.style_findings),
            "logic": bool(state.logic_findings)
        }
        
        # Determine which agents to run based on keywords in diff
        diff_lower = state.diff.lower()
        routing = self.config["supervisor"]["routing"]
        
        needs_security = any(kw in diff_lower for kw in routing["security_keywords"])
        needs_style = any(kw in diff_lower for kw in routing["style_keywords"])
        needs_logic = any(kw in diff_lower for kw in routing["logic_keywords"])
        
        # Default to all if unsure
        if not (needs_security or needs_style or needs_logic):
            needs_security = needs_style = needs_logic = True
        
        state.rag_context = self.rag.retrieve(state.diff, state.files)
        
        # Store routing decision in state for conditional edges
        state.routing_decision = {
            "security": needs_security and not agents_run["security"],
            "style": needs_style and not agents_run["style"],
            "logic": needs_logic and not agents_run["logic"]
        }
        return state
    
    def _should_run_agent(self, state: SupervisorState) -> str:
        rd = state.routing_decision
        if rd["security"]:
            return "security"
        if rd["style"]:
            return "style"
        if rd["logic"]:
            return "logic"
        return "aggregate"
    
    def _run_security(self, state: SupervisorState) -> SupervisorState:
        result = self.security.analyze(state.diff, state.files, state.rag_context)
        state.security_findings.extend(result.findings)
        if any(f.severity in ("high", "critical") for f in result.findings):
            state.hitl_required = True
        return state
    
    def _run_style(self, state: SupervisorState) -> SupervisorState:
        result = self.style.analyze(state.diff, state.files, state.rag_context)
        state.style_findings.extend(result.findings)
        return state
    
    def _run_logic(self, state: SupervisorState) -> SupervisorState:
        result = self.logic.analyze(state.diff, state.files, state.rag_context)
        state.logic_findings.extend(result.findings)
        return state
    
    def _aggregate(self, state: SupervisorState) -> SupervisorState:
        # Deduplicate findings across agents
        all_findings = state.security_findings + state.style_findings + state.logic_findings
        seen = set()
        unique = []
        for f in all_findings:
            key = (f.file, f.line, f.rule_id)
            if key not in seen:
                seen.add(key)
                unique.append(f)
        state.all_findings = unique
        return state
    
    def _hitl_gate(self, state: SupervisorState) -> SupervisorState:
        if not state.hitl_required:
            state.hitl_approved = True
            return state
        
        # Post HITL request as PR comment
        high_findings = [f for f in state.all_findings if f.severity in ("high", "critical")]
        comment = self._format_hitl_comment(high_findings)
        self.github.post_comment(state.repo, state.pr_number, comment)
        
        # Check for approval (in real impl, would wait for webhook/event)
        # For now, simulate approval check
        state.hitl_approved = self.github.check_approval(state.repo, state.pr_number)
        return state
    
    def _post_results(self, state: SupervisorState) -> SupervisorState:
        comments = {
            "security": self._format_findings("Security", state.security_findings),
            "style": self._format_findings("Style", state.style_findings),
            "logic": self._format_findings("Logic", state.logic_findings)
        }
        for agent_name, comment in comments.items():
            if comment:
                self.github.post_comment(state.repo, state.pr_number, comment)
        return state
    
    def _format_findings(self, title: str, findings: List[ReviewFinding]) -> str:
        if not findings:
            return ""
        lines = [f"**{title} Review** — {len(findings)} findings", ""]
        lines.append("| File | Line | Severity | Rule | Description |")
        lines.append("|------|------|----------|------|-------------|")
        for f in findings:
            lines.append(f"| `{f.file}` | {f.line} | **{f.severity.upper()}** | {f.rule_id} | {f.description} |")
        return "\n".join(lines)
    
    def _format_hitl_comment(self, findings: List[ReviewFinding]) -> str:
        lines = ["**⚠️ Human Approval Required**", "", "High-severity findings detected:"]
        for f in findings:
            lines.append(f"- `{f.file}:{f.line}` — {f.description} ({f.rule_id})")
        lines.append("\n@security-team @tech-leads — please review and approve to proceed.")
        return "\n".join(lines)
    
    def run(self, repo: str, pr_number: int) -> SupervisorState:
        initial = SupervisorState(pr_number=pr_number, repo=repo)
        return self.graph.invoke(initial)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--pr-number", type=int, required=True)
    parser.add_argument("--token", required=True, help="GitHub token")
    args = parser.parse_args()
    
    import os
    os.environ["GITHUB_TOKEN"] = args.token
    
    supervisor = SupervisorAgent()
    result = supervisor.run(args.repo, args.pr_number)
    print(f"Review complete. Findings: {len(result.all_findings)}")