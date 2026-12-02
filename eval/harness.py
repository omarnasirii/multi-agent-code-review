"""
Evaluation harness for agent accuracy measurement.
"""
import json
from pathlib import Path
from typing import List, Dict, Any
from dataclasses import dataclass

from schemas.findings import ReviewFinding, EvalCase, EvalResult


@dataclass
class AgentEvaluator:
    eval_set_path: str
    
    def __post_init__(self):
        with open(self.eval_set_path) as f:
            data = json.load(f)
        self.cases = [EvalCase(**c) for c in data]
    
    def evaluate_agent(self, agent_name: str, predicted_findings: List[ReviewFinding]) -> EvalResult:
        """Evaluate predictions against expected findings."""
        # Flatten expected findings across all cases for this agent
        all_expected = []
        for case in self.cases:
            all_expected.extend(case.expected_findings)
        
        # Match predicted to expected (by file, line, rule_id)
        matched = set()
        tp = 0
        fp = 0
        
        for pred in predicted_findings:
            match_found = False
            for i, exp in enumerate(all_expected):
                if i in matched:
                    continue
                if self._matches(pred, exp):
                    matched.add(i)
                    tp += 1
                    match_found = True
                    break
            if not match_found:
                fp += 1
        
        fn = len(all_expected) - len(matched)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        return EvalResult(
            case_id="aggregate",
            agent=agent_name,
            predicted=predicted_findings,
            expected=all_expected,
            precision=precision,
            recall=recall,
            f1=f1,
            false_positives=fp,
            false_negatives=fn
        )
    
    def _matches(self, pred: ReviewFinding, exp: ReviewFinding) -> bool:
        """Check if predicted finding matches expected."""
        # Same file, nearby line (+/- 3), same rule category
        if pred.file != exp.file:
            return False
        if abs(pred.line - exp.line) > 3:
            return False
        # Rule ID prefix match (e.g., both BANDIT, both SEMGREP, both CWE)
        pred_prefix = pred.rule_id.split("-")[0]
        exp_prefix = exp.rule_id.split("-")[0]
        return pred_prefix == exp_prefix
    
    def run_full_evaluation(self, agent_outputs: Dict[str, List[ReviewFinding]]) -> Dict[str, EvalResult]:
        """Run evaluation for all agents."""
        results = {}
        for agent_name, findings in agent_outputs.items():
            results[agent_name] = self.evaluate_agent(agent_name, findings)
        return results
    
    def print_summary(self, results: Dict[str, EvalResult]):
        print("\n=== Evaluation Summary ===")
        for agent, result in results.items():
            print(f"\n{agent.upper()}:")
            print(f"  Precision: {result.precision:.2%}")
            print(f"  Recall:    {result.recall:.2%}")
            print(f"  F1:        {result.f1:.2%}")
            print(f"  FP: {result.false_positives}, FN: {result.false_negatives}")


def create_sample_eval_set(output_path: str):
    """Create a sample evaluation set for testing."""
    cases = [
        {
            "id": "sec-001",
            "file": "auth/login.py",
            "diff": "+ SECRET_KEY = 'hardcoded-secret'\n+ cursor.execute(f'SELECT * FROM users WHERE id={user_id}')",
            "expected_findings": [
                {"file": "auth/login.py", "line": 1, "severity": "critical", "rule_id": "CWE-798", "description": "Hardcoded secret", "suggestion": "Use environment variable", "confidence": 0.95},
                {"file": "auth/login.py", "line": 2, "severity": "high", "rule_id": "CWE-89", "description": "SQL injection via f-string", "suggestion": "Use parameterized queries", "confidence": 0.9}
            ],
            "description": "Hardcoded secret and SQL injection"
        },
        {
            "id": "style-001",
            "file": "services/user.py",
            "diff": "+ def getUserData(userId):\n+     return db.query(User).filter(User.id==userId).first()",
            "expected_findings": [
                {"file": "services/user.py", "line": 1, "severity": "low", "rule_id": "RUFF-N802", "description": "Function name should be snake_case", "suggestion": "Rename to get_user_data", "confidence": 0.9, "auto_fixable": True},
                {"file": "services/user.py", "line": 2, "severity": "low", "rule_id": "STYLE-NAMING", "description": "Parameter should be snake_case", "suggestion": "Rename userId to user_id", "confidence": 0.8}
            ],
            "description": "Naming convention violations"
        },
        {
            "id": "logic-001",
            "file": "utils/calc.py",
            "diff": "+ def calculate_total(items):\n+     total = 0\n+     for i in range(len(items) + 1):  # off-by-one\n+         total += items[i].price\n+     return total",
            "expected_findings": [
                {"file": "utils/calc.py", "line": 3, "severity": "high", "rule_id": "LOGIC-OFFBYONE", "description": "Off-by-one error: range(len(items) + 1) causes IndexError", "suggestion": "Use range(len(items))", "confidence": 0.95}
            ],
            "description": "Off-by-one loop error"
        }
    ]
    
    Path(output_path).write_text(json.dumps(cases, indent=2))
    print(f"Created sample eval set at {output_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-set", required=True)
    parser.add_argument("--create-sample", action="store_true")
    args = parser.parse_args()
    
    if args.create_sample:
        create_sample_eval_set(args.eval_set)
    else:
        evaluator = AgentEvaluator(args.eval_set)
        print(f"Loaded {len(evaluator.cases)} eval cases")