"""
Static analysis tool wrappers (ruff, black, isort, mypy, bandit, semgrep).
"""
import subprocess
import json
from typing import List, Dict, Any
from pathlib import Path


def run_command(cmd: List[str], cwd: str = ".") -> Dict[str, Any]:
    """Run command and return parsed JSON or raw output."""
    try:
        result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=120)
        return {
            "success": result.returncode == 0,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "returncode": result.returncode
        }
    except subprocess.TimeoutExpired:
        return {"success": False, "error": "timeout"}
    except Exception as e:
        return {"success": False, "error": str(e)}


def run_ruff(files: List[str]) -> List[Dict[str, Any]]:
    """Run ruff and return structured results."""
    cmd = ["ruff", "check", "--output-format=json"] + files
    result = run_command(cmd)
    if result["success"] or result["stdout"]:
        try:
            return json.loads(result["stdout"])
        except:
            return []
    return []


def run_black_check(files: List[str]) -> List[Dict[str, Any]]:
    """Run black --check and return files that would be reformatted."""
    cmd = ["black", "--check", "--diff"] + files
    result = run_command(cmd)
    # Black returns non-zero if changes needed
    if not result["success"] and result["stdout"]:
        files_changed = []
        for line in result["stdout"].split("\n"):
            if line.startswith("--- "):
                files_changed.append({"file": line[4:].strip()})
        return files_changed
    return []


def run_isort_check(files: List[str]) -> List[Dict[str, Any]]:
    """Run isort --check and return files with import issues."""
    cmd = ["isort", "--check-only", "--diff"] + files
    result = run_command(cmd)
    if not result["success"] and result["stdout"]:
        files_changed = []
        for line in result["stdout"].split("\n"):
            if line.startswith("--- "):
                files_changed.append({"file": line[4:].strip()})
        return files_changed
    return []


def run_mypy(files: List[str]) -> List[Dict[str, Any]]:
    """Run mypy and return type errors."""
    cmd = ["mypy", "--json"] + files
    result = run_command(cmd)
    if result["stdout"]:
        try:
            data = json.loads(result["stdout"])
            return data.get("errors", [])
        except:
            return []
    return []


def run_bandit(files: List[str]) -> List[Dict[str, Any]]:
    """Run bandit for security issues."""
    cmd = ["bandit", "-r", "--format", "json"] + files
    result = run_command(cmd)
    if result["stdout"]:
        try:
            data = json.loads(result["stdout"])
            return data.get("results", [])
        except:
            return []
    return []


def run_semgrep(files: List[str], ruleset: str = "security") -> List[Dict[str, Any]]:
    """Run semgrep with specified ruleset."""
    cmd = ["semgrep", "--config", f"p/{ruleset}", "--json"] + files
    result = run_command(cmd)
    if result["stdout"]:
        try:
            data = json.loads(result["stdout"])
            return data.get("results", [])
        except:
            return []
    return []


def run_all_static_analysis(files: List[str]) -> Dict[str, List[Dict]]:
    """Run all static analysis tools and return combined results."""
    return {
        "ruff": run_ruff(files),
        "black": run_black_check(files),
        "isort": run_isort_check(files),
        "mypy": run_mypy(files),
        "bandit": run_bandit(files),
        "semgrep_security": run_semgrep(files, "security"),
        "semgrep_bugs": run_semgrep(files, "bugs"),
    }