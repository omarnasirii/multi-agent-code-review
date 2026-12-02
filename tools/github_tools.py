"""
GitHub API tools for PR interaction.
"""
import os
from typing import List, Dict, Any, Optional
from github import Github, PullRequest, Repository
from github.GithubException import GithubException


class GitHubTools:
    def __init__(self, token: Optional[str] = None):
        self.token = token or os.getenv("GITHUB_TOKEN")
        if not self.token:
            raise ValueError("GitHub token required")
        self.client = Github(self.token)
    
    def get_pr_diff(self, repo_name: str, pr_number: int) -> Dict[str, Any]:
        repo = self.client.get_repo(repo_name)
        pr = repo.get_pull(pr_number)
        
        # Get diff
        diff = pr.get_diff()
        
        # Get changed files
        files = [f.filename for f in pr.get_files()]
        
        return {"diff": diff, "files": files}
    
    def get_file_content(self, repo_name: str, file_path: str, ref: str = None) -> str:
        repo = self.client.get_repo(repo_name)
        try:
            content = repo.get_contents(file_path, ref=ref)
            return content.decoded_content.decode("utf-8")
        except GithubException:
            return ""
    
    def post_comment(self, repo_name: str, pr_number: int, body: str) -> bool:
        try:
            repo = self.client.get_repo(repo_name)
            pr = repo.get_pull(pr_number)
            pr.create_issue_comment(body)
            return True
        except GithubException as e:
            print(f"Failed to post comment: {e}")
            return False
    
    def post_inline_comment(self, repo_name: str, pr_number: int, file_path: str, 
                            line: int, body: str) -> bool:
        try:
            repo = self.client.get_repo(repo_name)
            pr = repo.get_pull(pr_number)
            pr.create_review_comment(body, file_path, line, side="RIGHT")
            return True
        except GithubException:
            return False
    
    def check_approval(self, repo_name: str, pr_number: int) -> bool:
        """Check if PR has been approved by required reviewers."""
        repo = self.client.get_repo(repo_name)
        pr = repo.get_pull(pr_number)
        reviews = list(pr.get_reviews())
        approvals = [r for r in reviews if r.state == "APPROVED"]
        return len(approvals) > 0
    
    def get_pr_metadata(self, repo_name: str, pr_number: int) -> Dict[str, Any]:
        repo = self.client.get_repo(repo_name)
        pr = repo.get_pull(pr_number)
        return {
            "title": pr.title,
            "author": pr.user.login,
            "base_branch": pr.base.ref,
            "head_branch": pr.head.ref,
            "state": pr.state,
            "additions": pr.additions,
            "deletions": pr.deletions,
            "changed_files": pr.changed_files
        }