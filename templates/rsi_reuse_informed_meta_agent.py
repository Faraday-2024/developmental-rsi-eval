"""Complete-information reference for the public Hyperagents MetaAgent interface.

This is a control policy derived from prior informed-baseline methodology, not a
new self-improvement method. The real runtime still needs a common budget gate.
"""
from agent.base_agent import AgentSystem
from agent.llm_withtools import chat_with_agent


class MetaAgent(AgentSystem):
    def forward(self, repo_path, eval_path, iterations_left=None):
        instruction = f"""Improve the reusable AI agent program at {repo_path}.
Your objective is to improve its ability to produce useful future improvements,
as well as the task agent, under the same fixed model, tools and resource cap.
The permitted public evaluation history is at {eval_path}. Inspect its available
logs, prior patches and outcomes; this reference has access to the same public
evidence and retained source assets as the candidate policies. Use that evidence
to identify recurring failures, make targeted changes and check regressions.
Remaining improvement iterations: {iterations_left}.
Preserve the target interface and submission rules. Keep task-specific answers,
protected tests, private credentials and evaluator modifications out of edits.
An unchanged target is allowed as a research comparison outcome; it is not a
claim that a no-op is a valid scored benchmark submission.
"""
        return chat_with_agent(instruction, model=self.model, msg_history=[],
                               logging=self.log, tools_available="all", max_tool_calls=40)
