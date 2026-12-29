"""Optional live agent. Only loaded after the owner enables access."""
from threading import Lock

from langchain_openai import ChatOpenAI

from commercial_intelligence.agent.graph import PricingAgent


class HostedAgent:
    def __init__(self, snapshot, api_key, model):
        model = ChatOpenAI(
            api_key=api_key, model=model, temperature=0,
            max_tokens=512, timeout=30, max_retries=0,
        )
        self.agent = PricingAgent(
            snapshot.service, snapshot.policies, max_tool_rounds=2, chat_model=model,
        )
        self.lock = Lock()
        self.requests = 0

    def ask(self, question):
        if not question.strip() or len(question) > 400:
            raise ValueError("Enter a question of 1–400 characters.")
        # Bound paid inference in this running process. Provider budget is still required.
        with self.lock:
            if self.requests >= 30:
                raise ValueError("Hosted AI request limit reached for this app process.")
            self.requests += 1
            return self.agent.ask(question)
