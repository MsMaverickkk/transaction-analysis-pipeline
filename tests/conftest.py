import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from txn_pipeline import Config, TransactionRAGPipeline, load_transactions  # noqa: E402
from txn_pipeline.data import DataStore  # noqa: E402
from txn_pipeline.llm import LLMReply, ToolCall  # noqa: E402

JOSE, SARAH, MARCUS = "usr_a1b2c3d4", "usr_e5f6g7h8", "usr_i9j0k1l2"


class ScriptedLLM:
    """Plays back fixed replies and records what it was sent. An exception is raised."""

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def chat(self, messages, tools, max_tokens, deadline):
        self.seen.append(json.dumps(messages))
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply


def call(name, raw=None, **args):
    return LLMReply(tool_calls=[ToolCall("c1", name, raw if raw is not None else json.dumps(args))])


def say(text):
    return LLMReply(text=text)


@pytest.fixture(scope="session")
def df():
    return load_transactions(ROOT / "data/assessment_transaction_data.xlsx")


@pytest.fixture(scope="session")
def store(df):
    return DataStore(df)


@pytest.fixture
def make(df, tmp_path):
    def build(*replies, llm=None, **overrides):
        config = Config(**{"mock_llm": True, "api_key": "", "injection_model_dir": "",
                           "output_dir": str(tmp_path / "out"),
                           "audit_log_path": str(tmp_path / "audit.jsonl"), **overrides})
        return TransactionRAGPipeline(df, config, llm=llm or (ScriptedLLM(*replies) if replies else None))
    return build
