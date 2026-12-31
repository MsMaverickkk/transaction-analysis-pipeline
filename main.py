"""Ask one question, or start a small chat: python main.py ["question"] [--user ID]

The user ID is optional. Without one, the pipeline replies that it needs an ID. In the
chat, "/user ID" sets it. An ID inside a question is never used to choose whose data is
read: that would let anyone reach another user's transactions.
"""
import argparse
import json

from txn_pipeline import TransactionRAGPipeline, load_transactions
from txn_pipeline.config import load_env_file


def chat(pipeline: TransactionRAGPipeline, user_id: str | None) -> None:
    print("Ask about your transactions. /user ID sets the user. Press Enter on an empty line to quit.")
    while line := input("> ").strip():
        command, _, value = line.partition(" ")
        if command == "/user":
            user_id = value.strip() or None
            print(f"User set to {user_id}" if user_id else "User cleared")
            continue
        print("Thinking... (a free model can take up to a minute)", flush=True)
        result = pipeline.run(user_id, line)
        print(result["response"], *result["visualizations"], sep="\n")
        if "missing_user_id" in result["guardrail_flags"]:
            print("To set it, type: /user YOUR_ID")
        reused = result["data_summary"].get("answer_reused", False)
        print(f"[cache_hit={result['cache_hit']} answer_reused={reused} {result['latency_ms']} ms flags={result['guardrail_flags']}]")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prompt", nargs="?")
    parser.add_argument("--user", help="user ID (optional)")
    parser.add_argument("--data", default="data/assessment_transaction_data.xlsx")
    args = parser.parse_args()
    load_env_file()
    pipeline = TransactionRAGPipeline(df=load_transactions(args.data))
    if args.prompt:
        print(json.dumps(pipeline.run(args.user, args.prompt), indent=2, ensure_ascii=False))
    else:
        chat(pipeline, args.user)


if __name__ == "__main__":
    main()
