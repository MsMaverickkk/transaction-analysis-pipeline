# System architecture

The pipeline takes a user ID and a question, and returns a written answer with charts. The LLM decides *what* to calculate. The code does the calculating and the checking.

![System architecture: a question passes through input guardrails, context, prompt building, the agent loop and output guardrails before the answer is returned](docs/architecture.svg)

## What happens to one question

1. **Input guardrails.** The question is checked for prompt injection (patterns first, then a local classifier), requests about other users, and topics outside personal finance. A blocked question gets a polite refusal and never reaches the LLM.
2. **Context.** The user's profile comes from the cache, or is calculated and cached. If the same standalone question was answered recently on the same data, the saved answer is returned and steps 3 to 5 are skipped.
3. **Build prompt.** The rules, profile, last five questions and last chart are put together. The user's name and ID are left out, and shop names become codes such as `MERCHANT_3`. If the prompt is too long, the oldest history is dropped first.
4. **Agent loop.** The LLM replies with a tool name and arguments. `ToolExecutor` checks the arguments, runs the calculation in pandas, draws the chart and sends the result back. This repeats until the LLM writes its answer, within fixed limits on rounds, tool calls and tokens.
5. **Output guardrails.** Any sentence with a number or date that doesn't match the results is removed. Offensive replies, mentions of other users and leaked instructions are replaced. A note is added when the data is thin.
6. **Save and return.** The history, last chart and answer are cached, and the result is returned. Every request, including a blocked one, is written to the audit log with personal details removed.

## The main parts

| Part | File | Job |
|---|---|---|
| `TransactionRAGPipeline` | `pipeline.py` | Runs the six steps |
| `DataStore`, `UserScope` | `data.py` | Splits the data by user; holds one user's rows |
| `ToolExecutor` | `tools.py` | Checks and runs the four chart tools and `query_transactions` |
| `OpenRouterClient`, `CircuitBreaker` | `llm.py` | Calls the LLM, with retries, backup models and timeouts |
| `plan`, `write` | `llm.py` | The fallback: picks tools by keyword and writes from templates |
| `check_input`, `InjectionClassifier` | `guardrails.py` | Input checks |
| `Facts`, `remove_ungrounded` | `guardrails.py` | Checks every number in the answer |
| `NameMask`, `AuditLogger` | `guardrails.py` | Hides names from the LLM; writes the redacted log |
| `UserCache`, `KVStore` | `cache.py` | Per-user cache with expiry |

All of these are in `txn_pipeline/`.

## Why one user can't see another's data

`DataStore` splits the transactions by user when the program starts. For each request, the tools receive one `UserScope`, which holds only that user's rows. Even if a question gets past the input checks, the tools have no other user's data to return. The LLM can't switch users either, because the code fills in `user_id` itself.

## When something fails

| Problem | What happens |
|---|---|
| LLM busy, slow or down | Retry, then the backup models, then the fallback, which uses the same tools |
| Three failed requests in a row | The circuit breaker skips the LLM for 60 seconds; the fallback answers |
| Broken LLM output | Ask once more, then the fallback |
| Token budget or tool-call limit reached | The fallback answers |
| No data for the period | Say why, and suggest the closest month that has data |
| Missing or unknown user ID | A clear message, with no data returned |
| Classifier missing or broken | The injection patterns work alone |

## What leaves this machine

Only the LLM request, sent to OpenRouter. It holds the question, amounts, dates, categories and shop codes. The transactions file, cache, charts, audit log and injection classifier all stay local. The [README](README.md#known-limitations) lists the cases where a shop name typed by the user can still get through.
