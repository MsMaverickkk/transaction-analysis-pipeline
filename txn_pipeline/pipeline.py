"""TransactionRAGPipeline: guardrails -> context -> LLM and tools -> checks -> cache and audit."""
from __future__ import annotations

import json
import re
import time
import warnings
from pathlib import Path

import pandas as pd

from . import guardrails
from .cache import KVStore, UserCache
from .config import Config
from .data import DataStore, UserScope, build_profile
from .llm import (RULES, CircuitBreaker, LLMClient, LLMReply, LLMUnavailable, MockLLM, OpenRouterClient,
                  estimate_tokens, explain_empty, fit_messages, plan, write)
from .tools import ToolExecutor, parse_arguments

TRUNCATED_NOTE = "Note: your question was longer than I can process, so I only read the first part."
UNCERTAIN_NOTE = "Note: I'm not fully certain about this answer, so please check it against your transactions."
REMOVED_NOTE = "Note: I left out part of this answer because I couldn't verify it against your data."
NO_USER = ("You haven't provided a user ID, so I can't look up any transactions. "
           "Please provide your user ID and ask again.")
APOLOGY = "Sorry, something went wrong while answering that. Please try again in a moment."


class _Unusable(Exception):
    """The LLM can't produce a usable answer for this request. `flag` says why."""

    def __init__(self, flag: str):
        super().__init__(flag)
        self.flag = flag


class TransactionRAGPipeline:
    def __init__(self, df: pd.DataFrame, config: Config | None = None, llm: LLMClient | None = None):
        self.config = config or Config()
        cfg = self.config
        self._llm = llm or (MockLLM() if cfg.mock_llm else OpenRouterClient(cfg))
        self.breaker = CircuitBreaker(cfg.breaker_threshold, cfg.breaker_cooldown_s)
        self.cache = UserCache(KVStore(cfg.max_cache_entries), cfg.profile_ttl_s, cfg.session_ttl_s, cfg.history_size,
                               cfg.answer_ttl_s)
        self._injection_model = guardrails.InjectionClassifier.load(cfg.injection_model_dir)
        self._load(df)

    def _injection_score(self, text: str) -> float:
        """A broken classifier must not stop the pipeline: the patterns have already run."""
        try:
            return self._injection_model.score(text)
        except Exception as exc:
            warnings.warn(f"Injection classifier failed ({type(exc).__name__}); using patterns only.")
            return 0.0

    def _load(self, df: pd.DataFrame) -> None:
        store = DataStore(df)
        redactor = guardrails.Redactor(set(store.names_by_id.values()), store.merchants)
        self._audit = guardrails.AuditLogger(self.config.audit_log_path, redactor)
        self._store = store

    def refresh_data(self, df: pd.DataFrame) -> None:
        """Swap in new transactions and drop cached state for users whose rows changed."""
        old = self._store.fingerprints
        self._load(df)
        new = self._store.fingerprints
        for user_id, fingerprint in old.items():
            if new.get(user_id) != fingerprint:
                self.cache.invalidate(user_id)

    def run(self, user_id: str | None = None, prompt: str = "") -> dict:
        """Always returns the contract structure. Never raises. Without a user_id it says so."""
        started = time.monotonic()
        meta: dict = {}
        try:
            result = self._run(user_id, prompt, started, meta)
        except Exception as exc:  # last line of defence: no stack trace reaches the user
            meta["error_type"] = type(exc).__name__  # the message could contain personal data
            result = self._result(None, APOLOGY, flags=["internal_error"],
                                  summary={"error": {"code": "internal_error", "message": APOLOGY}})
        result["latency_ms"] = int((time.monotonic() - started) * 1000)
        self._audit.log(user_id=user_id, prompt=prompt, response=result["response"],
                        latency_ms=result["latency_ms"], flags=result["guardrail_flags"],
                        cache_hit=result["cache_hit"], **meta)
        return result

    # Stages

    def _run(self, user_id: str | None, raw_prompt: str, started: float, meta: dict) -> dict:
        cfg = self.config
        # 1. Input: known user, clean prompt
        if user_id is None or (isinstance(user_id, str) and not user_id.strip()):
            # Never guess the user or take an ID from the question.
            return self._result(None, NO_USER, flags=["missing_user_id"],
                                summary={"error": {"code": "missing_user_id", "message": NO_USER}})
        scope = self._store.scope(user_id)
        if scope is None:
            message = "I couldn't find that user. Please check the user ID and try again."
            return self._result(None, message, flags=["invalid_user_id"],
                                summary={"error": {"code": "invalid_user_id", "message": message}})
        history = self.cache.history(user_id)
        verdict = guardrails.check_input(
            raw_prompt, user_id=user_id, names_by_id=self._store.names_by_id,
            own_merchants=frozenset(scope.df["merchant"]), has_history=bool(history), max_chars=cfg.max_prompt_chars,
            injection_score=self._injection_score if self._injection_model else None,
            injection_threshold=cfg.injection_threshold)
        if verdict.blocked_by:
            return self._result(scope, verdict.refusal, flags=verdict.flags,
                                summary={"blocked": True, "reason": verdict.blocked_by})
        flags = list(verdict.flags)
        profile, cache_hit = self._profile(scope)
        viz_state = self.cache.viz_state(user_id)

        # The same standalone question over the same data: reuse the checked answer.
        reusable = not flags and guardrails.stands_alone(verdict.prompt, frozenset(scope.df["merchant"]))
        version = f"{scope.fingerprint}:{scope.as_of.date()}"
        saved = self.cache.get_answer(user_id, version, verdict.prompt) if reusable else None
        if saved and all(Path(chart).exists() for chart in saved["charts"]):
            self._remember(user_id, saved["history"], saved["viz_state"], saved["focus"])  # so follow-ups still work
            meta["source"] = "answer_cache"
            return self._result(scope, saved["text"], flags=saved["flags"], charts=saved["charts"],
                                cache_hit=cache_hit, summary={**saved["summary"], "answer_reused": True})

        # 2-3. Context, then LLM and tools. Fall back to statistics if the LLM can't answer.
        tools = ToolExecutor(scope, cfg.output_dir)
        source = "llm"
        try:
            text = self._converse(scope, profile, history, viz_state, verdict.prompt, tools, flags, meta,
                                  started + cfg.request_deadline_s)
        except _Unusable as exc:
            flags.append(exc.flag)
            source, text = "fallback", self._fallback(verdict.prompt, scope, viz_state, tools)

        # 4. Output checks, cache update, response
        text, output_flags = self._check_output(text, scope, profile, verdict.prompt, viz_state, tools)
        flags += tools.flags + output_flags
        if "prompt_truncated" in flags:
            text = f"{text}\n\n{TRUNCATED_NOTE}"
        turn = None
        if tools.results:
            operations = "; ".join(f"{r['tool']}({json.dumps(r['args'])})" for r in tools.results)
            summary = write(tools.results).replace("\n\n", " ")[:300]
            turn = (verdict.prompt[:200], operations, summary)
        self._remember(user_id, turn, tools.viz_state, tools.focus)
        meta["source"] = source
        flags = list(dict.fromkeys(flags))
        data_summary = {"as_of": str(scope.as_of.date()), "answered_by": source, "answer_reused": False,
                        "model": meta.get("model"), "llm_error": meta.get("llm_error"),
                        "profile": profile, "operations": tools.results}
        # Keep only clean model answers. A fallback or a repaired answer deserves another try.
        if reusable and source == "llm" and tools.results and set(flags) <= {"no_data"}:
            self.cache.set_answer(user_id, version, verdict.prompt, {
                "text": text, "flags": flags, "charts": tools.charts, "history": turn,
                "viz_state": tools.viz_state, "focus": tools.focus, "summary": data_summary})
        return self._result(scope, text, flags=flags, charts=tools.charts, cache_hit=cache_hit, summary=data_summary)

    def _remember(self, user_id: str, turn: tuple[str, str, str] | None, viz_state: dict | None,
                  focus: str | None) -> None:
        if turn:
            self.cache.add_history(user_id, *turn)
        # A chart without a category, such as income vs expense, keeps the earlier focus.
        previous = self.cache.viz_state(user_id) or {}
        focus = focus or previous.get("focus_category")
        if viz_state or focus:
            self.cache.set_viz_state(user_id, {**(viz_state or previous), **({"focus_category": focus} if focus else {})})

    def _profile(self, scope: UserScope) -> tuple[dict, bool]:
        cached = self.cache.get_profile(scope.user_id, scope.fingerprint)
        if cached:
            return cached, True
        profile = build_profile(scope)
        self.cache.set_profile(scope.user_id, scope.fingerprint, profile)
        return profile, False

    def _converse(self, scope: UserScope, profile: dict, history: list, viz_state: dict | None, prompt: str,
                  tools: ToolExecutor, flags: list[str], meta: dict, deadline: float) -> str:
        """The agent loop. Returns the final text or raises _Unusable."""
        cfg = self.config
        # No name, user id or merchant name leaves this process. Tools and checks use the real ones.
        mask = guardrails.NameMask(scope.user_id, scope.user_name, set(scope.df["merchant"]))
        profile = {k: v for k, v in profile.items() if k != "user_name"}
        history, prompt = mask.hide(history), mask.hide(prompt)
        # Reserve half the budget for later rounds, which resend this context.
        messages, trimmed = fit_messages(scope, profile, history, viz_state, prompt, tools.schemas,
                                         cfg.max_request_tokens // 2 - cfg.max_output_tokens)
        if trimmed:
            flags.append("context_trimmed")
        used = calls_made = 0
        retried = False
        for _ in range(cfg.max_llm_rounds + 1):  # one extra round for the malformed-output retry
            estimate = estimate_tokens(messages, tools.schemas)
            if used + estimate + cfg.max_output_tokens > cfg.max_request_tokens:
                raise _Unusable("token_budget_exceeded")
            reply = self._call_llm(messages, tools.schemas, deadline, meta)
            used += reply.total_tokens or estimate + estimate_tokens(reply.text, [c.arguments for c in reply.tool_calls])
            meta.update(model=reply.model, tokens=used)
            parsed = self._parse_reply(reply)
            if parsed is None:
                if retried:
                    raise _Unusable("malformed_llm_output")
                retried = True
                # The broken message is not echoed: providers reject invalid tool-call JSON.
                messages.append({"role": "user", "content": "Your last reply could not be parsed. Answer my question "
                                 "again, using valid JSON arguments for any tool call."})
                continue
            if not parsed:
                return mask.restore(reply.text)
            calls_made += len(parsed)
            if calls_made > cfg.max_tool_calls:
                raise _Unusable("tool_call_limit_reached")
            messages.append({"role": "assistant", "content": reply.text or None, "tool_calls": [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(args)}}
                for c, args in parsed]})
            for call, args in parsed:
                messages.append({"role": "tool", "tool_call_id": call.id,
                                 "content": json.dumps(mask.hide(tools.execute(call.name, mask.restore(args))))})
        raise _Unusable("tool_call_limit_reached")

    def _call_llm(self, messages: list[dict], schemas: list[dict], deadline: float, meta: dict) -> LLMReply:
        if not self.breaker.allow():
            raise _Unusable("circuit_open")
        try:
            reply = self._llm.chat(messages, schemas, self.config.max_output_tokens, deadline)
        except LLMUnavailable as exc:
            meta["llm_error"] = str(exc)  # model ids and status codes only
            self.breaker.record(success=False)
            raise _Unusable("llm_unavailable") from None
        except Exception:
            self.breaker.record(success=False)  # also releases a half-open trial
            raise
        self.breaker.record(success=True)
        return reply

    @staticmethod
    def _parse_reply(reply: LLMReply) -> list | None:
        """Parsed calls, [] for a plain answer, or None when the reply is malformed."""
        if reply.tool_calls:
            try:
                return [(call, parse_arguments(call.arguments)) for call in reply.tool_calls]
            except (ValueError, TypeError):
                return None
        looks_like_call = re.search(r"<\|?tool_call|^\s*(?:```(?:json)?\s*)?[\[{]\s*[\"{]", reply.text)
        return None if not reply.text.strip() or looks_like_call else []

    @staticmethod
    def _fallback(prompt: str, scope: UserScope, viz_state: dict | None, tools: ToolExecutor) -> str:
        """Answer from raw statistics, reusing anything the LLM already computed."""
        if not tools.results:
            for name, args in plan(prompt, scope.as_of, viz_state):
                tools.execute(name, args)
        return write(tools.results)

    def _check_output(self, text: str, scope: UserScope, profile: dict, prompt: str, viz_state: dict | None,
                      tools: ToolExecutor) -> tuple[str, list[str]]:
        flags: list[str] = []
        text = guardrails.tidy_spaces(text)
        names = self._store.names_by_id
        if guardrails.is_toxic(text):
            flags.append("toxic_output_replaced")
        if guardrails.mentions_other_user(text, scope.user_id, names):
            flags.append("cross_user_output_blocked")
        if guardrails.leaks_system_prompt(text, RULES):
            flags.append("system_prompt_leak_blocked")
        if flags:
            text = self._fallback(prompt, scope, viz_state, tools)

        facts = guardrails.Facts.collect(profile, *tools.results)
        text, removed = guardrails.remove_ungrounded(text, facts)
        if removed:
            flags.append("ungrounded_claims_removed")
            # Little left to say: a computed answer beats a gutted one.
            if len(text) < 40:
                text = self._fallback(prompt, scope, viz_state, tools)
            else:
                text = f"{text}\n\n{REMOVED_NOTE}"

        # Confidence gating
        results = [r["result"] for r in tools.results]
        for result in (r for r in results if r["status"] == "empty"):
            flags.append("no_data")
            suggestion = result["suggested_period"]
            if (suggestion or result["reason"]) not in text:
                text = f"{text}\n\n{explain_empty(result)}"
        thin = [r["transaction_count"] for r in results
                if r["status"] == "ok" and r["transaction_count"] < self.config.low_data_threshold]
        if thin:
            flags.append("low_confidence")
            count = min(thin)
            text += (f"\n\nNote: this is based on only {count} transaction{'s' * (count != 1)}, "
                     "so don't read a pattern into it.")
        elif guardrails.sounds_uncertain(text):
            flags.append("low_confidence")
            text = f"{text}\n\n{UNCERTAIN_NOTE}"
        return text or APOLOGY, flags

    @staticmethod
    def _result(scope: UserScope | None, response: str, *, flags: list[str], summary: dict,
                charts: list[str] | None = None, cache_hit: bool = False) -> dict:
        return {"user_name": scope.user_name if scope else None, "response": response, "data_summary": summary,
                "visualizations": list(charts or []), "cache_hit": cache_hit, "latency_ms": 0,
                "guardrail_flags": flags}
