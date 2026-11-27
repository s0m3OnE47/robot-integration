#!/usr/bin/env python3
"""Instruction -> ordered, validated skill plan -> execution, with re-planning.

Design in one paragraph
-----------------------
``skills.py`` owns what a skill *is*. This module owns what a **plan** is and
who may produce one. A plan is a non-empty list of ``{skill, args}`` calls that
has passed :func:`build_plan`: every skill exists, every argument matches its
declared type and bound, every precondition holds in the simulated world, and
the call order respects what the robot can physically do (no ``place`` without
a held object, no motion on a stale observation, no ``home`` while carrying).
Only then does anything execute.

The planner is an LLM, reached through a ``Proposer`` interface so the loop is
testable offline with recorded proposals. The model is given the skill registry,
the world state, and the failure history; it returns JSON. It is never given a
camera, a solver, or a pose it could compute -- an unknown argument like
``pose`` or ``xyz`` is rejected by the registry, not by a convention.

Failure means a *different* plan
--------------------------------
A failed call is added to ``blocked_calls`` and is rejected outright if it
appears again: a plan-level repeat is not a retry, it is the same attempt with
a fresh timestamp. Transient faults are retried *inside* the skill backend
(``skills.RetryingBackend``, for skills declared retryable); the planner exists
for the failures a retry cannot fix -- the wrong object, a blocked region, an
orientation that needs a regrasp. Every plan is also compared by key against
the plans already tried, so an identical plan is impossible, and each object
has a hard attempt cap so "try another object" cannot become an infinite loop.
When the re-plan budget is spent the runner stops and reports; it does not keep
asking.

Bounds are structural, not advisory: ``MAX_PLAN_STEPS``, ``MAX_REPLANS`` and
``MAX_OBJECT_ATTEMPTS`` are enforced in code and covered by tests.
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from pipeline import skills as S

# --- hard bounds ------------------------------------------------------------

MAX_PLAN_STEPS = 12
MAX_REPLANS = 3
MAX_PROPOSALS_PER_TURN = 2
MAX_OBJECT_ATTEMPTS = 2
MAX_CONTINUATIONS = 1      # a plan may end in scan() and ask to be finished once


class PlanningError(RuntimeError):
    """Base class for planner failures."""


class PlanRejected(PlanningError):
    """Proposal did not validate. Carries every violation, for feedback."""

    def __init__(self, violations: Sequence[str], raw: Any = None) -> None:
        self.violations = list(violations)
        self.raw = raw
        super().__init__("; ".join(self.violations))


class ProposalError(PlanningError):
    """The proposer could not produce JSON at all (transport, parse)."""


class ReplanExhausted(PlanningError):
    """No different, valid plan was found within the budget."""


# --- typed output -----------------------------------------------------------


@dataclass(frozen=True)
class Plan:
    """A validated, ordered sequence of calls."""

    calls: Tuple[S.SkillCall, ...]
    instruction: str = ""
    reason: str = ""
    attempt: int = 0
    replan_of: Optional[str] = None
    # True when the plan ends with scan() because the objects it needs can
    # only be bound to ids after perception; the planner is then asked once,
    # on the fresh world, for the rest.
    continues: bool = False

    def __len__(self) -> int:
        return len(self.calls)

    def key(self) -> str:
        return json.dumps([c.to_dict() for c in self.calls], sort_keys=True, separators=(",", ":"))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "instruction": self.instruction,
            "reason": self.reason,
            "attempt": self.attempt,
            "replan_of": self.replan_of,
            "continues": self.continues,
            "steps": len(self.calls),
            "plan": [c.to_dict() for c in self.calls],
        }

    def render(self) -> str:
        return "\n".join(f"{i + 1}. {c.render()}" for i, c in enumerate(self.calls))

    def objects_used(self) -> List[str]:
        out = []
        for c in self.calls:
            oid = c.args.get("object")
            if isinstance(oid, str):
                out.append(oid)
        return out


# --- validation -------------------------------------------------------------


def _raw_calls(raw: Any) -> Tuple[List[Mapping[str, Any]], str, bool]:
    """Accept ``{"plan": [...], "reason": str, "continue": bool}`` or a bare list."""
    reason = ""
    cont = False
    if isinstance(raw, Mapping):
        unknown = set(raw) - {"plan", "reason", "notes", "continue"}
        if unknown:
            raise PlanRejected([f"response has unknown top-level keys {sorted(unknown)}"],
                               raw)
        if "plan" not in raw:
            raise PlanRejected(["response has no 'plan' key"], raw)
        plan = raw["plan"]
        reason = str(raw.get("reason") or "")
        cont = raw.get("continue", False)
        if not isinstance(cont, bool):
            raise PlanRejected(["'continue' must be true/false"], raw)
    elif isinstance(raw, list):
        plan = raw
    else:
        raise PlanRejected([f"response must be an object with 'plan', got {type(raw).__name__}"],
                           raw)
    if not isinstance(plan, list):
        raise PlanRejected([f"'plan' must be a list, got {type(plan).__name__}"], raw)
    return plan, reason, cont


def build_plan(
    raw: Any,
    *,
    world: S.WorldState,
    instruction: str = "",
    max_steps: int = MAX_PLAN_STEPS,
    ttl_s: float = S.SCAN_TTL_S,
    previous_plans: Sequence[Plan] = (),
    blocked_calls: Sequence[str] = (),
    object_attempts: Optional[Mapping[str, int]] = None,
    attempt: int = 0,
    replan_of: Optional[str] = None,
    rescan_ok_calls: Optional[Mapping[str, int]] = None,
    allow_continue: bool = True,
) -> Plan:
    """Turn a proposal into a :class:`Plan`, or raise :class:`PlanRejected`.

    Validation happens against a *simulated* context: ``scan`` makes the world
    fresh, ``grasp`` fills the hand, ``place`` empties it. A plan that only
    works if two things are held at once is rejected here, before execution.
    """
    entries, reason, cont = _raw_calls(raw)
    v: List[str] = []

    if not entries:
        raise PlanRejected([f"plan is empty: {reason}" if reason else "plan is empty"], raw)
    if len(entries) > int(max_steps):
        raise PlanRejected(
            [f"plan has {len(entries)} steps; the limit is {int(max_steps)}. "
             "Split the instruction into a smaller goal."],
            raw,
        )

    ctx = world.context(ttl_s)
    calls: List[S.SkillCall] = []
    blocked = set(blocked_calls)
    attempts = dict(object_attempts or {})
    rescan_ok = dict(rescan_ok_calls or {})
    used_rescan = False

    for i, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            v.append(f"step {i + 1}: must be an object with 'skill' and 'args'")
            continue
        extra = set(entry) - {"skill", "args", "note"}
        if extra:
            v.append(f"step {i + 1}: unknown keys {sorted(extra)}")
        skill = entry.get("skill")
        if not isinstance(skill, str) or not skill:
            v.append(f"step {i + 1}: 'skill' must be a non-empty string")
            continue
        call, arg_v = S.normalise_call(skill, entry.get("args"))
        v.extend(f"step {i + 1}: {msg}" for msg in arg_v)
        if arg_v:
            continue
        if calls and calls[-1].key() == call.key():
            v.append(f"step {i + 1}: repeats step {i} verbatim ({call.render()}); a "
                     "no-op repeat is never part of a valid plan")
            continue

        oid = call.args.get("object")
        if isinstance(oid, str) and attempts.get(oid, 0) >= MAX_OBJECT_ATTEMPTS:
            v.append(
                f"step {i + 1}: {oid!r} has already failed {attempts[oid]} times; "
                "choose a different object or stop with abort()"
            )
            continue

        if call.key() in blocked:
            decl = S.SKILLS[call.skill]
            if (call.key() in rescan_ok and ctx.scanned
                    and rescan_ok[call.key()] <= decl.rescan_retries):
                # The one re-perceived retry this skill declares: allowed only
                # behind a scan() in this plan, and the per-object cap still holds.
                used_rescan = True
                pre = S.check_call(call, ctx, ttl_s)
                if pre:
                    v.extend(f"step {i + 1}: {msg}" for msg in pre)
                    continue
                S.apply_effect(call, S.SkillResult(True, call.skill), ctx, ttl_s)
                calls.append(call)
                continue
            v.append(
                f"step {i + 1}: {call.render()} is the call that just failed. "
                "Re-planning must change it: use another object, another target, "
                "or stop with abort(). A scan() does not make the same call new."
            )
            continue

        pre = S.check_call(call, ctx, ttl_s)
        if pre:
            v.extend(f"step {i + 1}: {msg}" for msg in pre)
            continue
        S.apply_effect(call, S.SkillResult(True, call.skill), ctx, ttl_s)
        calls.append(call)

        if call.skill == "abort":
            if i != len(entries) - 1:
                v.append("abort() must be the last call in a plan")
            break

    if cont and (not allow_continue or not calls or calls[-1].skill != "scan"):
        v.append("'continue' is only allowed once, on a plan that ends with scan()")
    if v:
        raise PlanRejected(v, raw)
    if not calls:
        raise PlanRejected(["plan contains no executable call"], raw)

    plan = Plan(tuple(calls), instruction=instruction, reason=reason,
                attempt=attempt, replan_of=replan_of, continues=bool(cont))
    for prev in previous_plans:
        if prev.key() == plan.key() and not used_rescan:
            raise PlanRejected(
                [f"plan is identical to attempt {prev.attempt}, which was already "
                 "run; re-planning must change something"], raw)
    return plan


# --- proposer interface -----------------------------------------------------


@dataclass(frozen=True)
class PlanningRequest:
    """Everything the model is allowed to see."""

    instruction: str
    world: Mapping[str, Any]
    feedback: Tuple[str, ...] = ()
    history: Tuple[Mapping[str, Any], ...] = ()
    max_steps: int = MAX_PLAN_STEPS
    attempt: int = 0
    continuation: bool = False

    def to_prompt(self) -> str:
        payload = {
            "instruction": self.instruction,
            "phase": ("continuation: the scan() that ended the previous plan has run; "
                      "plan the rest on this world, without 'continue'") if self.continuation else "plan",
            "world_state": self.world,
            "max_steps": self.max_steps,
            "previous_attempts": list(self.history),
            "validation_feedback": list(self.feedback),
        }
        return json.dumps(payload, indent=2)


class Proposer:
    """Returns one raw plan proposal for a request."""

    def propose(self, request: PlanningRequest) -> Any:  # pragma: no cover - interface
        raise NotImplementedError


class ScriptedProposer(Proposer):
    """Recorded proposals, used by the tests and by offline replay."""

    def __init__(self, proposals: Mapping[str, Sequence[Any]] | Sequence[Any]) -> None:
        self._by_instruction: Dict[str, List[Any]] = {}
        self._flat: List[Any] = []
        if isinstance(proposals, Mapping):
            self._by_instruction = {k: list(v) for k, v in proposals.items()}
        else:
            self._flat = list(proposals)
        self.seen: List[PlanningRequest] = []

    def propose(self, request: PlanningRequest) -> Any:
        self.seen.append(request)
        queue = self._by_instruction.get(request.instruction)
        if queue is None and len(self._by_instruction) == 1:
            queue = next(iter(self._by_instruction.values()))
        if queue is None:
            queue = self._flat
        if not queue:
            raise ProposalError(f"no scripted proposal left for {request.instruction!r}")
        return queue.pop(0) if len(queue) > 1 else queue[0]


SYSTEM_PROMPT = """You are the task planner for a bimanual OpenArm v1 robot.

You choose and order atomic skills. You never compute geometry.

Hard rules:
1. Output JSON only: {{"plan": [{{"skill": "...", "args": {{...}}}}, ...], "reason": "one sentence"}}.
2. Use only the skills and argument names below. An unknown skill or argument is rejected.
3. Never output a pose, coordinate, quaternion, distance or angle that is not in
   the world state. Targets are object ids and named regions only.
4. If the world observation is stale (fresh=false) or the objects you need are
   absent, the first call MUST be scan(). Later calls may use object ids that
   the scan will reveal.
5. Respect preconditions. In particular: grasp before lift/place/orient, place
   before home, one object in the hand at a time.
6. Maximum {max_steps} steps. Prefer the shortest plan that achieves the goal.
7. If the instruction cannot be done with these skills, return an empty plan
   and say why in "reason".
8. If the objects you need are not in the world state at all, return
   {{"plan": [{{"skill": "scan", "args": {{}}}}], "continue": true}} and you will be
   asked again on the scanned world.
9. Putting an object INTO a box: nudge(object, away_from=box), scan, grasp,
   verify_hold, place_in, verify_placed, home. nudge answers not_needed when the
   object is already clear; after a real push the object must be re-scanned.

Skill registry:
{contract}
"""


# Provider presets: OPENARM_LLM_PROVIDER=<name> fills in what is not set explicitly.
# The API key is never stored here or in logs: it is read from a file at request time.
PROVIDERS: Dict[str, Dict[str, Any]] = {
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "api_key_file": "~/Documents/deepseek-apikey.txt",
        "json_mode": True,
    },
    "ollama": {"base_url": "http://127.0.0.1:11434/v1", "json_mode": False},
    "lmstudio": {"base_url": "http://127.0.0.1:1234/v1", "json_mode": False},
}


def _read_key_file(path: str) -> str:
    p = os.path.expanduser(path)
    try:
        with open(p, "r", encoding="utf-8") as fh:
            key = fh.read().strip()
    except OSError as exc:
        raise ProposalError(f"cannot read API key file {p}: {type(exc).__name__}") from exc
    if not key:
        raise ProposalError(f"API key file {p} is empty")
    return key


class LLMProposer(Proposer):
    """OpenAI-compatible chat completions. Local by default (LM Studio/Ollama).

    ``OPENARM_LLM_PROVIDER=deepseek`` selects DeepSeek (``deepseek-chat``, JSON
    mode, key read from ``~/Documents/deepseek-apikey.txt`` or
    ``OPENARM_LLM_API_KEY_FILE``). A cloud planner does not compete with the
    perception models for the 10 GB of VRAM.

    No SDK dependency: the transport is :mod:`urllib`, so the planner runs in
    the same interpreter as the ROS-free pipeline. The model is configured by
    environment, never by a hard-coded key:

    ``OPENARM_LLM_BASE_URL`` (default ``http://127.0.0.1:1234/v1``),
    ``OPENARM_LLM_MODEL``, ``OPENARM_LLM_API_KEY`` (optional).
    """

    def __init__(
        self,
        *,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout_s: float = 90.0,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        log: Any = print,
    ) -> None:
        preset = PROVIDERS.get((os.environ.get("OPENARM_LLM_PROVIDER") or "").lower(), {})
        self.provider = (os.environ.get("OPENARM_LLM_PROVIDER") or "").lower() or None
        self.base_url = (base_url or os.environ.get("OPENARM_LLM_BASE_URL") or preset.get("base_url")
                         or "http://127.0.0.1:1234/v1").rstrip("/")
        self.model = model or os.environ.get("OPENARM_LLM_MODEL") or preset.get("model") or ""
        self.api_key = api_key if api_key is not None else os.environ.get("OPENARM_LLM_API_KEY", "")
        self.api_key_file = os.environ.get("OPENARM_LLM_API_KEY_FILE") or preset.get("api_key_file")
        jm = os.environ.get("OPENARM_LLM_JSON_MODE")
        self.json_mode = (jm.lower() in ("1", "true", "yes")) if jm else bool(preset.get("json_mode", False))
        self.timeout_s = float(timeout_s)
        self.temperature = float(temperature)
        # A plan is a few hundred tokens. An unbounded completion is a latency
        # and cost risk with no upside, and it turns a confused model into a
        # five-minute wait instead of a rejected proposal.
        self.max_tokens = int(max_tokens)
        self.log = log

    def _key(self) -> str:
        if self.api_key:
            return self.api_key
        if self.api_key_file:
            return _read_key_file(self.api_key_file)
        return ""

    def _model(self) -> str:
        if self.model:
            return self.model
        req = urllib.request.Request(f"{self.base_url}/models")
        key = self._key()
        if key:
            req.add_header("Authorization", f"Bearer {key}")
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = data.get("data") or data.get("models") or []
        if not models:
            raise ProposalError("no model available at the LLM endpoint")
        first = models[0]
        return str(first.get("id") or first.get("model") or first.get("name"))

    def propose(self, request: PlanningRequest) -> Any:
        system = SYSTEM_PROMPT.format(max_steps=request.max_steps, contract=S.contract_text())
        body = {
            "model": self._model(),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": request.to_prompt()},
            ],
        }
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json"}
        key = self._key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"), headers=headers, method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
            raise ProposalError(f"LLM request failed: {type(exc).__name__}: {exc}") from exc
        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProposalError(f"unexpected LLM response shape: {payload!r}") from exc
        return _parse_json_content(content)


def _parse_json_content(content: str) -> Any:
    import re

    # reasoning models (Qwen "thinking", DeepSeek-R1) prepend <think>...</think>;
    # its braces would otherwise be mistaken for the plan
    text = re.sub(r"<think>.*?</think>", "", content or "", flags=re.S).strip()
    if text.startswith("```"):
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError as exc:
            raise ProposalError(f"LLM returned invalid JSON: {exc}") from exc
    raise ProposalError("LLM returned no JSON object")


# --- deterministic task templates ------------------------------------------
#
# A task the cell must do reliably is not left to the model's taste. A template
# recognises the instruction, binds the words to perceived object ids, and
# emits the fixed skill order; its plans go through the same build_plan()
# validator as the model's. Anything it does not recognise goes to the fallback
# proposer (the LLM) unchanged.

CONTAINER_WORDS = frozenset({"box", "bin", "container", "tray", "basket", "crate", "carton",
                             "tub", "bowl"})
_STOP_WORDS = frozenset({"the", "a", "an", "of", "my", "that", "this", "it"})
_CLAUSE_WORDS = frozenset({"and", "then", "after", "before", "but", "not", "dont", "don",
                           "without", "except", "or", "unless", "if", "while"})
_PUT = r"(?:put|place|drop|move|set|keep|insert|stow|pack)"
_IN = r"(?:inside\s+of|inside|into|in)"
_PHRASE = r"[a-z][a-z0-9 \-]*?"
PLACE_IN_RE = re.compile(
    rf"^\s*(?:please\s+)?(?:(?:can|could)\s+you\s+)?(?:"
    rf"(?:pick\s+up|pick|grab|take|grasp)\s+(?:the\s+|a\s+)?(?P<o1>{_PHRASE})"
    rf"(?:\s*,\s*|\s+)(?:and\s+)?(?:then\s+)?{_PUT}\s+it"
    rf"|{_PUT}\s+(?:the\s+|a\s+)?(?P<o2>{_PHRASE})"
    rf")\s+{_IN}\s+(?:the\s+|a\s+)?(?P<c>{_PHRASE})\s*(?:,?\s*please)?\s*[.!]?\s*$",
    re.I,
)
PLACE_IN_SEQUENCE = ("scan", "nudge", "scan", "grasp", "verify_hold", "place_in", "verify_placed", "home")
PICK_SKILLS = ("grasp", "verify_hold")


def _words(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP_WORDS}


def match_place_in(instruction: str) -> Optional[Tuple[str, str]]:
    """(object phrase, container phrase) for a put-X-in-the-box instruction, else None.

    Compound or negated instructions ("... then go home", "don't ...") do not
    match: they are not this task, and the template must not half-do them.
    """
    m = PLACE_IN_RE.match(instruction or "")
    if not m:
        return None
    obj = (m.group("o1") or m.group("o2") or "").strip()
    cont = (m.group("c") or "").strip()
    for phrase in (obj, cont):
        toks = re.findall(r"[a-z0-9]+", phrase.lower())
        if not toks or len(toks) > 4 or _CLAUSE_WORDS & set(toks):
            return None
    return obj, cont


def _object_words(oid: str, raw: Mapping[str, Any]) -> set:
    return _words(re.sub(r"_\d+$", "", oid).replace("_", " ")) | _words(str(raw.get("label") or ""))


def _is_container(oid: str, raw: Mapping[str, Any]) -> bool:
    if raw.get("container") is not None:
        return bool(raw["container"])
    return bool(_object_words(oid, raw) & CONTAINER_WORDS)


def _bind(phrase: str, objects: Mapping[str, Mapping[str, Any]], *,
          container: bool) -> Tuple[Optional[str], str]:
    """Object id for a phrase among containers or non-containers: (id, "") or (None, why)."""
    want = _words(phrase)
    scored: List[Tuple[int, str]] = []
    for oid, raw in objects.items():
        if raw.get("visible") is False or _is_container(oid, raw) != container:
            continue
        if not container and raw.get("graspable") is False:
            continue
        score = len(want & _object_words(oid, raw))
        if score:
            scored.append((score, oid))
    if not scored:
        return None, f"no {'container' if container else 'graspable object'} matching {phrase!r} is in view"
    scored.sort(reverse=True)
    best = [oid for sc, oid in scored if sc == scored[0][0]]
    if len(best) > 1:
        return None, f"{phrase!r} is ambiguous: {sorted(best)}; not guessing"
    return best[0], ""


def place_in_plan(obj: str, container: str, *, scan_first: bool = True) -> List[Dict[str, Any]]:
    # nudge is always planned: the backend answers not_needed when the object
    # already has the palm clearance, and the extra scan() is then a cheap no-op.
    calls = [
        {"skill": "nudge", "args": {"object": obj, "away_from": container}},
        {"skill": "scan", "args": {}},
        {"skill": "grasp", "args": {"object": obj}},
        {"skill": "verify_hold", "args": {"object": obj}},
        {"skill": "place_in", "args": {"container": container}},
        {"skill": "verify_placed", "args": {"object": obj, "container": container}},
        {"skill": "home", "args": {}},
    ]
    return ([{"skill": "scan", "args": {}}] if scan_first else []) + calls


class TemplateProposer(Proposer):
    """Fixed plans for the pick-and-place-into-a-box task; everything else -> fallback.

    Plan: scan -> nudge(obj, box) -> scan -> grasp(obj) -> verify_hold(obj) -> place_in(box)
    -> verify_placed -> home. nudge -> not_needed skips the push (benign code).
    Ids are bound from the world state; if they are not there yet the plan is
    [scan] + continue, and binding happens once on the scanned world.

    Recovery (from the failure history, not from the model):
      * grasp failed, or verify_hold said not_held, with the hand empty: re-perceive
        and run the whole pick again, once (``grasp.rescan_retries``);
      * any second pick failure, verify_placed failing, or an empty hand otherwise:
        home, abort -- the object is not placed twice;
      * place_in failing, or any failure while holding: abort only, reporting
        that the object is still held. Never a second place_in, never a lower one.
    """

    def __init__(self, fallback: Optional[Proposer] = None) -> None:
        self.fallback = fallback
        self.seen: List[PlanningRequest] = []

    def propose(self, request: PlanningRequest) -> Any:
        self.seen.append(request)
        parsed = match_place_in(request.instruction)
        if parsed is None:
            if self.fallback is None:
                raise ProposalError(f"no template matches {request.instruction!r} and no fallback proposer")
            return self.fallback.propose(request)
        return self._place_in(request, *parsed)

    @staticmethod
    def _refuse(reason: str) -> Dict[str, Any]:
        return {"plan": [], "reason": reason}

    def _place_in(self, request: PlanningRequest, obj_phrase: str, cont_phrase: str) -> Dict[str, Any]:
        if _words(obj_phrase) <= CONTAINER_WORDS:
            return self._refuse(f"{obj_phrase!r} is a container, not something to put in {cont_phrase!r}")
        if _words(obj_phrase) == _words(cont_phrase):
            return self._refuse(f"cannot put {obj_phrase!r} inside itself")
        world = request.world
        objects: Mapping[str, Mapping[str, Any]] = world.get("objects") or {}
        held = world.get("held")
        failures = [h["failure"] for h in request.history if h.get("failure")]

        if failures:
            last = failures[-1]
            skill, code = last.get("skill"), last.get("code")
            pick_failures = sum(1 for f in failures if f.get("skill") in PICK_SKILLS)
            decl = S.SKILLS.get(str(skill))
            if (held is None and skill in PICK_SKILLS and pick_failures <= 1
                    and decl is not None and code in decl.rescan_retry_codes):
                oid, why = _bind(obj_phrase, objects, container=False)
                cid, why_c = _bind(cont_phrase, objects, container=True)
                if oid and cid:
                    return {"plan": place_in_plan(oid, cid),
                            "reason": f"{skill} failed ({code}): re-perceive and retry the pick once"}
                return {"plan": [{"skill": "home", "args": {}}, {"skill": "abort", "args": {}}],
                        "reason": f"{skill} failed ({code}) and the retry cannot bind: {why or why_c}"}
            if held:
                return {"plan": [{"skill": "abort", "args": {}}],
                        "reason": f"{skill} failed ({code}) while holding {held!r}: stop, no "
                                  "second place and no auto-release"}
            if skill == "scan":
                return {"plan": [{"skill": "abort", "args": {}}],
                        "reason": f"scan failed ({code}); nothing moved"}
            if skill == "nudge":
                return {"plan": [{"skill": "home", "args": {}}, {"skill": "abort", "args": {}}],
                        "reason": f"nudge failed ({code}); the hand is empty: home, abort, no second push"}
            return {"plan": [{"skill": "home", "args": {}}, {"skill": "abort", "args": {}}],
                    "reason": f"{skill} failed ({code}); retry budget for this task is spent"}

        if held:
            return self._refuse(f"the hand already holds {held!r}; this task starts empty-handed")
        oid, why = _bind(obj_phrase, objects, container=False)
        cid, why_c = _bind(cont_phrase, objects, container=True)
        if oid and cid:
            return {"plan": place_in_plan(oid, cid, scan_first=not request.continuation),
                    "reason": f"template: {oid} into {cid}"}
        if not request.continuation:
            return {"plan": [{"skill": "scan", "args": {}}], "continue": True,
                    "reason": f"bind after perception ({why or why_c})"}
        return self._refuse(f"after scanning: {why or why_c}")


# --- the planner ------------------------------------------------------------


class Planner:
    """Builds, validates and re-builds plans. One instance per instruction."""

    def __init__(
        self,
        proposer: Proposer,
        *,
        max_plan_steps: int = MAX_PLAN_STEPS,
        max_replans: int = MAX_REPLANS,
        proposals_per_turn: int = MAX_PROPOSALS_PER_TURN,
        ttl_s: float = S.SCAN_TTL_S,
        log: Any = print,
    ) -> None:
        self.proposer = proposer
        self.max_plan_steps = int(max_plan_steps)
        self.max_replans = int(max_replans)
        self.proposals_per_turn = int(proposals_per_turn)
        self.ttl_s = float(ttl_s)
        self.log = log
        self.instruction = ""
        self.plans: List[Plan] = []
        self.failures: List[S.SkillFailure] = []
        self.replans_used = 0
        self._blocked: List[str] = []
        self._attempts: Dict[str, int] = {}
        self._rescan_ok: Dict[str, int] = {}
        self._plan_failures: Dict[int, S.SkillFailure] = {}
        self.continuations_used = 0

    # -- public ------------------------------------------------------------

    def plan(self, instruction: str, world: S.WorldState) -> Plan:
        self.instruction = instruction
        self.plans, self.failures = [], []
        self.replans_used = 0
        self._blocked, self._attempts = [], {}
        self._rescan_ok, self._plan_failures = {}, {}
        self.continuations_used = 0
        request = self._request(world, attempt=1)
        plan = self._propose_and_build(request, world, attempt=1, replan_of=None,
                                       initial=True)
        self.plans.append(plan)
        self.log(f"planner: {len(plan)} step(s)\n{plan.render()}")
        return plan

    def replan(self, failure: S.SkillFailure, world: S.WorldState, *,
               failed_call: Optional[S.SkillCall] = None) -> Plan:
        if self.replans_used >= self.max_replans:
            raise ReplanExhausted(
                f"re-plan budget of {self.max_replans} is spent; last failure: "
                f"{failure.skill}: {failure.code}"
            )
        self.replans_used += 1
        self.failures.append(failure)
        oid = failure.object_id
        if oid is None and failed_call is not None:
            cand = failed_call.args.get("object")
            oid = cand if isinstance(cand, str) else None
        if oid:
            self._attempts[oid] = self._attempts.get(oid, 0) + 1
        if failed_call is not None:
            self._blocked.append(failed_call.key())
            decl = S.SKILLS.get(failed_call.skill)
            if decl is not None and decl.rescan_retries and failure.code in decl.rescan_retry_codes:
                self._rescan_ok[failed_call.key()] = self._rescan_ok.get(failed_call.key(), 0) + 1
        if self.plans:
            self._plan_failures[self.plans[-1].attempt] = failure

        attempt = len(self.plans) + 1
        previous = "; ".join(
            f"attempt {p.attempt}: {[c.render() for c in p.calls]}" for p in self.plans
        )
        feedback = (
            f"Attempt {attempt - 1} failed. {failure.skill} returned "
            f"code={failure.code!r}: {failure.detail}. "
            + (f"The call {failed_call.render()} may be re-issued once, only after a "
               "new scan() in the same plan. "
               if failed_call is not None and failed_call.key() in self._rescan_ok else
               f"The call {failed_call.render() if failed_call else failure.skill} is "
               "now forbidden; do not re-issue it. Change the object, the target, "
               "the order, or stop with abort(). ")
            + f"Plans already tried: {previous}",
        )
        request = self._request(world, attempt=attempt, feedback=feedback)
        plan = self._propose_and_build(request, world, attempt=attempt,
                                       replan_of=failure.skill, initial=False)
        self.plans.append(plan)
        self.log(f"planner: re-plan {self.replans_used}/{self.max_replans} "
                 f"after {failure.skill}:{failure.code}\n{plan.render()}")
        return plan

    def continue_plan(self, world: S.WorldState) -> Plan:
        """Finish a plan that ended in scan() with ``continue``, on the scanned world.

        Bounded by ``MAX_CONTINUATIONS``; the continuation itself may not ask to
        continue again, so perceive -> bind -> act cannot become a scan loop.
        """
        if self.continuations_used >= MAX_CONTINUATIONS:
            raise ReplanExhausted(f"continuation budget of {MAX_CONTINUATIONS} is spent")
        self.continuations_used += 1
        attempt = len(self.plans) + 1
        request = self._request(world, attempt=attempt, continuation=True)
        plan = self._propose_and_build(request, world, attempt=attempt, replan_of=None,
                                       initial=True, allow_continue=False)
        self.plans.append(plan)
        self.log(f"planner: continuation on the scanned world\n{plan.render()}")
        return plan

    # -- internals ---------------------------------------------------------

    def _history(self) -> Tuple[Mapping[str, Any], ...]:
        out: List[Mapping[str, Any]] = []
        for plan in self.plans:
            entry: Dict[str, Any] = {
                "attempt": plan.attempt,
                "plan": [c.to_dict() for c in plan.calls],
            }
            f = self._plan_failures.get(plan.attempt)
            if f is not None:
                entry["failure"] = {"skill": f.skill, "code": f.code,
                                    "detail": f.detail, "evidence": f.evidence}
            out.append(entry)
        return tuple(out)

    def _request(self, world: S.WorldState, *, attempt: int,
                 feedback: Sequence[str] = (), continuation: bool = False) -> PlanningRequest:
        return PlanningRequest(
            instruction=self.instruction,
            world=world.to_dict(self.ttl_s),
            feedback=tuple(feedback),
            history=self._history(),
            max_steps=self.max_plan_steps,
            attempt=attempt,
            continuation=continuation,
        )

    def _propose_and_build(self, request: PlanningRequest, world: S.WorldState, *,
                           attempt: int, replan_of: Optional[str],
                           initial: bool, allow_continue: bool = True) -> Plan:
        feedback = list(request.feedback)
        last: Optional[Exception] = None
        for _ in range(max(1, self.proposals_per_turn)):
            req = PlanningRequest(
                instruction=request.instruction, world=request.world,
                feedback=tuple(feedback), history=request.history,
                max_steps=request.max_steps, attempt=request.attempt,
                continuation=request.continuation,
            )
            try:
                raw = self.proposer.propose(req)
            except ProposalError as exc:
                last = exc
                feedback.append(str(exc))
                continue
            try:
                return build_plan(
                    raw, world=world, instruction=self.instruction,
                    max_steps=self.max_plan_steps, ttl_s=self.ttl_s,
                    previous_plans=self.plans, blocked_calls=self._blocked,
                    object_attempts=self._attempts, attempt=attempt,
                    replan_of=replan_of, rescan_ok_calls=self._rescan_ok,
                    allow_continue=allow_continue and self.continuations_used < MAX_CONTINUATIONS,
                )
            except PlanRejected as exc:
                last = exc
                feedback.extend(exc.violations)
                self.log(f"planner: proposal rejected ({len(exc.violations)} issue(s)): "
                         f"{exc.violations[0]}")
        if initial:
            if isinstance(last, PlanRejected):
                raise last
            raise PlanRejected([str(last or "no proposal")])
        raise ReplanExhausted(
            f"no valid different plan after {self.replans_used} re-plan(s): {last}"
        )


# --- execution --------------------------------------------------------------


@dataclass
class RunReport:
    status: str                       # succeeded | aborted | rejected
    instruction: str
    reason: str = ""
    plans: List[Plan] = field(default_factory=list)
    records: List[Dict[str, Any]] = field(default_factory=list)
    replans: int = 0

    def __bool__(self) -> bool:
        return self.status == "succeeded"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "instruction": self.instruction,
            "reason": self.reason,
            "replans": self.replans,
            "plans": [p.to_dict() for p in self.plans],
            "records": self.records,
        }


class PlanRunner:
    """Execute a plan, re-planning on failure within the hard bounds."""

    def __init__(self, planner: Planner, backend: S.SkillBackend, world: S.WorldState,
                 *, ttl_s: float = S.SCAN_TTL_S, log: Any = print) -> None:
        self.planner = planner
        self.backend = backend
        self.world = world
        self.ttl_s = float(ttl_s)
        self.log = log

    def run(self, instruction: str) -> RunReport:
        report = RunReport("rejected", instruction)
        try:
            plan = self.planner.plan(instruction, self.world)
        except PlanRejected as exc:
            report.reason = f"plan rejected: {exc}"
            return report
        except ProposalError as exc:
            report.reason = f"no proposal: {exc}"
            return report

        budget = self.planner.max_plan_steps * (self.planner.max_replans + 1 + MAX_CONTINUATIONS)
        executed = 0

        while True:
            report.plans.append(plan)
            ctx = self.world.context(self.ttl_s)
            failure: Optional[S.SkillFailure] = None
            failed_call: Optional[S.SkillCall] = None

            for call in plan.calls:
                if executed >= budget:
                    report.status = "aborted"
                    report.reason = f"call budget of {budget} exhausted"
                    return self._stop(report)
                executed += 1
                result = self.backend.execute(call, ctx, self.ttl_s)
                report.records.append({
                    "plan": plan.attempt,
                    "call": call.to_dict(),
                    "result": result.to_dict(),
                })
                if call.skill == "abort":
                    report.status = "aborted"
                    report.reason = "abort() executed" + (f": {plan.reason}" if plan.reason else "")
                    if self.world.held:
                        report.reason += (f"; robot is still holding {self.world.held!r} "
                                          "(no safe auto-release)")
                    report.replans = self.planner.replans_used
                    return report
                if result.ok:
                    S.apply_effect(call, result, ctx, self.ttl_s)
                    S.apply_effect_world(call, result, self.world, self.ttl_s)
                    if self.world.scan_age_s != float("inf"):
                        self.world.scan_age_s += float(result.duration_s)
                    self.log(f"  ok   {call.render()}")
                    continue

                S.apply_failure(call, result, ctx)
                S.apply_effect_world(call, result, self.world, self.ttl_s)
                failure = S.SkillFailure(
                    call.skill, result.code, result.detail,
                    retryable=S.SKILLS[call.skill].retryable if call.skill in S.SKILLS else False,
                    evidence=result.evidence,
                    object_id=(call.args.get("object")
                               if isinstance(call.args.get("object"), str) else None),
                )
                failed_call = call
                self.log(f"  FAIL {call.render()} -> {result.code}: {result.detail}")
                break

            if failure is None:
                if plan.continues:
                    try:
                        plan = self.planner.continue_plan(self.world)
                    except (PlanRejected, ReplanExhausted, ProposalError) as exc:
                        # Only scan() has run: nothing moved, so nothing is sent now.
                        report.status = "rejected"
                        report.reason = f"no plan after perception: {exc}"
                        return report
                    continue
                report.status = "succeeded"
                report.reason = f"{len(plan)} step(s) completed"
                return report

            try:
                plan = self.planner.replan(failure, self.world, failed_call=failed_call)
            except ReplanExhausted as exc:
                report.status = "aborted"
                report.reason = str(exc)
                return self._stop(report)
            report.replans = self.planner.replans_used

    def _stop(self, report: RunReport) -> RunReport:
        """Safe stop: never leave the arm holding something unattended."""
        report.replans = self.planner.replans_used
        if self.world.held:
            result = self.backend.abort()
            report.records.append({"plan": None, "call": {"skill": "abort", "args": {}},
                                   "result": result.to_dict()})
            report.reason += f"; robot is still holding {self.world.held!r} " \
                             "(no safe auto-release)"
            return report
        try:
            home = self.backend.home()
        except Exception as exc:  # noqa: BLE001 - the stop must not raise
            home = S.SkillResult(False, "home", "exception", str(exc))
            report.reason += f"; home failed: {exc}"
        report.records.append({"plan": None, "call": {"skill": "home", "args": {}},
                               "result": home.to_dict()})
        abort = self.backend.abort()
        report.records.append({"plan": None, "call": {"skill": "abort", "args": {}},
                               "result": abort.to_dict()})
        return report


# --- CLI --------------------------------------------------------------------

DEMO_WORLD: Dict[str, Any] = {
    # Heights respect the measured table top (z = 0.2123 m in openarm_body_link0,
    # config/static_scene.yaml). Object xyz are centroids of ~5 cm packages lying
    # on the table; region xyz are TCP release poses ~5 cm above the table, which
    # pipeline.table_guard.check_target accepts. The previous values (z = 0.19 /
    # 0.20) were below the table top.
    "frame": "openarm_body_link0",
    "scan_age_s": 1.0,
    "objects": {
        "red_box": {"label": "red box", "xyz": [0.30, 0.10, 0.237], "width_m": 0.06},
        "blue_box": {"label": "blue box", "xyz": [0.30, -0.10, 0.237], "width_m": 0.06},
        "package_1": {"label": "package", "xyz": [0.28, 0.02, 0.237],
                      "label_yaw_rad": 1.10, "label_up_possible": True},
    },
    "regions": {
        "home": {"xyz": [0.20, 0.0, 0.35]},
        "left_pad": {"xyz": [0.28, 0.16, 0.27]},
        "right_pad": {"xyz": [0.28, -0.16, 0.27]},
        "belt": {"xyz": [0.30, 0.0, 0.27]},
    },
    "held": None,
}


def _load_world(path: Optional[str]) -> S.WorldState:
    if not path:
        return S.WorldState.from_dict(DEMO_WORLD)
    with open(path, "r", encoding="utf-8") as fh:
        return S.WorldState.from_dict(json.load(fh))


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Instruction -> validated skill plan.")
    ap.add_argument("instruction")
    ap.add_argument("--world", help="world-state JSON (defaults to a demo scene)")
    ap.add_argument("--execute", action="store_true",
                    help="run on the fake backend (no hardware)")
    ap.add_argument("--proposals", help="JSON file with recorded proposals (offline)")
    ap.add_argument("--max-steps", type=int, default=MAX_PLAN_STEPS)
    ap.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = ap.parse_args(argv)

    world = _load_world(args.world)
    if args.proposals:
        with open(args.proposals, "r", encoding="utf-8") as fh:
            proposer: Proposer = ScriptedProposer(json.load(fh))
    else:
        proposer = LLMProposer()
    planner = Planner(proposer, max_plan_steps=args.max_steps, log=lambda *_a: None)

    if args.execute:
        report = PlanRunner(planner, S.FakeBackend(), world,
                            log=lambda m: print(m, file=sys.stderr)).run(args.instruction)
        if args.json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            print(f"{report.status}: {report.reason}")
            for p in report.plans:
                print(p.render())
        return 0 if report else 1

    plan = planner.plan(args.instruction, world)
    if args.json:
        print(json.dumps(plan.to_dict(), indent=2))
    else:
        print(plan.render())
        if plan.reason:
            print(f"# {plan.reason}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
