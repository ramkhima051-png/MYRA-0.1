from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any

import httpx

from build_registry import build_and_save_registry

REGISTRY_PATH = Path("data/agents_2000.json")
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def load_registry(path: Path = REGISTRY_PATH) -> list[dict[str, Any]]:
    if not path.exists():
        build_and_save_registry(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    agents = raw.get("agents", [])
    if not isinstance(agents, list) or len(agents) == 0:
        raise RuntimeError("Invalid or empty agents registry.")
    return agents


def tokenize(text: str) -> set[str]:
    # Keeps ASCII words and full Devanagari words (including matras/combining marks).
    return set(re.findall(r"[a-zA-Z0-9_]+|[\u0900-\u097F]+", text.lower()))


def score_agents(query: str, agents: list[dict[str, Any]]) -> list[tuple[int, dict[str, Any]]]:
    tokens = tokenize(query)
    q_low = query.lower()
    scored: list[tuple[int, dict[str, Any]]] = []

    for agent in agents:
        score = 0
        for kw in agent["keywords"]:
            if kw in tokens:
                score += 4
            elif len(kw) >= 3 and kw in q_low:
                score += 2
        if score > 0:
            scored.append((score, agent))

    if not scored:
        fallback_domains = {"ai_agents", "software_architecture", "research_analysis", "testing_qa", "technical_writing"}
        for agent in agents:
            if agent["domain"] in fallback_domains:
                scored.append((1, agent))

    scored.sort(key=lambda item: (-item[0], item[1]["id"]))
    return scored


def select_diverse_squad(
    query: str,
    agents: list[dict[str, Any]],
    max_agents: int = 5,
) -> list[dict[str, Any]]:
    ranked = score_agents(query, agents)
    max_agents = max(1, min(10, max_agents))
    selected: list[dict[str, Any]] = []
    used_roles: set[str] = set()
    used_specialties: set[tuple[str, str]] = set()

    for _, agent in ranked:
        if len(selected) >= max_agents:
            break
        key = (agent["domain"], agent["specialty"])
        if key in used_specialties or agent["role"] in used_roles:
            continue
        selected.append(agent)
        used_roles.add(agent["role"])
        used_specialties.add(key)

    for _, agent in ranked:
        if len(selected) >= max_agents:
            break
        key = (agent["domain"], agent["specialty"])
        if key in used_specialties:
            continue
        selected.append(agent)
        used_specialties.add(key)

    if len(selected) < max_agents:
        seen_ids = {a["id"] for a in selected}
        for _, agent in ranked:
            if len(selected) >= max_agents:
                break
            if agent["id"] not in seen_ids:
                selected.append(agent)
                seen_ids.add(agent["id"])

    return selected


def search_agents(
    agents: list[dict[str, Any]],
    q: str = "",
    domain: str = "",
    limit: int = 20,
) -> list[dict[str, Any]]:
    limit = max(1, min(100, limit))
    filtered = agents
    if domain:
        d_low = domain.strip().lower()
        filtered = [a for a in filtered if a["domain"].lower() == d_low]
    if q.strip():
        ranked = score_agents(q, filtered)
        return [a for _, a in ranked[:limit]]
    return filtered[:limit]


def extract_json_safe(text: str) -> dict[str, Any] | None:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    candidate = fence.group(1) if fence else cleaned
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        parsed = json.loads(candidate[start : end + 1])
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


class SwarmEngine:
    def __init__(
        self,
        registry: list[dict[str, Any]] | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        max_concurrency: int = 3,
        timeout_sec: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        self.registry = registry if registry is not None else load_registry()
        self.api_key = (api_key if api_key is not None else os.getenv("AI_API_KEY", "")).strip()
        self.base_url = (base_url if base_url is not None else os.getenv("AI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.model = (model if model is not None else os.getenv("AI_MODEL", "")).strip()
        self.max_concurrency = max(1, min(8, max_concurrency))
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries

    def _check_live_config(self) -> None:
        if not self.api_key:
            raise ValueError("AI_API_KEY is missing. Set it in .env or GitHub Secrets, or use plan_only=True.")
        if not self.model:
            raise ValueError("AI_MODEL is missing. Set an active model name from your API provider.")

    async def _chat(
        self,
        client: httpx.AsyncClient,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> str:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
        }

        last_err = "Unknown request error"
        for attempt in range(self.max_retries):
            try:
                resp = await client.post(url, headers=headers, json=payload)
                if resp.status_code == 200:
                    data = resp.json()
                    choices = data.get("choices") or []
                    if not choices:
                        raise RuntimeError("API returned empty choices.")
                    content = (choices[0].get("message") or {}).get("content", "")
                    if not isinstance(content, str) or not content.strip():
                        raise RuntimeError("API returned empty message content.")
                    return content.strip()

                if resp.status_code in RETRYABLE_STATUS and attempt < self.max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue

                snippet = resp.text[:300].replace("\n", " ")
                raise RuntimeError(f"HTTP {resp.status_code}: {snippet}")

            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                raise RuntimeError(last_err) from exc

        raise RuntimeError(last_err)

    async def run(
        self,
        task: str,
        max_agents: int = 5,
        plan_only: bool = False,
        run_qa: bool = True,
        fix_rounds: int = 1,
    ) -> dict[str, Any]:
        task = task.strip()
        if not task:
            raise ValueError("Task cannot be empty.")

        max_agents = max(1, min(10, max_agents))
        squad = select_diverse_squad(task, self.registry, max_agents=max_agents)

        if plan_only:
            return {
                "mode": "plan_only",
                "total_registry_agents": len(self.registry),
                "selected_count": len(squad),
                "selected_agents": [
                    {
                        "id": a["id"],
                        "name": a["name"],
                        "domain": a["domain"],
                        "specialty": a["specialty"],
                        "role": a["role"],
                        "subtask": f"Handle {a['specialty'].replace('_', ' ')} as {a['role'].replace('_', ' ')}",
                    }
                    for a in squad
                ],
                "qa": {"verdict": "SKIPPED", "issues": []},
                "final_output": (
                    f"Plan-only check complete. MYRA (मायरा) scanned {len(self.registry)} specialist agents "
                    f"and selected {len(squad)} best-matched agents with role diversity. "
                    "Add AI_API_KEY, AI_BASE_URL, and AI_MODEL to run full live execution."
                ),
            }

        self._check_live_config()
        agent_by_id = {a["id"]: a for a in self.registry}
        candidates = [a for _, a in score_agents(task, self.registry)[:25]]
        candidate_lines = "\n".join(
            f"- {a['id']} | {a['domain']} | {a['specialty']} | {a['role']}" for a in candidates
        )

        semaphore = asyncio.Semaphore(self.max_concurrency)

        async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
            planner_sys = (
                "You are MYRA (मायरा), the single master AI orchestrator coordinating a 2,000-agent specialist registry. "
                "Select the best agents from the candidate list and assign one crisp non-overlapping sub-task to each. "
                'Return STRICT JSON only: {"plan": [{"id": "AG-XXXX", "subtask": "..."}]}'
            )
            planner_usr = (
                f"User Goal:\n{task}\n\n"
                f"Pick up to {max_agents} agents from these candidates:\n{candidate_lines}"
            )
            plan_raw = await self._chat(client, planner_sys, planner_usr, temperature=0.1)
            plan_json = extract_json_safe(plan_raw)

            assignments: list[tuple[dict[str, Any], str]] = []
            if plan_json and isinstance(plan_json.get("plan"), list):
                seen_ids: set[str] = set()
                for item in plan_json["plan"]:
                    if not isinstance(item, dict):
                        continue
                    aid = str(item.get("id", "")).strip()
                    subtask = str(item.get("subtask", "")).strip()
                    if aid in agent_by_id and aid not in seen_ids and subtask:
                        assignments.append((agent_by_id[aid], subtask))
                        seen_ids.add(aid)
                    if len(assignments) >= max_agents:
                        break

            if not assignments:
                assignments = [
                    (a, f"Analyze and execute the '{a['specialty'].replace('_', ' ')}' aspect of the goal as {a['role']}.")
                    for a in squad
                ]

            async def run_worker(agent: dict[str, Any], subtask: str) -> dict[str, Any]:
                async with semaphore:
                    worker_prompt = f"Main Goal:\n{task}\n\nYour Assigned Sub-Task:\n{subtask}"
                    try:
                        output = await self._chat(client, agent["system_prompt"], worker_prompt, temperature=0.25)
                        return {
                            "id": agent["id"],
                            "name": agent["name"],
                            "domain": agent["domain"],
                            "specialty": agent["specialty"],
                            "role": agent["role"],
                            "subtask": subtask,
                            "status": "ok",
                            "output": output,
                        }
                    except Exception as exc:
                        return {
                            "id": agent["id"],
                            "name": agent["name"],
                            "domain": agent["domain"],
                            "specialty": agent["specialty"],
                            "role": agent["role"],
                            "subtask": subtask,
                            "status": "error",
                            "output": str(exc),
                        }

            worker_results = await asyncio.gather(*(run_worker(a, st) for a, st in assignments))
            ok_results = [w for w in worker_results if w["status"] == "ok"]
            if not ok_results:
                errors = "; ".join(f"{w['id']}: {w['output']}" for w in worker_results)
                raise RuntimeError(f"All specialist agents failed. Details: {errors}")

            worker_bundle = "\n\n".join(
                f"### {w['id']} ({w['role']} - {w['specialty']})\n{w['output']}" for w in ok_results
            )
            synth_sys = (
                "You are MYRA (मायरा), the master AI synthesizer. "
                "Merge specialist outputs into one clean, accurate, complete, contradiction-free answer "
                "in the same language as the user's goal. Do not repeat yourself or leave placeholders."
            )
            synth_usr = f"User Goal:\n{task}\n\nSpecialist Reports:\n{worker_bundle}"
            final_output = await self._chat(client, synth_sys, synth_usr, temperature=0.2)

            qa_report: dict[str, Any] = {"verdict": "SKIPPED", "issues": []}
            if run_qa:
                qa_sys = (
                    "You are a strict QA auditor for MYRA (मायरा). "
                    "Inspect the draft against the user goal for bugs, missing requirements, security leaks, or contradictions. "
                    'Return STRICT JSON only: {"verdict": "PASS" or "FAIL", "issues": ["..."], "fix_instructions": "..."}'
                )
                qa_usr = f"User Goal:\n{task}\n\nDraft Answer:\n{final_output}"
                qa_raw = await self._chat(client, qa_sys, qa_usr, temperature=0.1)
                parsed_qa = extract_json_safe(qa_raw) or {"verdict": "PASS", "issues": [], "fix_instructions": ""}
                verdict = str(parsed_qa.get("verdict", "PASS")).upper()
                issues = parsed_qa.get("issues") if isinstance(parsed_qa.get("issues"), list) else []
                fix_instructions = str(parsed_qa.get("fix_instructions", "")).strip()
                qa_report = {"verdict": verdict, "issues": issues, "fix_applied": False}

                if verdict == "FAIL" and fix_rounds > 0 and (issues or fix_instructions):
                    fix_sys = (
                        "You are MYRA's Senior Fixer. Correct every listed QA issue directly and return ONLY "
                        "the improved final answer in the same language as the user's goal."
                    )
                    fix_usr = (
                        f"User Goal:\n{task}\n\nCurrent Draft:\n{final_output}\n\n"
                        f"QA Issues:\n{json.dumps(issues, ensure_ascii=False)}\n\n"
                        f"Fix Instructions:\n{fix_instructions}"
                    )
                    final_output = await self._chat(client, fix_sys, fix_usr, temperature=0.15)
                    qa_report["fix_applied"] = True

        return {
            "mode": "live",
            "total_registry_agents": len(self.registry),
            "selected_count": len(worker_results),
            "selected_agents": [
                {k: w[k] for k in ("id", "name", "domain", "specialty", "role", "subtask", "status")}
                for w in worker_results
            ],
            "qa": qa_report,
            "final_output": final_output,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="MYRA 2,000-Agent Swarm Orchestrator")
    parser.add_argument("--task", required=True, help="Main goal for MYRA")
    parser.add_argument("--max-agents", type=int, default=5, help="Agents to run (1-10)")
    parser.add_argument("--plan-only", action="store_true", help="Select agents without API calls")
    parser.add_argument("--no-qa", action="store_true", help="Skip QA audit and fix step")
    parser.add_argument("--json-out", default="", help="Optional path to save full JSON result")
    args = parser.parse_args()

    engine = SwarmEngine()
    result = asyncio.run(
        engine.run(
            task=args.task,
            max_agents=args.max_agents,
            plan_only=args.plan_only,
            run_qa=not args.no_qa,
        )
    )

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"=== MYRA SWARM ({result['mode'].upper()}) ===")
    print(f"Registry Size: {result['total_registry_agents']} | Selected: {result['selected_count']}")
    for a in result["selected_agents"]:
        status = a.get("status", "planned")
        print(f"- {a['id']} [{a['role']}] {a['domain']}.{a['specialty']} ({status})")
    print(f"QA Verdict: {result['qa'].get('verdict')} | Fix Applied: {result['qa'].get('fix_applied', False)}")
    print("\n--- FINAL OUTPUT ---\n")
    print(result["final_output"])


if __name__ == "__main__":
    main()
