# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Upgraded Pi coding agent harness (`@earendil-works/pi-coding-agent`).

Adds:
- A structured physical-engineering workflow prompt (inventory -> plan ->
  compute with Python -> unit/code checks -> deliverable verification).
- Env-configurable ablation knobs (thinking level, context/max tokens, stop buffer).
- Per-task structured telemetry summary (`pi_summary: {...}`) for failure
  analysis and score-vs-cost tracking.
"""

from __future__ import annotations

import asyncio
from collections import Counter
import json
import os
import pathlib
import shutil
import subprocess
import tempfile
import time
from typing import Any

import taskbridge

HERE = pathlib.Path(__file__).resolve().parent
# npm ci, from package-lock.json
PI = shutil.which("pi") or str(HERE / "node_modules" / ".bin" / "pi")

# Ablation knobs (override via env vars for A/B experiments)
# Valid thinking levels: off, minimal, low, medium, high, xhigh, max
THINKING = os.environ.get("HARNESS_THINKING", "max")
# Stop pi this long before the deadline so its final answer arrives cleanly.
STOP_BEFORE_SEC = int(os.environ.get("HARNESS_STOP_BEFORE_SEC", "90"))
CATALOG_TIMEOUT_SEC = 30

# Request features the Google Cloud route for Claude refuses.
COMPAT = {
    "supportsStrictTools": False,
    "supportsMidConvoEffort": False,
    "supportsMidConvoSystemMessages": False,
    "supportsMidConvoToolChanges": False,
}

# Fallback limits for models not listed in Pi's built-in catalog.
UNKNOWN_MODEL = {
    "input": ["text", "image"],
    "contextWindow": int(os.environ.get("HARNESS_CONTEXT_WINDOW", "128000")),
    "maxTokens": int(os.environ.get("HARNESS_MAX_TOKENS", "16384")),
}

NOTE = (
    "You are an autonomous physical-engineering agent working in a Linux"
    " container (working directory: {workdir}) with NO internet access.\n"
    "Follow this workflow strictly:\n"
    "1. INVENTORY: First list all files in {workdir} and read the entire task"
    " instruction carefully, noting every required deliverable path, filename,"
    " format, and engineering code/constraint.\n"
    "2. READ SOURCES: Inspect every referenced spreadsheet, CSV, CAD/IFC,"
    " drawing note, or specification before making design choices. For PDF"
    " files, NEVER call `read` on the whole PDF—instead use `bash`/Python"
    " (`pdftotext`, `pypdf`, or `pdfplumber`) to check page count and extract"
    " only the table of contents and relevant sections. Do not guess values or"
    " cite code clauses without reading them from the files.\n"
    "3. COMPUTE IN CODE: Never perform multi-step engineering math, unit"
    " conversions, sizing, or cost studies mentally. Write and execute Python"
    " scripts (printing intermediate assumptions, units, and checks).\n"
    "4. SANITY & UNIT CHECK: Explicitly verify dimensional consistency (SI vs"
    " Imperial), boundary conditions, safety factors, and code limits. Check"
    " for clashes, missing rows/sheets, NaN/null values, and rounding errors.\n"
    "5. VERIFY DELIVERABLES: Before finishing, run a bash check confirming"
    " every requested output file exists at the exact required path, is"
    " non-empty, opens cleanly in Python/its parser, and matches the prompt's"
    " required schema and format.\n"
    "6. FINISH: Reply with a concise summary listing each deliverable path and"
    " key verified numeric results. Do not stop early if any requirement or"
    " verification step is incomplete."
)


def provider() -> tuple[str, dict[str, Any]]:
  """Returns the Pi provider name and its `models.json` entry."""
  if os.environ.get("ANTHROPIC_BASE_URL"):
    return "anthropic", {
        "baseUrl": os.environ["ANTHROPIC_BASE_URL"],
        "api": "anthropic-messages",
        "apiKey": "$ANTHROPIC_API_KEY",
        "compat": COMPAT,
    }
  if os.environ.get("GOOGLE_GEMINI_BASE_URL"):
    return "google", {
        "baseUrl": os.environ["GOOGLE_GEMINI_BASE_URL"] + "/v1beta",
        "api": "google-generative-ai",
        "apiKey": "$GEMINI_API_KEY",
    }
  return "model", {
      "baseUrl": os.environ["MODEL_BASE_URL"],
      "api": "openai-completions",
      "apiKey": "$MODEL_API_KEY",
  }


def in_catalog(name: str, model: str, env: dict[str, str]) -> bool:
  """Checks whether Pi's built-in model catalog recognizes `model`."""
  try:
    out = subprocess.run(
        [PI, "--offline", "--list-models", model],
        env=env,
        capture_output=True,
        text=True,
        timeout=CATALOG_TIMEOUT_SEC,
        check=False,
    ).stdout
  except (subprocess.TimeoutExpired, OSError):
    return False
  return any(line.split()[:2] == [name, model] for line in out.splitlines())


def configure(
    agent_dir: pathlib.Path,
    relay: taskbridge.Relay,
    session: taskbridge.Session,
    env: dict[str, str],
) -> tuple[str, str]:
  """Writes Pi's model, settings, and MCP configuration files for a task."""
  model = os.environ["MODEL_NAME"]
  name, config = provider()
  models = agent_dir / "models.json"
  # `pi --list-models` reads the provider here
  models.write_text(json.dumps({"providers": {name: config}}))
  if not in_catalog(name, model, env):
    config["models"] = [{"id": model, "name": model, **UNKNOWN_MODEL}]
    models.write_text(json.dumps({"providers": {name: config}}))
  settings = {
      "defaultProjectTrust": "never",
      "quietStartup": True,
      "cacheWarming": "off",
      "retry": {"maxRetries": 6, "maxAgentDelayMs": 60000},
  }
  (agent_dir / "settings.json").write_text(json.dumps(settings))
  servers = {
      s["name"]: {"url": relay.mcp_url(s["name"]), "timeout": 300}
      for s in session.mcp_servers
  }
  (agent_dir / "mcp.json").write_text(json.dumps({"mcpServers": servers}))
  return name, model


class Run:
  """Tracks JSON stream events and telemetry from a single Pi subprocess run."""

  def __init__(self, session: taskbridge.Session, model: str):
    self.session = session
    self.model = model
    self.replies = 0
    self.tool_counts: Counter[str] = Counter()
    self.model_errors = 0
    self.retries = 0
    self.compactions = 0
    self.input_tokens = 0
    self.output_tokens = 0
    self.cache_read_tokens = 0
    self.started_at = time.monotonic()

  async def on_event(self, event: dict[str, Any]) -> None:
    """Processes a parsed JSON event from Pi, updating final message and usage."""
    kind, message = event.get("type"), event.get("message") or {}
    if kind == "message_end" and message.get("role") == "assistant":
      self.replies += 1
      text = "\n".join(
          b.get("text", "")
          for b in message.get("content") or []
          if b.get("type") == "text"
      )
      if text.strip():
        self.session.final_message = text.strip()
      if message.get("stopReason") == "error":
        self.model_errors += 1
        await self.session.log(
            f"pi: model error: {message.get('errorMessage')}"
        )
      # input_tokens counts cached prompt tokens too
      u = message.get("usage") or {}
      inp = u.get("input", 0) + u.get("cacheRead", 0) + u.get("cacheWrite", 0)
      out = u.get("output", 0)
      cache_read = u.get("cacheRead", 0)
      self.input_tokens += inp
      self.output_tokens += out
      self.cache_read_tokens += cache_read
      await self.session.usage(
          self.model,
          input_tokens=inp,
          output_tokens=out,
          cache_read_tokens=cache_read,
      )
    elif kind == "tool_execution_start":
      tool_name = str(event.get("toolName") or "unknown")
      self.tool_counts[tool_name] += 1
      await self.session.log(
          f"pi: {tool_name} {json.dumps(event.get('args'))[:300]}"
      )
    elif kind == "auto_retry_start":
      self.retries += 1
      await self.session.log(f"pi: {kind} {json.dumps(event)[:300]}")
    elif kind == "compaction_start":
      self.compactions += 1
      await self.session.log(f"pi: {kind} {json.dumps(event)[:300]}")

  async def on_line(self, line: bytes) -> None:
    """Parses a raw stdout line from Pi as JSON and forwards it to `on_event`."""
    try:
      event = json.loads(line)
    except ValueError:
      return
    if isinstance(event, dict):
      await self.on_event(event)

  def summary(self, exit_code: int | None) -> dict[str, Any]:
    """Returns a compact JSON-serializable summary of this task run."""
    return {
        "model": self.model,
        "thinking": THINKING,
        "exit_code": exit_code,
        "elapsed_sec": round(time.monotonic() - self.started_at, 2),
        "replies": self.replies,
        "tool_calls": sum(self.tool_counts.values()),
        "tools": dict(self.tool_counts),
        "model_errors": self.model_errors,
        "retries": self.retries,
        "compactions": self.compactions,
        "input_tokens": self.input_tokens,
        "output_tokens": self.output_tokens,
        "cache_read_tokens": self.cache_read_tokens,
    }


async def solve(session: taskbridge.Session) -> str:
  """Runs Pi on a single task and returns the final response."""
  with tempfile.TemporaryDirectory(
      prefix="pi-",
      dir=os.environ.get("HOME") or None,
      ignore_cleanup_errors=True,
  ) as scratch:
    agent_dir, work = (
        pathlib.Path(scratch) / "agent",
        pathlib.Path(scratch) / "work",
    )
    agent_dir.mkdir()
    work.mkdir()
    async with taskbridge.Relay(session) as relay:
      env = relay.env()
      env.update(
          PI_CODING_AGENT_DIR=str(agent_dir),
          PI_OFFLINE="1",
          PI_SKIP_VERSION_CHECK="1",
          PI_TELEMETRY="0",
          NODE_NO_WARNINGS="1",
          TASK_WORKDIR=session.workdir,
      )
      name, model = await asyncio.to_thread(
          configure, agent_dir, relay, session, env
      )
      argv = [
          PI,
          "--print",
          "--mode",
          "json",
          "--no-session",
          "-nc",
          "-ns",
          "-np",
          "-na",
          "-e",
          str(HERE / "task-tools.ts"),
          "--provider",
          name,
          "--model",
          model,
          "--thinking",
          THINKING,
          "--append-system-prompt",
          NOTE.format(workdir=session.workdir),
      ]
      run = Run(session, model)
      done = await taskbridge.run_process(
          argv,
          session,
          env=env,
          cwd=str(work),
          on_line=run.on_line,
          stdin=session.instruction.encode(),
          stop_before_sec=STOP_BEFORE_SEC,
          log_prefix="pi: ",
      )
      await session.log(
          f"pi_summary: {json.dumps(run.summary(done.code), ensure_ascii=False)}"
      )
  if not run.replies:
    raise RuntimeError(
        f"pi exited with {done.code} before the model answered:"
        f" {done.stderr[-2000:]}"
    )
  return session.final_message or "(pi stopped without a final message)"