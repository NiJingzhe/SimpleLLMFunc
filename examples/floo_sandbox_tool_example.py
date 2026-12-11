"""
Floo Sandbox code execution example

This example shows how to expose a Floo sandbox as a SimpleLLMFunc tool, so
an agent can run Python code in an isolated remote sandbox instead of the
local process. Compare ``pyrepl_example.py``: PyRepl keeps a persistent
local subprocess, while a Floo sandbox runs each command in a micro-VM whose
files, environment, and id survive between commands.

Key points:
- Isolation: model-written code never runs on your machine
- Persistence: files written in one call are still there in the next
- Same tool shape: a plain ``@tool`` function passed via ``toolkit=``

Requirements:
    pip install floo-sandbox
    export FLOO_API_KEY=<your Floo API key>   # https://getfloo.com
    # For a personal (non-org) key, also set FLOO_ORG_ID.

Usage:
    python floo_sandbox_tool_example.py
    # The LLM demo additionally needs examples/provider.json (see
    # provider_template.json); without it, only the direct tool demo runs.
"""

import asyncio
import os

from SimpleLLMFunc import llm_chat, tool
from SimpleLLMFunc.hooks import is_event_yield
from SimpleLLMFunc.interface.openai_compatible import OpenAICompatible


def load_llm():
    """Load the LLM interface, or return None if provider.json is absent."""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    provider_json_path = os.path.join(current_dir, "provider.json")

    try:
        return OpenAICompatible.load_from_json_file(provider_json_path)["openrouter"][
            "minimax/minimax-m2.5"
        ]
    except Exception:
        return None


class FlooSandboxTool:
    """One lazily created Floo sandbox, reused across tool calls.

    Reusing the sandbox is what gives the agent a persistent workspace:
    files and installed packages carry over between executions, like
    PyRepl's persistent variables, but nothing runs locally.
    """

    def __init__(self, app_name: str = "simplellmfunc-example", timeout: int = 600):
        self.app_name = app_name
        self.timeout = timeout
        self._sandbox = None

    def _get_sandbox(self):
        if self._sandbox is None:
            import floo_sandbox as modal

            app = modal.App.lookup(self.app_name, create_if_missing=True)
            self._sandbox = modal.Sandbox.create(
                app=app,
                image=modal.Image.debian_slim(),
                timeout=self.timeout,
            )
        return self._sandbox

    def _execute(self, code: str) -> dict:
        sandbox = self._get_sandbox()
        process = sandbox.exec("python3", "-c", code)
        stdout = process.stdout.read()
        stderr = process.stderr.read()
        return {
            "stdout": stdout,
            "stderr": stderr,
            "returncode": process.wait(),
        }

    def terminate(self) -> None:
        if self._sandbox is not None:
            self._sandbox.terminate()
            self._sandbox = None


sandbox_tool = FlooSandboxTool()


@tool(
    name="execute_code_in_floo_sandbox",
    description=(
        "Execute Python code in an isolated Floo sandbox and return its "
        "stdout, stderr, and exit code. Files persist between calls."
    ),
)
async def execute_code_in_floo_sandbox(code: str) -> dict:
    """
    Execute Python code in a Floo sandbox.

    Args:
        code: Python source to run with ``python3 -c`` in the sandbox.

    Returns:
        Dict with ``stdout``, ``stderr``, and ``returncode``.
    """
    # The floo-sandbox SDK is synchronous; keep the event loop free.
    return await asyncio.to_thread(sandbox_tool._execute, code)


async def demo_basic_execution():
    """Run code in the sandbox directly, without an LLM."""
    print("=" * 70)
    print("Example 1: Basic execution in a Floo sandbox")
    print("=" * 70)

    result = await execute_code_in_floo_sandbox.func(
        code="""
x = 10
y = 20
print(f"{x} + {y} = {x + y}")
"""
    )
    print(f"  stdout: {result['stdout']!r}")
    print(f"  stderr: {result['stderr']!r}")
    print(f"  returncode: {result['returncode']}")

    print("\n[Second call] Files persist in the same sandbox")
    await execute_code_in_floo_sandbox.func(
        code="open('/tmp/data.txt', 'w').write('hello from Floo')"
    )
    result = await execute_code_in_floo_sandbox.func(
        code="print(open('/tmp/data.txt').read())"
    )
    print(f"  stdout: {result['stdout']!r}")


async def demo_llm_integration():
    """Give the sandbox tool to an LLM agent."""
    print("\n" + "=" * 70)
    print("Example 2: LLM agent with a Floo sandbox tool")
    print("=" * 70)

    llm = load_llm()
    if not llm:
        print("Configure examples/provider.json to run the LLM demo")
        return

    @llm_chat(
        llm_interface=llm,
        toolkit=[execute_code_in_floo_sandbox],
    )
    async def data_assistant(message: str, history=None):
        """
        You are a Python data analysis assistant.
        Use the execute_code_in_floo_sandbox tool to run code for every
        calculation instead of doing arithmetic yourself, and print()
        the results so you can see them.
        """

    async for output in data_assistant(
        message=(
            "Create a list of the first 20 Fibonacci numbers in the sandbox, "
            "then tell me their sum and mean."
        )
    ):
        if not is_event_yield(output):
            print(output.response)


async def main():
    if not os.environ.get("FLOO_API_KEY"):
        print("Set FLOO_API_KEY to a Floo API key first (https://getfloo.com)")
        return

    try:
        await demo_basic_execution()
        await demo_llm_integration()
    finally:
        sandbox_tool.terminate()


if __name__ == "__main__":
    asyncio.run(main())
