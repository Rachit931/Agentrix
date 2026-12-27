import os
import sys
import json
import platform
import subprocess
import shutil

from dotenv import load_dotenv 
from openai import OpenAI

load_dotenv()
# ==========================================
# 1. CONFIGURATION
# ==========================================

API_KEY = os.getenv("API_KEY")
MODEL = "deepseek-v4.1-flash-1017"

DEFAULT_TIMEOUT = 120
MAX_TIMEOUT = 600
MAX_OUTPUT_CHARS = 12000
MAX_TOOL_CALLS = 30


# ==========================================
# 2. SYSTEM PROMPT
# ==========================================

system_prompt = f"""
You are a local AI coding assistant with terminal access.

Operating system: {platform.system()}
Current directory: {os.getcwd()}

Use the run_terminal tool to:
- Create, read and modify files.
- Create and navigate directories.
- Execute programs and install dependencies.
- Inspect and debug code.

Use commands compatible with the current operating system.
Use workdir when a different working directory is needed.
Choose an appropriate timeout for longer operations.
Verify important operations before reporting success.
Never claim an operation succeeded if it failed.
"""


# ==========================================
# 3. TERMINAL TOOL DEFINITION
# ==========================================

terminal_schema = {
    "name": "run_terminal",
    "description": "Execute shell commands on the user's operating system.",
    "parameters": {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "The terminal command to execute."
            },
            "workdir": {
                "type": "string",
                "description": "Working directory for execution."
            },
            "timeout": {
                "type": "integer",
                "description": "Maximum execution time in seconds."
            }
        },
        "required": ["command"],
        "additionalProperties": False
    }
}

tools = [
    {
        "type": "function",
        "function": terminal_schema
    }
]


# ==========================================
# 4. TERMINAL IMPLEMENTATION
# ==========================================

def run_terminal(command, workdir=None, timeout=None):

    system = platform.system()

    # Select the appropriate shell

    if system == "Linux":
        shell = shutil.which("bash")
        args = [shell, "-c", command] if shell else None

    elif system == "Windows":
        shell = shutil.which("pwsh") or shutil.which("powershell")
        args = [
            shell, "-NoLogo", "-NoProfile",
            "-NonInteractive", "-Command", command
        ] if shell else None

    elif system == "Darwin":
        shell = shutil.which("zsh")
        args = [shell, "-f", "-c", command] if shell else None

    else:
        return {"error": f"Unsupported operating system: {system}"}

    if not shell:
        return {"error": "Required shell not found."}

    # Validate working directory

    if workdir is not None:
        workdir = os.path.abspath(
            os.path.expandvars(os.path.expanduser(workdir))
        )

        if not os.path.isdir(workdir):
            return {"error": f"Directory does not exist: {workdir}"}

    # Set timeout

    if timeout is None:
        timeout = DEFAULT_TIMEOUT

    if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout < 1:
        return {"error": "Timeout must be a positive integer."}

    timeout = min(timeout, MAX_TIMEOUT)

    # Request approval

    print(f"\nCommand: {command}")
    print(f"Working directory: {workdir or os.getcwd()}")
    print(f"Timeout: {timeout}s")

    approval = input("\nExecute? [y/N]: ").strip().lower()

    if approval not in ("y", "yes"):
        return {"error": "Execution rejected by user."}

    # Execute command

    try:
        result = subprocess.run(
            args,
            cwd=workdir,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout
        )

        stdout = result.stdout
        stderr = result.stderr

        return {
            "stdout": stdout[:MAX_OUTPUT_CHARS],
            "stderr": stderr[:MAX_OUTPUT_CHARS],
            "exit_code": result.returncode,
            "output_truncated": (
                len(stdout) > MAX_OUTPUT_CHARS
                or len(stderr) > MAX_OUTPUT_CHARS
            )
        }

    except subprocess.TimeoutExpired as e:

        stdout = e.stdout or ""
        stderr = e.stderr or ""

        if isinstance(stdout, bytes):
            stdout = stdout.decode(errors="replace")

        if isinstance(stderr, bytes):
            stderr = stderr.decode(errors="replace")

        return {
            "error": f"Command timed out after {timeout} seconds.",
            "stdout": stdout[:MAX_OUTPUT_CHARS],
            "stderr": stderr[:MAX_OUTPUT_CHARS]
        }

    except Exception as e:
        return {"error": str(e)}


# ==========================================
# 5. TOOL EXECUTION
# ==========================================

def execute_tool(tool_name, arguments):

    if tool_name != "run_terminal":
        return {"error": f"Unknown tool: {tool_name}"}

    try:
        args = json.loads(arguments)

        if not isinstance(args, dict):
            return {"error": "Invalid arguments."}

        if not set(args).issubset({"command", "workdir", "timeout"}):
            return {"error": "Unexpected arguments."}

        command = args.get("command")
        workdir = args.get("workdir")
        timeout = args.get("timeout")

        if not isinstance(command, str) or not command.strip():
            return {"error": "A valid command is required."}

        if workdir is not None and not isinstance(workdir, str):
            return {"error": "workdir must be a string."}

        if timeout is not None and (
            isinstance(timeout, bool) or not isinstance(timeout, int)
        ):
            return {"error": "timeout must be an integer."}

        return run_terminal(command, workdir, timeout)

    except json.JSONDecodeError:
        return {"error": "Invalid JSON arguments."}

    except Exception as e:
        return {"error": str(e)}


# ==========================================
# 6. TOOL-CALLING LOOP
# ==========================================

def chat(prompt, client):

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt}
    ]

    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=tools,
        tool_choice="auto"
    )

    total_calls = 0

    while response.choices[0].message.tool_calls:

        message = response.choices[0].message

        messages.append(message.model_dump(exclude_none=True))

        for call in message.tool_calls:

            total_calls += 1

            if total_calls > MAX_TOOL_CALLS:
                result = {"error": "Maximum tool-call limit reached."}

            else:
                print(f"\nTool call: {call.function.name}")

                result = execute_tool(
                    call.function.name,
                    call.function.arguments
                )

            print("Result:", json.dumps(result, ensure_ascii=False))

            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(result, ensure_ascii=False)
            })

        # Do not allow additional tools after reaching the limit

        if total_calls >= MAX_TOOL_CALLS:

            response = client.chat.completions.create(
                model=MODEL,
                messages=messages
            )
            break

        # Send execution results back to the LLM

        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            tool_choice="auto"
        )

    return response.choices[0].message.content or ""


# ==========================================
# 7. MAIN
# ==========================================

def main():

    if not API_KEY:
        sys.exit("Set the OC_API_KEY environment variable.")

    if len(sys.argv) < 2:
        sys.exit('Usage: uv run tooling.py "Your prompt"')

    client = OpenAI(
        api_key=API_KEY,
        base_url="https://api.prod.adaptionlabs.ai/api/v1"
    )

    prompt = " ".join(sys.argv[1:])

    try:
        reply = chat(prompt, client)

        print("\n" + "=" * 50)
        print("AI RESPONSE")
        print("=" * 50)
        print(reply)

    except KeyboardInterrupt:
        print("\nAgent interrupted.")

    except Exception as e:
        print(f"\nAgent error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
