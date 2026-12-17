"""Setup doctor: verify the environment is ready before anything expensive runs.

    python scripts/check_setup.py            # offline checks only
    python scripts/check_setup.py --live     # also makes one tiny real API call

The live check costs a fraction of a cent (a handful of tokens against Haiku).
It exists because the alternative — discovering a bad key or a missing package
forty questions into an eval run — wastes both time and credit.

The key is never printed, logged, or echoed. Only its length and prefix shape are
reported, which is enough to tell a truncated paste from a working key.
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Anthropic list prices, USD per million tokens. Kept here so the cost logger and
# this script cannot disagree about what a run cost.
PRICES_USD_PER_MTOK: dict[str, dict[str, float]] = {
    "claude-haiku-4-5": {"input": 1.00, "output": 5.00, "cache_write": 1.25, "cache_read": 0.10},
    "claude-sonnet-5": {"input": 3.00, "output": 15.00, "cache_write": 3.75, "cache_read": 0.30},
    "claude-opus-5": {"input": 5.00, "output": 25.00, "cache_write": 6.25, "cache_read": 0.50},
}

OK, WARN, BAD = "  ok  ", " warn ", " FAIL "


def _report(status: str, label: str, detail: str = "") -> None:
    line = f"[{status}] {label}"
    if detail:
        line += f" — {detail}"
    print(line)


def check_python() -> bool:
    major, minor = sys.version_info[:2]
    good = (major, minor) >= (3, 11) and (major, minor) < (3, 13)
    _report(OK if good else BAD, "Python version", f"{major}.{minor} (need 3.11 or 3.12)")
    return good


def check_packages() -> bool:
    required = ["numpy", "scipy", "pandas", "h5py", "matplotlib", "anthropic", "dotenv"]
    optional = ["langgraph", "smolagents", "mcp"]
    all_good = True

    missing = [m for m in required if not _importable(m)]
    if missing:
        _report(BAD, "Required packages", f"missing: {', '.join(missing)}")
        all_good = False
    else:
        _report(OK, "Required packages", f"{len(required)} present")

    missing_opt = [m for m in optional if not _importable(m)]
    if missing_opt:
        _report(WARN, "Optional packages", f"missing: {', '.join(missing_opt)}")
    else:
        _report(OK, "Optional packages", f"{len(optional)} present")

    if not _importable("petroagent"):
        _report(BAD, "petroagent importable", 'run: pip install -e ".[dev]"')
        all_good = False
    else:
        _report(OK, "petroagent importable")

    return all_good


def _importable(name: str) -> bool:
    try:
        importlib.import_module(name)
    except ImportError:
        return False
    return True


def check_secret_hygiene() -> bool:
    """The checks that matter most for a public repo, run every time."""
    import subprocess

    all_good = True

    env_path = REPO_ROOT / ".env"
    if not env_path.exists():
        _report(BAD, ".env exists", "copy .env.example to .env and add your key")
        return False

    result = subprocess.run(
        ["git", "check-ignore", "-q", ".env"], cwd=REPO_ROOT, capture_output=True
    )
    if result.returncode == 0:
        _report(OK, ".env is gitignored")
    else:
        _report(BAD, ".env is gitignored", "DANGER: .env is visible to git. Fix before committing.")
        all_good = False

    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", ".env"],
        cwd=REPO_ROOT, capture_output=True,
    )
    if tracked.returncode == 0:
        _report(BAD, ".env not tracked", "DANGER: .env is already committed. Rotate the key now.")
        all_good = False
    else:
        _report(OK, ".env not tracked by git")

    hook = REPO_ROOT / ".git" / "hooks" / "pre-commit"
    if hook.exists():
        _report(OK, "pre-commit secret guard installed")
    else:
        _report(WARN, "pre-commit secret guard", "run: bash scripts/install_hooks.sh")

    return all_good


def check_key_shape() -> bool:
    """Inspect the key without ever revealing it."""
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env")
    key = os.environ.get("ANTHROPIC_API_KEY", "")

    if not key:
        _report(BAD, "API key present", "ANTHROPIC_API_KEY is not set in .env")
        return False
    if "xxxx" in key.lower() or key.endswith("xxxx"):
        _report(BAD, "API key present", "still the placeholder from .env.example")
        return False
    if not key.startswith("sk-ant-"):
        _report(BAD, "API key shape", "does not start with 'sk-ant-' — wrong value pasted?")
        return False
    if len(key) < 50:
        _report(BAD, "API key shape", f"only {len(key)} characters — looks truncated")
        return False

    _report(OK, "API key shape", f"sk-ant-… , {len(key)} characters")
    return True


def check_live_call(model: str) -> bool:
    """One minimal round-trip. Deliberately tiny: a few tokens, capped output."""
    import anthropic

    client = anthropic.Anthropic()
    try:
        response = client.messages.create(
            model=model,
            max_tokens=16,
            messages=[{"role": "user", "content": "Reply with the single word: ready"}],
        )
    except anthropic.AuthenticationError:
        _report(BAD, "Live API call", "key rejected — check it was pasted in full")
        return False
    except anthropic.BadRequestError as exc:
        message = str(exc)
        if "credit balance" in message.lower():
            _report(BAD, "Live API call", "out of credit — top up at console.anthropic.com")
        else:
            _report(BAD, "Live API call", message[:160])
        return False
    except anthropic.APIStatusError as exc:
        _report(BAD, "Live API call", f"HTTP {exc.status_code}: {str(exc)[:120]}")
        return False
    except anthropic.APIConnectionError:
        _report(BAD, "Live API call", "could not reach the API — check your network")
        return False

    usage = response.usage
    price = PRICES_USD_PER_MTOK.get(model)
    cost = 0.0
    if price:
        cost = (
            usage.input_tokens * price["input"] + usage.output_tokens * price["output"]
        ) / 1_000_000

    text = "".join(b.text for b in response.content if b.type == "text").strip()
    _report(OK, "Live API call", f"model replied {text!r}")
    _report(
        OK,
        "Cost of this check",
        f"{usage.input_tokens} in / {usage.output_tokens} out = ${cost:.6f}",
    )
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live", action="store_true", help="also make one tiny real API call (costs ~$0.00002)"
    )
    args = parser.parse_args()

    print("petroagent setup check")
    print("-" * 60)

    results = [
        check_python(),
        check_packages(),
        check_secret_hygiene(),
        check_key_shape(),
    ]

    if args.live:
        if results[-1]:
            model = os.environ.get("PETROAGENT_MODEL", "claude-haiku-4-5")
            results.append(check_live_call(model))
        else:
            _report(WARN, "Live API call", "skipped — key check failed")

    print("-" * 60)
    if all(results):
        print("All checks passed.")
        return 0
    print("Some checks failed. Fix the FAIL lines above before continuing.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
