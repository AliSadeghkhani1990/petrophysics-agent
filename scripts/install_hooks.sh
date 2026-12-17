#!/usr/bin/env bash
# Install repo git hooks and prove they work. Run once after cloning:
#   bash scripts/install_hooks.sh
set -uo pipefail

root="$(git rev-parse --show-toplevel)"
install -m 0755 "$root/scripts/pre-commit" "$root/.git/hooks/pre-commit"
echo "Installed pre-commit hook -> .git/hooks/pre-commit"

# ---------------------------------------------------------------------------
# Self-test. A hook nobody has watched fail is not a guarantee, it is a hope.
# Two cases, because a scanner that blocks everything is as useless as one that
# blocks nothing:
#   (a) a high-entropy key-shaped string  -> must be BLOCKED
#   (b) an obvious placeholder            -> must be ALLOWED
#
# The test key is generated at runtime rather than written literally, so this
# file does not itself contain a credential-shaped string for the hook to trip
# on. Paths stay relative: `git add` rejects MSYS absolute paths (/d/...) on
# Windows, and swallowing that error would make the test silently vacuous.
# ---------------------------------------------------------------------------
cd "$root"
status=0

_run_case() {
  local label="$1" content="$2" expect="$3"   # expect: block | allow
  local tmp=".hooktest_$$"
  printf '%s\n' "$content" > "$tmp"

  if ! git add -f -- "$tmp" >/dev/null 2>&1; then
    echo "ERROR: could not stage test file; self-test inconclusive." >&2
    rm -f "$tmp"; return 1
  fi

  local blocked=0
  .git/hooks/pre-commit >/dev/null 2>&1 || blocked=1

  git rm -q --cached --force -- "$tmp" >/dev/null 2>&1 || git reset -q -- "$tmp" >/dev/null 2>&1
  rm -f "$tmp"

  if [ "$expect" = block ] && [ "$blocked" -eq 1 ]; then
    echo "  ok   $label -> blocked"; return 0
  elif [ "$expect" = allow ] && [ "$blocked" -eq 0 ]; then
    echo "  ok   $label -> allowed"; return 0
  else
    echo "  FAIL $label -> expected to be ${expect}ed, was not" >&2; return 1
  fi
}

# High-entropy, generated here so it never appears literally in this file.
fake_key="sk-ant-api03-$(head -c 48 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' | head -c 36)"

echo "Self-testing secret guard:"
_run_case "live-looking key"  "ANTHROPIC_API_KEY=$fake_key"                        block || status=1
_run_case "obvious placeholder" "ANTHROPIC_API_KEY=sk-ant-xxxxxxxxxxxxxxxxxxxxxxxx" allow || status=1

if [ "$status" -eq 0 ]; then
  echo "Secret guard verified."
else
  echo "Secret guard is NOT behaving as intended — do not rely on it." >&2
fi
exit $status
