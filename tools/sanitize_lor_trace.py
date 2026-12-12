"""Redact a Lor session export (`lor session inspect` JSONL) for publication.

Keeps the original format: one JSON event per line, same keys, same order, same
number of lines. Only string values are rewritten, and only these substrings:

  * secret-shaped tokens (HF, GitHub, OpenAI-style, AWS, private-key headers) -> [REDACTED_SECRET]
  * any literal passed via --secret-env (read from the environment, never printed) -> [REDACTED_SECRET]
  * e-mail addresses -> [REDACTED_EMAIL]  (Python decorators like @pytest.mark are not e-mails)
  * the local account name in paths and prompts (--user) -> "user"

Writes a JSON report with per-file counts. The input files are not modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

SECRET_RES = [
    re.compile(r"hf_[A-Za-z0-9]{30,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
]
EMAIL_RE = re.compile(r"(?<![\w.@])[A-Za-z0-9._%+-]+(?:@|%40)(?!pytest\b)[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")


class Redactor:
    def __init__(self, user: str, literals: list[str]):
        self.user_re = re.compile(re.escape(user))
        self.literals = [s for s in literals if s]
        self.counts = {"secret_pattern": 0, "secret_literal": 0, "email": 0, "user": 0}

    def text(self, s: str) -> str:
        for lit in self.literals:
            if lit in s:
                self.counts["secret_literal"] += s.count(lit)
                s = s.replace(lit, "[REDACTED_SECRET]")
        for rx in SECRET_RES:
            s, k = rx.subn("[REDACTED_SECRET]", s)
            self.counts["secret_pattern"] += k
        s, k = EMAIL_RE.subn("[REDACTED_EMAIL]", s)
        self.counts["email"] += k
        s, k = self.user_re.subn("user", s)
        self.counts["user"] += k
        return s

    def walk(self, o):
        if isinstance(o, str):
            return self.text(o)
        if isinstance(o, list):
            return [self.walk(v) for v in o]
        if isinstance(o, dict):
            return {k: self.walk(v) for k, v in o.items()}
        return o


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", type=Path, nargs="+")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--user", required=True, help="local account name to replace with 'user'")
    ap.add_argument("--secret-env", nargs="*", default=[],
                    help="names of environment variables whose values must not appear")
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args(argv)
    literals = [os.environ.get(n, "") for n in a.secret_env]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    report = {"rules": ["secret patterns", "secret literals from env", "e-mail addresses", f"account name -> user"],
              "files": {}}
    for f in a.inputs:
        r = Redactor(a.user, literals)
        out = a.out_dir / f.name
        n_in = 0
        with open(f) as src, open(out, "w") as dst:
            for line in src:
                if not line.strip():
                    continue
                n_in += 1
                dst.write(json.dumps(r.walk(json.loads(line)), ensure_ascii=False) + "\n")
        report["files"][f.name] = {
            "events": n_in,
            "input_sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
            "output_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
            "redactions": r.counts,
        }
    a.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v["redactions"] | {"events": v["events"]} for k, v in report["files"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
