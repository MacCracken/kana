"""Takes build/bench-history.log into bench-history.csv, and writes the table of docs/benchmarks-rust-v-cyrius.md.

    python3 -I -B scripts/bench_table.py . <commit> <branch>      (scripts/bench-history.sh runs it)

The Rust column is 1.1.1's last recorded run, 2026-12-14T18:54:58Z, kept in scripts/oracle/rust_benches.csv. Nothing runs Rust.
"""
import datetime
import re
import sys
from pathlib import Path

UNITS = {"ns": 1.0, "us": 1e3, "ms": 1e6}


def shown(ns):
    for unit, size in (("ms", 1e6), ("µs", 1e3)):
        if ns >= size:
            return f"{ns / size:.2f} {unit}"
    return f"{ns:.0f} ns" if ns >= 10 else f"{ns:.1f} ns"


def main(root, commit, branch):
    least = {}
    for line in Path(root, "build/bench-history.log").read_text().split("\n"):
        m = re.match(r"\s*([a-z_]+/\S+): \S+ avg \(min=([\d.]+)(ns|us|ms)", line)
        if m:
            least[m[1]] = min(least.get(m[1], 1e99), float(m[2]) * UNITS[m[3]])
    if not least:
        raise SystemExit("bench_table: no bench in the log")
    rust = dict(line.split(",") for line in Path(root, "scripts/oracle/rust_benches.csv").read_text().split())
    missing = sorted(set(rust) - set(least))
    if missing:
        raise SystemExit(f"bench_table: no twin of {', '.join(missing)}")
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    history = Path(root, "bench-history.csv")
    text = history.read_text() if history.is_file() else "timestamp,commit,branch,benchmark,estimate_ns\n"
    history.write_text(text + "".join(f"{now},{commit},{branch},{k},{v:.3f}\n" for k, v in least.items()))
    rows = [f"| `{k}` | {shown(float(rust[k]))} | {shown(least[k])} | {least[k] / float(rust[k]):.1f} |" for k in rust]
    ratios = sorted(least[k] / float(rust[k]) for k in rust)
    doc = Path(root, "docs/benchmarks-rust-v-cyrius.md")
    head, _, tail = doc.read_text().partition("<!-- table -->\n")
    _, _, tail = tail.partition("<!-- end -->\n")
    table = (f"Run {now}. The median ratio is {ratios[len(ratios) // 2]:.1f}, the least {ratios[0]:.1f} and the most {ratios[-1]:.1f}.\n\n"
             "| Bench | Rust 1.1.1 | Cyrius | Ratio |\n|---|---:|---:|---:|\n" + "\n".join(rows) + "\n")
    doc.write_text(f"{head}<!-- table -->\n{table}<!-- end -->\n{tail}")
    print(f"bench_table: {len(rows)} twins; median ratio {ratios[len(ratios) // 2]:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
