"""What Apple's compiler makes of the kernel: the order of group-memory reads, writes and barriers in its LLVM text."""
import re, sys
for path in sys.argv[1:]:
    print("=====", path); name = None; rows = []
    for line in open(path, encoding="utf-8", errors="replace"):
        s = line.strip()
        if s.startswith("define"):
            name = s[:140]; rows.append("## " + name); continue
        if "wg.barrier" in s and not s.startswith("declare"): rows.append("   BARRIER " + s[:150])
        elif re.match(r"^\d+:|^[\w.]+:\s*(;|$)", s): rows.append(s.split(";")[0].strip())
        elif "addrspace(3)" in s and re.search(r"\b(load|store|memcpy|memmove|cmpxchg)\b", s): rows.append("   " + s[:190])
    kept = [r for i, r in enumerate(rows) if r.startswith(("   ", "##")) or (i + 1 < len(rows) and rows[i + 1].startswith("   "))]
    pairs = sum(bool(re.search(r"(load|store) (<2 x float>|i64|\[2 x|%struct)|memcpy", r)) for r in kept)
    print("group-memory rows", sum(r.startswith("   ") for r in kept), "of them moving two values at once", pairs); print("\n".join(kept[:260]))
