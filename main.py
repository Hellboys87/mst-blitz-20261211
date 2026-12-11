"""Minimum spanning tree total weight (Kruskal), tuned for speed.

Reads the only file in /input/<id>.in, writes the answer to
/output/<id>.out. Vertices are 0-based; weights are < 2**62 and the
answer may exceed 2**63 (Python ints are exact). Prints -1 when the
graph is disconnected; a single vertex answers 0.

Design (benchmarked against tuple-sort and plain packed-int sort):
  * Parse with map(int, data.split()) streamed through zip(it, it, it),
    so no intermediate list of all numbers is built.
  * Edges with weight < 256 go into per-weight buckets (counting sort):
    repeated tiny weights (e.g. 1..3) and zero-weight edges then need
    no comparison sort at all. They store just (u << 16) | v.
  * Larger edges are packed into one int (w << 32) | (u << 16) | v
    (n <= 50000 < 2**16) and dropped into 1024 buckets keyed by the
    top bits of w (w >> 52). Bucket order is weight order, so each
    bucket is sorted lazily only when reached; a dense graph whose
    tree is completed from the lightest buckets never sorts the rest,
    and a full scan sorts many small lists instead of one huge list.
  * Union-find is inlined in both scan loops (path halving + union by
    size), loops are skipped, and the scan stops after n - 1 unions.
  * main() disables the cyclic GC: this is a one-shot process that
    allocates hundreds of thousands of short-lived ints/bytes/lists
    and exits, so gen-0 collections only scan objects that refcounting
    is about to free anyway (measured ~2-3% on practice + synthetics;
    importing gc costs <0.1 ms). It also picks the input file
    deterministically (first *.in in sorted order, in case /input
    ever holds more than the one promised file) and avoids stat calls
    on the happy path: no isdir check before listdir, and /output is
    created only if opening the answer file actually fails.
"""

import gc
import os
import sys


def solve(data):
    it = map(int, data.split())
    try:
        n = next(it)
        m = next(it)
    except StopIteration:
        return -1  # empty/truncated header; not in spec, don't crash
    if n == 1:
        return 0
    if m < n - 1:
        return -1

    small = [[] for _ in range(256)]   # weight -> [(u << 16) | v]
    top = [[] for _ in range(1025)]    # w >> 52 -> [packed edge]
    for u, v, w in zip(it, it, it):
        if w < 256:
            small[w].append((u << 16) | v)
        else:
            top[w >> 52].append((w << 32) | (u << 16) | v)

    parent = list(range(n))
    size = [1] * n
    total = 0
    need = n - 1

    # Small-weight buckets first: every weight here is < 256, hence
    # smaller than any weight in the top buckets.
    for w, bucket in enumerate(small):
        for e in bucket:
            u = e >> 16
            v = e & 65535
            if u == v:
                continue
            ru = u
            while parent[ru] != ru:
                parent[ru] = parent[parent[ru]]
                ru = parent[ru]
            rv = v
            while parent[rv] != rv:
                parent[rv] = parent[parent[rv]]
                rv = parent[rv]
            if ru != rv:
                if size[ru] < size[rv]:
                    ru, rv = rv, ru
                parent[rv] = ru
                size[ru] += size[rv]
                total += w
                need -= 1
                if not need:
                    return total

    for bucket in top:
        if not bucket:
            continue
        bucket.sort()
        for e in bucket:
            u = (e >> 16) & 65535
            v = e & 65535
            if u == v:
                continue
            ru = u
            while parent[ru] != ru:
                parent[ru] = parent[parent[ru]]
                ru = parent[ru]
            rv = v
            while parent[rv] != rv:
                parent[rv] = parent[parent[rv]]
                rv = parent[rv]
            if ru != rv:
                if size[ru] < size[rv]:
                    ru, rv = rv, ru
                parent[rv] = ru
                size[ru] += size[rv]
                total += e >> 32
                need -= 1
                if not need:
                    return total

    return -1


def main():
    gc.disable()
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    if names:
        # Deterministic choice; the spec promises a sole <id>.in, but
        # listdir order is arbitrary if anything else ever lands here.
        ins = sorted(name for name in names if name.endswith(".in"))
        name = ins[0] if ins else sorted(names)[0]
        in_path = "/input/" + name
        out_path = "/output/" + (name[:-3] + ".out" if name.endswith(".in")
                                  else name + ".out")
    else:
        # Local-test fallback only; the grader always provides /input.
        in_path, out_path = sys.argv[1], sys.argv[2]
    with open(in_path, "rb") as f:
        answer = solve(f.read())
    try:
        out = open(out_path, "w")
    except FileNotFoundError:
        os.makedirs("/output", exist_ok=True)
        out = open(out_path, "w")
    with out:
        out.write(str(answer) + "\n")


if __name__ == "__main__":
    main()
