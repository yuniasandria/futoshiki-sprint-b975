import os
import sys

GEO = {}


def geometry(n):
    """Peers and units for an n x n grid, cached per size."""
    geo = GEO.get(n)
    if geo is None:
        peers = []
        for r in range(n):
            for c in range(n):
                ps = [r * n + k for k in range(n) if k != c]
                ps += [k * n + c for k in range(n) if k != r]
                peers.append(tuple(ps))
        units = []
        for r in range(n):
            units.append(tuple(r * n + k for k in range(n)))
        for c in range(n):
            units.append(tuple(k * n + c for k in range(n)))
        geo = (tuple(peers), tuple(units))
        GEO[n] = geo
    return geo


def propagate(dom, peers, units, less, greater, full, stack):
    """Queue propagation to a fixed point. Returns False on contradiction.

    Singleton cells clear their value from row/column peers; each
    inequality trims the smaller cell below the larger cell's maximum
    and the larger cell above the smaller cell's minimum. When the
    queue drains, a bitmask fold over each row/column that changed
    since its last scan finds hidden singles (a value with exactly
    one home); unchanged units cannot gain one, and a naked-pair
    scan measured slower than the search it saved.
    """
    inq = bytearray(len(dom))
    n = full.bit_length()
    dirty = bytearray(2 * n)
    for i in stack:
        inq[i] = 1
        dirty[i // n] = 1
        dirty[n + i % n] = 1
    while True:
        while stack:
            i = stack.pop()
            inq[i] = 0
            d = dom[i]
            if not d:
                return False
            if d & (d - 1) == 0:
                for p in peers[i]:
                    pd = dom[p]
                    if pd & d:
                        pd &= ~d
                        if not pd:
                            return False
                        dom[p] = pd
                        dirty[p // n] = 1
                        dirty[n + p % n] = 1
                        if not inq[p]:
                            inq[p] = 1
                            stack.append(p)
            lo = (d & -d).bit_length()  # smallest value still possible
            hi = d.bit_length()  # largest value still possible
            keep_above = full & ~((1 << lo) - 1)
            for g in less[i]:
                gd = dom[g]
                nd = gd & keep_above
                if nd != gd:
                    if not nd:
                        return False
                    dom[g] = nd
                    dirty[g // n] = 1
                    dirty[n + g % n] = 1
                    if not inq[g]:
                        inq[g] = 1
                        stack.append(g)
            keep_below = (1 << (hi - 1)) - 1
            for s in greater[i]:
                sd = dom[s]
                nd = sd & keep_below
                if nd != sd:
                    if not nd:
                        return False
                    dom[s] = nd
                    dirty[s // n] = 1
                    dirty[n + s % n] = 1
                    if not inq[s]:
                        inq[s] = 1
                        stack.append(s)
        # Queue empty: hidden singles in units changed since last scan.
        changed = False
        for u, unit in enumerate(units):
            if not dirty[u]:
                continue
            dirty[u] = 0
            once = 0
            twice = 0
            for i in unit:
                d = dom[i]
                twice |= once & d
                once |= d
            if once != full:
                return False
            hidden = once & ~twice
            while hidden:
                bit = hidden & -hidden
                hidden ^= bit
                for i in unit:
                    d = dom[i]
                    if d & bit:
                        if d != bit:
                            dom[i] = bit
                            changed = True
                            dirty[i // n] = 1
                            dirty[n + i % n] = 1
                            if not inq[i]:
                                inq[i] = 1
                                stack.append(i)
                        break
        if not changed:
            return True


def search(dom, peers, units, less, greater, full, degree, stack=None):
    """Propagate, then branch on the fewest-values cell (MRV).

    A child node inherits a fully propagated parent, so only the
    branched cell needs to enter the propagation queue.
    """
    if stack is None:
        stack = list(range(len(dom)))
    if not propagate(dom, peers, units, less, greater, full, stack):
        return None
    best = -1
    best_size = 99
    best_degree = -1
    for i, d in enumerate(dom):
        size = d.bit_count()
        if 1 < size < best_size or (
                size == best_size and degree[i] > best_degree):
            best = i
            best_size = size
            best_degree = degree[i]
            if size == 2 and degree[i] >= 20:
                break
    if best < 0:
        return dom
    d = dom[best]
    while d:
        bit = d & -d
        d ^= bit
        child = dom[:]
        child[best] = bit
        solved = search(child, peers, units, less, greater, full, degree,
                        [best])
        if solved is not None:
            return solved
    return None


def solve_one(n, grid, pairs):
    peers, units = geometry(n)
    cells = n * n
    full = (1 << n) - 1
    less = [[] for _ in range(cells)]     # less[i]: cells greater than i
    greater = [[] for _ in range(cells)]  # greater[i]: cells smaller than i
    indegree = [0] * cells
    for a, b in pairs:
        less[a].append(b)
        greater[b].append(a)
        indegree[b] += 1
    # Longest inequality chain below/above each cell bounds its value:
    # a cell with a chain of k smaller cells under it holds at least
    # k + 1, and symmetrically at most n - k from above.
    below = [0] * cells
    order = []
    ready = [i for i in range(cells) if indegree[i] == 0]
    while ready:
        i = ready.pop()
        order.append(i)
        for g in less[i]:
            if below[i] + 1 > below[g]:
                below[g] = below[i] + 1
            indegree[g] -= 1
            if indegree[g] == 0:
                ready.append(g)
    above = [0] * cells
    for i in reversed(order):
        for s in greater[i]:
            if above[i] + 1 > above[s]:
                above[s] = above[i] + 1
    dom = []
    for i, v in enumerate(grid):
        if v:
            dom.append(1 << (v - 1))
        else:
            lo = below[i]
            hi = n - above[i]
            dom.append(((1 << (hi - lo)) - 1) << lo)
    degree = [len(peers[i]) + len(less[i]) + len(greater[i])
              for i in range(cells)]
    solved = search(dom, peers, units, less, greater, full, degree)
    return [d.bit_length() for d in solved]


def run(data):
    nums = list(map(int, data.split()))
    pos = 0
    total = nums[pos]
    pos += 1
    lines = []
    for _ in range(total):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        cells = n * n
        grid = nums[pos:pos + cells]
        pos += cells
        pairs = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            pairs.append((r1 * n + c1, r2 * n + c2))
        solved = solve_one(n, grid, pairs)
        for r in range(n):
            lines.append(" ".join(map(str, solved[r * n:(r + 1) * n])))
    return "\n".join(lines) + "\n"


def main():
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    if names:
        name = names[0]
        with open("/input/" + name, "rb") as fh:
            data = fh.read()
        out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
        try:
            out = open("/output/" + out_name, "w")
        except OSError:
            os.makedirs("/output", exist_ok=True)
            out = open("/output/" + out_name, "w")
        with out:
            out.write(run(data))
    else:
        sys.stdout.write(run(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
