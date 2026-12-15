"""Exact minimum vertex cover size for a batch of undirected graphs.

Strategy
--------
For each graph, split it into connected components.  Inside one component
the minimum vertex cover size equals

    (number of vertices) - (size of a maximum independent set)

and a maximum independent set of a graph is a maximum clique of its
complement graph.  The maximum clique is found with a Tomita-style MCS
branch-and-bound: candidates are kept as a Python int used as a bitset,
greedy colouring of the candidate set gives an upper bound on how much
the current clique can still grow, and branches that cannot beat the
best clique found so far are pruned.

Only the Python standard library is used.
"""

import os
import sys


def max_clique_size(comp_adj, k):
    """Size of a maximum clique.

    comp_adj[i] is a bitmask (over the k local vertices) of the neighbours
    of vertex i in the graph whose clique we want (the complement of the
    original component).  comp_adj has no self loops.
    """
    if k == 0:
        return 0

    # --- greedy initial clique (lower bound) -------------------------------
    # Visit vertices in decreasing degree order and keep a vertex whenever
    # it is adjacent to everything already kept.
    order = sorted(range(k), key=lambda v: -comp_adj[v].bit_count())
    greedy = 0
    greedy_mask = 0
    cand = (1 << k) - 1
    for v in order:
        bit = 1 << v
        if cand & bit:
            greedy += 1
            greedy_mask |= bit
            cand &= comp_adj[v]
    best = greedy

    # A clique can never exceed k; stop early in that case.
    if best == k:
        return best

    sys.setrecursionlimit(10000)

    def colour_sort(p):
        """Greedily colour candidate bitmask p.

        Returns (order, colours): order lists the vertices of p in the
        order they were coloured and colours[i] is the colour number of
        order[i]; colours is non-decreasing along the list, so the last
        entries carry the largest colour numbers (= weakest bound slack).
        """
        order = []
        colours = []
        uncoloured = p
        colour = 0
        while uncoloured:
            colour += 1
            available = uncoloured
            while available:
                low = available & -available
                v = low.bit_length() - 1
                order.append(v)
                colours.append(colour)
                uncoloured &= ~low
                available &= ~low
                # Vertices adjacent to v cannot share v's colour.
                available &= ~comp_adj[v]
        return order, colours

    def expand(p, depth):
        nonlocal best
        if not p:
            if depth > best:
                best = depth
            return
        order, colours = colour_sort(p)
        # Try vertices from the largest colour number downwards; once the
        # colour bound cannot beat `best`, no earlier vertex can either.
        for i in range(len(order) - 1, -1, -1):
            if depth + colours[i] <= best:
                return
            v = order[i]
            bit = 1 << v
            expand(p & comp_adj[v], depth + 1)
            p &= ~bit
            if not p:
                return

    expand((1 << k) - 1, 0)
    return best


def component_cover(adj, comp_vertices):
    """Minimum vertex cover size of one connected component.

    adj is the global adjacency bitmask list of the original graph and
    comp_vertices are the component's vertex indices.
    """
    k = len(comp_vertices)
    if k == 1:
        # A single vertex with no self loop has no edge to cover.
        return 0
    # A component with exactly one edge (two vertices, one edge).
    # (The general path below handles it too, but this is free.)
    # Build the complement adjacency over local indices.
    local_index = {v: i for i, v in enumerate(comp_vertices)}
    full = (1 << k) - 1
    comp_adj = [0] * k
    edge_count = 0
    for i, v in enumerate(comp_vertices):
        neighbours = adj[v]
        local_mask = 0
        m = neighbours
        while m:
            low = m & -m
            u = low.bit_length() - 1
            j = local_index.get(u)
            if j is not None:
                local_mask |= 1 << j
            m &= m - 1
        edge_count += local_mask.bit_count()
        # Complement: adjacent to every other local vertex it is NOT
        # adjacent to in the original graph (and not to itself).
        comp_adj[i] = full & ~local_mask & ~(1 << i)
    edge_count //= 2
    if edge_count == 1:
        return 1
    alpha = max_clique_size(comp_adj, k)
    return k - alpha


def graph_cover(adj, n):
    """Minimum vertex cover size of one graph given adjacency bitmasks."""
    total = 0
    seen = 0
    for start in range(n):
        bit = 1 << start
        if seen & bit:
            continue
        if adj[start] == 0:
            seen |= bit
            continue
        # Flood fill this connected component.
        comp = []
        stack = [start]
        seen |= bit
        while stack:
            v = stack.pop()
            comp.append(v)
            m = adj[v] & ~seen
            while m:
                low = m & -m
                u = low.bit_length() - 1
                seen |= low
                stack.append(u)
                m &= m - 1
        total += component_cover(adj, comp)
    return total


def solve(data):
    """Parse the whole batch (as bytes) and return the list of answers."""
    nums = list(map(int, data.split()))
    if not nums:
        return []
    pos = 0
    t = nums[pos]
    pos += 1
    answers = []
    for _ in range(t):
        n = nums[pos]
        m = nums[pos + 1]
        pos += 2
        adj = [0] * n
        for _ in range(m):
            u = nums[pos]
            v = nums[pos + 1]
            pos += 2
            if u != v:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
        answers.append(graph_cover(adj, n))
    return answers


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    in_name = None
    for name in os.listdir(in_dir):
        if name.endswith(".in"):
            in_name = name
            break
    if in_name is None:
        return
    with open(os.path.join(in_dir, in_name), "rb") as fh:
        data = fh.read()
    answers = solve(data)
    os.makedirs(out_dir, exist_ok=True)
    out_name = in_name[:-3] + ".out"
    text = "".join("%d\n" % a for a in answers)
    with open(os.path.join(out_dir, out_name), "w") as fh:
        fh.write(text)


if __name__ == "__main__":
    main()
