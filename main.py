import os
import sys


def max_clique_size(adj, n):
    """Largest clique in a graph given by bitmask adjacency (Tomita MCS).

    adj[v] is a bitmask of the neighbours of v (v itself not included).
    Returns the size of a maximum clique.
    """
    best = [0]

    def color_sort(cands):
        # Greedy coloring of the candidate bitmask: returns (order, colors)
        # with vertices in coloring order and non-decreasing color numbers.
        order = []
        colors = []
        uncolored = cands
        color = 0
        while uncolored:
            color += 1
            avail = uncolored
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                order.append(v)
                colors.append(color)
                uncolored &= ~lsb
                avail &= ~lsb
                avail &= ~adj[v]
        return order, colors

    def expand(size, cands):
        if not cands:
            if size > best[0]:
                best[0] = size
            return
        order, colors = color_sort(cands)
        for i in range(len(order) - 1, -1, -1):
            if size + colors[i] <= best[0]:
                return
            v = order[i]
            expand(size + 1, cands & adj[v])
            cands &= ~(1 << v)

    expand(0, (1 << n) - 1)
    return best[0]


def min_vertex_cover(n, adj):
    """Exact minimum vertex cover size for one graph (bitmask adjacency)."""
    if n == 0:
        return 0
    seen = 0
    answer = 0
    for start in range(n):
        if adj[start] == 0 or (seen >> start) & 1:
            continue
        # Collect one connected component (only vertices with edges matter).
        comp = []
        stack = [start]
        seen |= 1 << start
        while stack:
            x = stack.pop()
            comp.append(x)
            nbrs = adj[x] & ~seen
            while nbrs:
                lsb = nbrs & -nbrs
                y = lsb.bit_length() - 1
                seen |= 1 << y
                stack.append(y)
                nbrs &= ~lsb
        k = len(comp)
        if k == 1:
            continue  # a lone vertex with a self-free edge cannot happen
        if k == 2:
            answer += 1
            continue
        index = {v: i for i, v in enumerate(comp)}
        # Complement graph inside the component: a maximum independent set
        # of the original graph is a maximum clique of the complement.
        cadj = [0] * k
        full = (1 << k) - 1
        for v in comp:
            i = index[v]
            mask = 0
            nbrs = adj[v]
            for u in comp:
                if (nbrs >> u) & 1:
                    mask |= 1 << index[u]
            cadj[i] = full & ~mask & ~(1 << i)
        alpha = max_clique_size(cadj, k)
        answer += k - alpha
    return answer


def solve():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = None
    for entry in os.listdir(in_dir):
        if entry.endswith(".in"):
            name = entry
            break
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    nums = list(map(int, data.split()))
    pos = 0
    t = nums[pos]
    pos += 1
    out_lines = []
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
        out_lines.append(str(min_vertex_cover(n, adj)))
    os.makedirs(out_dir, exist_ok=True)
    out_name = name[:-3] + ".out"
    with open(os.path.join(out_dir, out_name), "w") as fh:
        fh.write("\n".join(out_lines))
        fh.write("\n")


if __name__ == "__main__":
    solve()
