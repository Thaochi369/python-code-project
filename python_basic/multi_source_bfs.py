"""
Bài toán:
BFS từ nhiều nguồn.

DSA:
- Graph
- Queue
"""

from collections import deque

def multi_source_bfs(starts, graph):
    visited = set(starts)
    queue = deque(starts)

    while queue:
        u = queue.popleft()
        for v in graph[u]:
            if v not in visited:
                visited.add(v)
                queue.append(v)

    return visited


if __name__ == "__main__":
    graph = {
        0:[1], 1:[2], 2:[3], 3:[]
    }
    print(multi_source_bfs([0,2], graph))
