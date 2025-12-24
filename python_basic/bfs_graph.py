"""
Bài toán:
Duyệt đồ thị bằng BFS.

DSA:
- Graph + Queue
"""

from collections import deque

def bfs(start, graph):
    visited = {start}
    queue = deque([start])

    while queue:
        u = queue.popleft()
        print(u, end=" ")

        for v in graph[u]:
            if v not in visited:
                visited.add(v)
                queue.append(v)


if __name__ == "__main__":
    graph = {
        0: [1, 2],
        1: [2],
        2: [3],
        3: []
    }
    bfs(0, graph)
