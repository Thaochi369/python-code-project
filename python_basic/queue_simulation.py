"""
Bài toán:
Mô phỏng hàng đợi FIFO.

DSA:
- Queue
"""

from collections import deque

if __name__ == "__main__":
    queue = deque()
    queue.append(10)
    queue.append(20)
    queue.append(30)

    print("Dequeue:", queue.popleft())
    print("Queue now:", list(queue))
