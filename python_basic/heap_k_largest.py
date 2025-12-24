"""
Bài toán:
Tìm k phần tử lớn nhất.

DSA:
- Heap
"""

import heapq

def k_largest(arr, k):
    return heapq.nlargest(k, arr)


if __name__ == "__main__":
    arr = [3, 1, 5, 12, 2]
    print(k_largest(arr, 3))
