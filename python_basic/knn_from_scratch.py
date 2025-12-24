"""
Bài toán:
Cài đặt KNN từ scratch.

DSA:
- Array
- Heap
- Hash Map
"""

import heapq
from collections import Counter
import numpy as np

def knn_predict(X_train, y_train, x, k):
    heap = []
    for i in range(len(X_train)):
        dist = np.linalg.norm(X_train[i] - x)
        heapq.heappush(heap, (dist, y_train[i]))

    k_nearest = heapq.nsmallest(k, heap)
    labels = [label for _, label in k_nearest]

    return Counter(labels).most_common(1)[0][0]


if __name__ == "__main__":
    X = np.array([[1,1], [2,2], [3,3]])
    y = [0, 0, 1]
    print(knn_predict(X, y, np.array([2.5,2.5]), 2))
