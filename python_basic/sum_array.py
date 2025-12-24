"""
Bài toán:
Cho một mảng số nguyên, tính tổng các phần tử trong mảng.

DSA sử dụng:
- Array (list trong Python)

Độ phức tạp:
- Time: O(n)
- Space: O(1)
"""

def sum_array(arr):
    total = 0
    for x in arr:
        total += x
    return total


if __name__ == "__main__":
    arr = [1, 2, 3, 4, 5]
    print("Array:", arr)
    print("Sum =", sum_array(arr))
