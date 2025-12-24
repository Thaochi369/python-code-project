"""
Bài toán:
Sắp xếp mảng bằng Merge Sort.

DSA:
- Divide and Conquer
"""

def merge_sort(arr):
    if len(arr) <= 1:
        return arr

    mid = len(arr) // 2
    left = merge_sort(arr[:mid])
    right = merge_sort(arr[mid:])

    return merge(left, right)


def merge(a, b):
    result = []
    i = j = 0

    while i < len(a) and j < len(b):
        if a[i] < b[j]:
            result.append(a[i])
            i += 1
        else:
            result.append(b[j])
            j += 1

    return result + a[i:] + b[j:]


if __name__ == "__main__":
    arr = [5, 2, 4, 6, 1]
    print("Sorted:", merge_sort(arr))
