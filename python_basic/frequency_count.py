"""
Bài toán:
Đếm số lần xuất hiện của mỗi phần tử trong mảng.

DSA:
- Hash Map (dictionary)
"""

def count_frequency(arr):
    freq = {}
    for x in arr:
        if x not in freq:
            freq[x] = 1
        else:
            freq[x] += 1
    return freq


if __name__ == "__main__":
    arr = [1, 2, 2, 3, 1, 4]
    print("Frequency:", count_frequency(arr))
