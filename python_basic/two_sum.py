"""
Bài toán:
Tìm 2 phần tử có tổng bằng target.

DSA:
- Hash Map
"""

def two_sum(nums, target):
    mp = {}
    for i, x in enumerate(nums):
        if target - x in mp:
            return mp[target - x], i
        mp[x] = i


if __name__ == "__main__":
    nums = [2, 7, 11, 15]
    print(two_sum(nums, 9))
