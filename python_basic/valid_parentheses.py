"""
Bài toán:
Kiểm tra chuỗi ngoặc hợp lệ.

DSA:
- Stack
"""

def is_valid(s):
    stack = []
    pairs = {')': '(', ']': '[', '}': '{'}

    for ch in s:
        if ch in pairs.values():
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack.pop() != pairs[ch]:
                return False

    return not stack


if __name__ == "__main__":
    print(is_valid("([]{})"))
