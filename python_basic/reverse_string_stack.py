"""
Bài toán:
Đảo ngược chuỗi bằng Stack.

DSA:
- Stack
"""

def reverse_string(s):
    stack = []
    for ch in s:
        stack.append(ch)

    result = ""
    while stack:
        result += stack.pop()

    return result


if __name__ == "__main__":
    s = "hello"
    print("Original:", s)
    print("Reversed:", reverse_string(s))
