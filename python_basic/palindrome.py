"""
Bài toán:
Kiểm tra một chuỗi có phải là palindrome hay không.

DSA:
- String
"""

def is_palindrome(s):
    return s == s[::-1]


if __name__ == "__main__":
    s = "radar"
    print(s, "->", is_palindrome(s))
