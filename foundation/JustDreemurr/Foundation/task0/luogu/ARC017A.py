n = int(input())
ans = n >= 2
i = 2
while i * i <= n:
    if n % i == 0:
        ans = False
        break
    i += 1
if ans:
    print("YES")
else:
    print("NO")
