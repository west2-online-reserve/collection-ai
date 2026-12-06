x, y = map(int, input().split())
ans = []

for i in range(x, y + 1):
    if i % 400 == 0 or (i % 4 == 0 and i % 100 != 0):
        ans.append(i)

print(len(ans))
print(*ans)