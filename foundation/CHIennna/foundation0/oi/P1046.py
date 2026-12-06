a = list(map(int,input().split()))
h = int(input())

ans = 0

for x in a:
    if x <= h + 30:
        ans += 1

print(ans)