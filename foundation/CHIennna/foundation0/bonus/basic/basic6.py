a = list(map(int, input().split()))
cnt = {}

for x in a:
    if x not in cnt:
        cnt[x] = 0
    cnt[x] += 1

print(cnt)