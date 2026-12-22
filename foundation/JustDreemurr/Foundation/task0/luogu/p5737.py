nums = list(map(int, input().split()))
ans = []
for i in range(nums[0], nums[1] + 1):
    if i % 400 == 0 or (i % 4 == 0 and i % 100 != 0):
        ans.append(i)
n = len(ans)
print(len(ans))
print(*ans)
