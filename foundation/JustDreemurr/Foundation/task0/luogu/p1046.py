ans = 0
nums = list(map(int, input().split()))
h = int(input())
for i in range(10):
    if nums[i] <= h + 30:
        ans += 1
print(ans)
