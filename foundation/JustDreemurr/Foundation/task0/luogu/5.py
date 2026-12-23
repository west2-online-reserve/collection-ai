n = int(input())
nums = []
for i in range(n):
    nums.append(input())
m = int(input())
for i in range(m):
    a, b = map(int, input().split())
    nums[a - 1] = "I_love_" + nums[b - 1]
print(nums[0])
