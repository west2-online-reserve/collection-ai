# 法一直接排序
a = list(map(int, input().split()))
a.sort(reverse=True)
print(*a)

# 法二求最大值最小值
x, y, z = map(int, input().split())
maxx = max(x, y, z)
minn = min(x, y, z)
mid = x + y + z - maxx - minn
print(maxx, mid, minn)

# 法三逐个比较
x, y, z = map(int, input().split())

if x < y:
    x, y = y, x

if x < z:
    x, z = z, x

if y < z:
    y, z = z, y

print(x, y, z)