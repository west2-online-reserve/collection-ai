n = int(input())
a = [""]

for i in range(n):
    a.append(input())

m = int(input())

for i in range(m):
    u, v = map(int, input().split())
    a[u] = "I_love_" + a[v]

print(a[1])