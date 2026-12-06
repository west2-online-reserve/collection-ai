a = eval(input())
ans = []

for x in a:
    if type(x) == int:
        ans.append(x)

ans.sort()
print(ans)