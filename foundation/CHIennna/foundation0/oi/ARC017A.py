n = int(input())
ok = True

if n < 2:
    ok = False

i = 2
while i * i <= n:
    if n % i == 0:
        ok = False
        break
    i += 1

if ok:
    print("YES")
else:
    print("NO")