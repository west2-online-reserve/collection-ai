a = {}

a["1001"] = "Alice"
a["1002"] = "Bob"
a["1003"] = "Cindy"
a["1004"] = "David"

for key in list(a.keys()):
    if int(key[-1]) % 2 == 0:
        del a[key]

print(a)