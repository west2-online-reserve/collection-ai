res=[[1 for _ in range(10) ] for _ in range(5)]
for r in res:
    print(r)
print("======矩阵转置======")
trans=[[row[i] for row in res]for i in range(10)]
for r in trans:
    print(r)