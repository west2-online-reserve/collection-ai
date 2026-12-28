def sieve(t: int) -> bool:
    if t == 1:
        return False
    if t == 2 or t == 3:
        return True

    if t % 2 == 0 or t % 3 ==0:
        return False

    i = 5
    while(i * i <= t):
        if t % i == 0 or t % (i+2) == 0:
            return False
        i +=6
    return True

n = int(input())
numbers = list(map(int, input().split()))
for number in numbers:
    if sieve(number):
        print(number,end = " ")
