import time

def decatater(t):
    def wraped(*args,**kwargs):
        print(f'{t.__name__}')
        start_time=time.strftime("%Y-%m-%d %H:%M:%S",time.localtime())
        result= t()
        end_time=time.strftime("%Y-%m-%d %H:%M:%S",time.localtime())
        print(f'{start_time}--->{end_time}')
    return wraped

@decatater
def test()->None:
    time.sleep(1)

if __name__=='__main__':
    r =test()
        