class Product:
    def __init__(self, id, name, price, total, remain):
        self.__id = id
        self.__name = name
        self.__price = price
        self.__total = total
        self.__remain = remain

    def display(self):
        print("商品序号：", self.__id)
        print("商品名称：", self.__name)
        print("商品单价：", self.__price)
        print("商品总量：", self.__total)
        print("剩余数量：", self.__remain)

    def income(self):
        return (self.__total - self.__remain) * self.__price

    def setdata(self, id, name, price, total, remain):
        self.__id = id
        self.__name = name
        self.__price = price
        self.__total = total
        self.__remain = remain