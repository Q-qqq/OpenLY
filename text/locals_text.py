class a:
    def __init__(self):
        self.a = "1"
        self.b =2
    
    def putout(self):
        eval("[print(self.a) for _ in range(3)]\nprint('a')")

b = a()
b.putout()