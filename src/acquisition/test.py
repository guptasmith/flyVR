import threading, time

def addFunc(a,b):
   print(a+b)
   return a+b

if __name__ == "__main__":
   a = 5
   b = 7
   addThread = threading.Thread(target=addFunc, name="addThread", args=[a,b])
   addThread.start()
   a = 10
   b = 10
   time.sleep(1)
   if not addThread.is_alive():
      addThread = threading.Thread(target=addFunc, name="addThread", args=[a,b])   
      addThread.start()
