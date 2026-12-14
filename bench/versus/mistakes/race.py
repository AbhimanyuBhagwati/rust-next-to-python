import threading, sys
count = 0
def work():
    global count
    for _ in range(100_000):
        count += 1
t = [threading.Thread(target=work) for _ in range(14)]
[x.start() for x in t]; [x.join() for x in t]
print(f"{count:,} of 1,400,000")
