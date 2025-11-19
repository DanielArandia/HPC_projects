from multiprocessing import Process
import datetime
import time
import random

def worker(name, iterations):
    for i in range(iterations):
        print(f"Worker {name}: iteración {i} - {datetime.datetime.now()}")
        time.sleep(random.random() + 1)

if __name__ == '__main__':
    names = ["A", "B", "C"]
    processes = []

    for name in names:
        p = Process(target=worker, args=(name, 5))
        processes.append(p)
    
    for p in processes:
        p.start()
    
    for p in processes:
        p.join()

    print("\nProceso principal terminado.")
