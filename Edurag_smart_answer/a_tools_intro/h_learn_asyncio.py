import time
import asyncio
#并行处理的几种方式
#多进程
#多线程
#协程

#普通任务
def do_some_thing(i):
    print("开始执行任务:"+str(i))
    time.sleep(5)
    print("已经完成任务" + str(i))

#协程任务
async def do_some_thing_asynic(i):
    print("开始执行任务:"+str(i))
    await asyncio.sleep(5)
    print("已经完成任务" + str(i))

#多进程
from multiprocessing import Process
def test_multi_process():
    for i in range(10):
        t = Process(target=do_some_thing, args=(i,))
        t.start()


#多线程
import threading
def test_multi_thread():
    for i in range(10):
        t = threading.Thread(target=do_some_thing, args=(i,))
        t.start()

#协程
async def test_asyncio():
    tasks = []
    for i in range(10):
        tasks.append(do_some_thing_asynic(i))
    await asyncio.gather(*tasks)


if __name__ == '__main__':
    #test_multi_process()
    #test_multi_thread()
    asyncio.run(test_asyncio())