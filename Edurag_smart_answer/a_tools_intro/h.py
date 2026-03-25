import time
import asyncio

#多线程 多进程 协程

#普通任务
def do_some_thing(i):
    print("开始执行任务:"+str(i))
    time.sleep(5)
    print("已经完成任务" + str(i))

#协程任务   协程含义：来回控制
async def do_some_thing_asynic(i):
    print("开始执行任务："+str(i))
    await asyncio.sleep(5)
    print("已经完成任务" + str(i))

#多进程
from multiprocessing import Process
def test_multi_process():
    for i in range(10):
        t = Process(target=do_some_thing,args=(i,))
        t.start()

# 多线程 切换线程执行
import threading
def test_multi_thread():
    for i in range(10):
        t = threading.Thread(target=do_some_thing( i))
        t.start()

if __name__ == '__main__':
    # do_some_thing(1)
    # test_multi_process()
    test_multi_process()