from flask import Flask
import time

app = Flask(__name__)

@app.route('/cook_sync/',methods=['POST'])
def cook_sync():
    print("开始做菜 A...")
    for i in range(5):
        time.sleep(1)
        print("正在做菜 A..."+str(i))
    print("菜 A 做好了!")
    return "菜 A 完成"


if __name__ == '__main__':
    import uvicorn
    app.run( host="0.0.0.0", port=8989)
