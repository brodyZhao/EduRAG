import ollama
from ollama import Client
import requests


def chatMode():
    response = ollama.chat(model='qwen2.5:7b',
                           messages=[{'role': 'user', 'content': '为什么天空是蓝色的？', }],
                           stream=True)

    for chunk in response:
        print(chunk['message']['content'], end='', flush=True)


def remoteMode():
    clent = Client(host='http://127.0.0.1:11434')
    response = clent.chat(model='qwen2.5:7b', messages=[
        {
            'role': 'user',
            'content': '为什么天空是蓝色的？',
        }
    ])
    print(response['message']['content'])

if __name__ == '__main__':
    # chatMode()
    remoteMode()