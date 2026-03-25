# -*- coding:utf-8 -*-
"""
c_modular_rag Web API 服务
整合现有前端与 c_modular_rag 核心功能
"""
import os
import sys

# 获取当前文件所在目录的绝对路径
current_dir = os.path.dirname(os.path.abspath(__file__))
# 添加 c_modular_rag 目录到 sys.path
sys.path.insert(0, current_dir)
# 添加 core 目录到 sys.path
core_path = os.path.join(current_dir, 'core')
sys.path.insert(0, core_path)
# 获取项目根目录
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)

from fastapi import FastAPI, WebSocket, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional, List
import asyncio
import json
import uuid
import time
import re

# 导入 c_modular_rag 核心模块（使用相对导入风格）
from base import Config, logger
from rag_qa.core.vector_store import VectorStore
from rag_qa.core.rag_system import RAGSystem
from rag_qa.core.data_persistence import DataPersistenceManager
import ollama

# 创建 FastAPI 应用
app = FastAPI(
    title="EduRAG 智能问答系统 API",
    description="基于 c_modular_rag 的 Web 问答系统",
    version="2.0"
)

# 配置 CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 配置
conf = Config()

# 创建静态文件目录
static_dir = os.path.join(current_dir, "static")
os.makedirs(static_dir, exist_ok=True)

# 挂载静态文件
app.mount("/static", StaticFiles(directory=static_dir), name="static")

# 全局变量
vector_store = None
rag_system = None
persistence_manager = None
conversation_history = {}  # 内存存储会话历史（生产环境应使用数据库）
system_ready = False  # 系统是否就绪


class QueryRequest(BaseModel):
    query: str
    source_filter: Optional[str] = None
    session_id: Optional[str] = None


class QueryResponse(BaseModel):
    answer: str
    category: str
    session_id: str
    processing_time: float


def call_dashscope(prompt):
    """调用 Ollama 本地模型"""
    try:
        response = ollama.chat(
            model='qwen2.5:7b',
            messages=[
                {"role": "system", "content": "你是一个有用的助手。"},
                {"role": "user", "content": prompt},
            ],
            options={"temperature": 0.5}
        )
        return response['message']['content']
    except Exception as e:
        logger.error(f"LLM API 调用失败: {e}")
        return f"错误: 调用LLM失败 - {e}"


def call_dashscope_stream(prompt):
    """调用 Ollama 本地模型（流式）"""
    try:
        response = ollama.chat(
            model='qwen2.5:7b',
            messages=[
                {"role": "system", "content": "你是一个有用的助手。"},
                {"role": "user", "content": prompt},
            ],
            options={"temperature": 0.5}
        )
        result = ""
        for chunk in response:
            result += chunk['message']['content']
            yield chunk['message']['content'], False
        yield result, True
    except Exception as e:
        logger.error(f"LLM API 调用失败: {e}")
        yield f"错误: 调用LLM失败 - {e}", True


def init_system():
    """初始化系统组件"""
    global vector_store, rag_system, persistence_manager, system_ready

    logger.info("正在初始化 EduRAG 系统...")

    try:
        # 初始化向量存储
        vector_store = VectorStore()
        logger.info("VectorStore 初始化成功")

        # 初始化持久化管理器
        persistence_manager = DataPersistenceManager(
            milvus_client=vector_store.client,
            collection_name=vector_store.collection_name
        )
        logger.info("持久化管理器初始化成功")

        # 初始化 RAG 系统
        rag_system = RAGSystem(vector_store, call_dashscope)
        logger.info("RAG 系统初始化成功")

        system_ready = True
        logger.info("EduRAG 系统初始化完成！")
        return True

    except Exception as e:
        logger.warning(f"系统初始化失败（降级模式）: {e}")
        logger.warning("系统将以降级模式运行，部分功能可能不可用")
        system_ready = False
        return False


# 根路径
@app.get("/")
async def root():
    return FileResponse(os.path.join(static_dir, "index.html"))


# 健康检查
@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "vector_store": "connected" if vector_store else "disconnected",
        "rag_system": "ready" if rag_system else "not_ready"
    }


# 创建会话
@app.post("/api/create_session")
async def create_session():
    session_id = str(uuid.uuid4())
    conversation_history[session_id] = []
    return {"session_id": session_id}


# 获取历史
@app.get("/api/history/{session_id}")
async def get_history(session_id: str):
    if session_id not in conversation_history:
        return {"session_id": session_id, "history": []}
    return {"session_id": session_id, "history": conversation_history[session_id]}


# 清除历史
@app.delete("/api/history/{session_id}")
async def clear_history(session_id: str):
    if session_id in conversation_history:
        conversation_history[session_id] = []
    return {"status": "success"}


# 获取学科类别
@app.get("/api/sources")
async def get_sources():
    return {"sources": conf.VALID_SOURCES}


# 获取持久化统计
@app.get("/api/statistics")
async def get_statistics():
    if persistence_manager:
        stats = persistence_manager.get_statistics()
        return {
            "total_files": stats.get("total_files", 0),
            "total_chunks": stats.get("total_chunks", 0),
            "sources": stats.get("sources", {})
        }
    return {"error": "持久化管理器未初始化"}


# 查询接口（非流式）
@app.post("/api/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    start_time = time.time()

    # 检查系统是否就绪
    if not system_ready or rag_system is None:
        raise HTTPException(
            status_code=503,
            detail="系统未就绪，请确保 Milvus 服务已启动"
        )

    # 获取或创建会话
    session_id = request.session_id or str(uuid.uuid4())
    if session_id not in conversation_history:
        conversation_history[session_id] = []

    # 处理查询
    try:
        answer = rag_system.generate_answer(
            query=request.query,
            source_filter=request.source_filter
        )

        # 获取分类结果
        category = rag_system.query_classifier.predict_category(request.query)

        # 保存历史
        conversation_history[session_id].append({
            "question": request.query,
            "answer": answer,
            "category": category,
            "timestamp": time.time()
        })

        processing_time = time.time() - start_time

        return QueryResponse(
            answer=answer,
            category=category,
            session_id=session_id,
            processing_time=processing_time
        )

    except Exception as e:
        logger.error(f"处理查询失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# WebSocket 流式查询接口
@app.websocket("/api/stream")
async def websocket_stream(websocket: WebSocket):
    await websocket.accept()

    try:
        while True:
            # 接收数据
            data = await websocket.receive_text()
            request_data = json.loads(data)

            query = request_data.get("query")
            source_filter = request_data.get("source_filter")
            session_id = request_data.get("session_id", str(uuid.uuid4()))

            start_time = time.time()

            # 发送开始标志
            await websocket.send_json({
                "type": "start",
                "session_id": session_id
            })

            # 初始化会话
            if session_id not in conversation_history:
                conversation_history[session_id] = []

            try:
                # 获取分类
                category = rag_system.query_classifier.predict_category(query)

                # 发送分类信息
                await websocket.send_json({
                    "type": "category",
                    "category": category
                })

                if category == "通用知识":
                    # 通用知识直接调用 LLM
                    full_answer = ""
                    for token, is_complete in call_dashscope_stream(
                        rag_system.rag_prompt.format(
                            context="", history="", question=query,
                            phone=conf.CUSTOMER_SERVICE_PHONE
                        )
                    ):
                        full_answer += token
                        await websocket.send_json({
                            "type": "token",
                            "token": token,
                            "category": category
                        })

                    # 保存历史
                    conversation_history[session_id].append({
                        "question": query,
                        "answer": full_answer,
                        "category": category,
                        "timestamp": time.time()
                    })

                else:
                    # 专业知识/课程咨询：执行 RAG 流程
                    full_answer = ""

                    # 获取检索上下文
                    context_docs = rag_system.retrieve_and_merge(
                        query, source_filter=source_filter
                    )

                    if context_docs:
                        context = "\n\n".join([doc.page_content for doc in context_docs])
                    else:
                        context = ""

                    # 发送上下文信息
                    await websocket.send_json({
                        "type": "context",
                        "doc_count": len(context_docs)
                    })

                    # 构建提示词
                    prompt = rag_system.rag_prompt.format(
                        context=context,
                        history="",
                        question=query,
                        phone=conf.CUSTOMER_SERVICE_PHONE
                    )

                    # 流式生成答案
                    for token, is_complete in call_dashscope_stream(prompt):
                        full_answer += token
                        await websocket.send_json({
                            "type": "token",
                            "token": token,
                            "category": category
                        })

                    # 保存历史
                    conversation_history[session_id].append({
                        "question": query,
                        "answer": full_answer,
                        "category": category,
                        "timestamp": time.time()
                    })

                # 发送结束标志
                processing_time = time.time() - start_time
                await websocket.send_json({
                    "type": "end",
                    "session_id": session_id,
                    "processing_time": processing_time,
                    "is_complete": True
                })

            except Exception as e:
                logger.error(f"WebSocket 处理失败: {e}")
                await websocket.send_json({
                    "type": "error",
                    "error": str(e)
                })

    except Exception as e:
        logger.error(f"WebSocket 连接错误: {e}")
    finally:
        try:
            await websocket.close()
        except:
            pass


if __name__ == "__main__":
    import uvicorn

    # 初始化系统
    init_result = init_system()
    if not init_result:
        logger.warning("系统初始化未完成，服务将以降级模式启动")
        logger.warning("请确保 Milvus 服务正在运行后重启服务以获得完整功能")

    port = 8000
    logger.info(f"启动 EduRAG Web 服务: http://localhost:{port}")
    uvicorn.run(app, host="0.0.0.0", port=port, reload=False)
