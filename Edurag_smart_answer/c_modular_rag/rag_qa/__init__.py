import os, sys
current_dir = os.path.abspath(__file__)
rag_qa_path = os.path.dirname(current_dir)
c_modular_rag_path = os.path.dirname(rag_qa_path)
sys.path.insert(0, c_modular_rag_path)
sys.path.insert(0, rag_qa_path)
from rag_qa.core.vector_store import VectorStore
# from core.rag_system import RAGSystem # 没有添加历史记录和流式输出时选择
from rag_qa.core.new_rag_system import RAGSystem # 添加历史记录和流式输出时选择
