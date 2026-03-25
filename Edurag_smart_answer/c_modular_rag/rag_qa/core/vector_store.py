# -*- coding:utf-8 -*-
# 导入 BGE-M3 嵌入函数，用于生成文档和查询的向量表示
import torch.cuda
from milvus_model.hybrid import BGEM3EmbeddingFunction
# 导入 Milvus 相关类，用于操作向量数据库
from pymilvus import MilvusClient, DataType, AnnSearchRequest, WeightedRanker
# 导入 Document 类，用于创建文档对象
from langchain_core.documents import Document
# 导入 CrossEncoder，用于重排序和 NLI 判断
from sentence_transformers import CrossEncoder
# 导入 hashlib 模块，用于生成唯一 ID 的哈希值
import hashlib
import sys, os
# 导入 scipy 用于处理稀疏矩阵
import scipy.sparse as sp
# 获取当前文件所在目录的绝对路径
current_dir = os.path.dirname(os.path.abspath(__file__))
# print(f'current_dir--》{current_dir}')
# 获取core文件所在的目录的绝对路径
rag_qa_path = os.path.dirname(current_dir)
# print(f'rag_qa_path--》{rag_qa_path}')
core_path = os.path.join(rag_qa_path, 'core')
sys.path.insert(0, core_path)
sys.path.insert(0, rag_qa_path)
# 获取根目录文件所在的绝对位置
# current_dir = .../Edurag_smart_answer/c_modular_rag/rag_qa/core
# 往上走 3 级就是项目根目录: .../Edurag_smart_answer
project_root = os.path.dirname(os.path.dirname(os.path.dirname(current_dir)))
sys.path.insert(0, project_root)
from document_processor import *
from base import logger, Config


conf = Config()


# core/vector_store.py
# 定义 VectorStore 类，封装向量存储和检索功能
class VectorStore:
    # 初始化方法，设置向量存储的基本参数
    def __init__(self,
                 collection_name=conf.MILVUS_COLLECTION_NAME,
                 host=conf.MILVUS_HOST,
                 port=conf.MILVUS_PORT,
                 database=conf.MILVUS_DATABASE_NAME):
        # 设置 Milvus 集合名称
        self.collection_name = collection_name
        # 设置 Milvus 主机地址
        self.host = host
        # 设置 Milvus 端口号
        self.port = port
        # 设置 Milvus 数据库名称
        self.database = database
        # 设置日志记录器
        self.logger = logger
        # 检查CUDA是否可用
        self.device ='cuda' if torch.cuda.is_available() else 'cpu'
        # 日志提醒使用的是什么设备
        self.logger.info(f"使用设置：{self.device}")
        # 直接在这里计算项目根目录，最可靠！
        current_dir_here = os.path.dirname(os.path.abspath(__file__))
        project_root_here = os.path.dirname(os.path.dirname(os.path.dirname(current_dir_here)))
        # 初始化 BGE-Reranker 模型，用于重排序检索结果
        reranker_model = os.path.join(project_root_here, 'models', 'bge-reranker-large')
        self.reranker = CrossEncoder(reranker_model, device=self.device)
        # 初始化 BGE-M3 嵌入函数，使用 CPU 设备，不启用 FP16
        m3_model = os.path.join(project_root_here, 'models', 'bge-m3')
        self.embedding_function = BGEM3EmbeddingFunction(model_name_or_path=m3_model, use_fp16=(self.device == 'cuda'), device=self.device)
        # 获取稠密向量的维度# 1024
        self.dense_dim = self.embedding_function.dim["dense"]
        # 初始化 Milvus 客户端（使用 Docker 模式）
        self.client = MilvusClient(uri=f"http://{self.host}:{self.port}")
        # 调用方法创建或加载 Milvus 集合
        self._create_or_load_collection()

    # 类私有化方法
    def _create_or_load_collection(self):
        # 检查指定集合是否已经存在
        if not self.client.has_collection(self.collection_name):
            # 创建集合 Schema，禁用自动 ID，启用动态字段
            schema = self.client.create_schema(auto_id=False, enable_dynamic_field=True)
            # 添加 ID 字段，作为主键，VARCHAR 类型，最大长度 100
            schema.add_field(field_name="id", datatype=DataType.VARCHAR, is_primary=True, max_length=100)
            # 添加文本字段，VARCHAR 类型，最大长度 65535
            schema.add_field(field_name="text", datatype=DataType.VARCHAR, max_length=65535)
            # 添加稠密向量字段，FLOAT_VECTOR 类型，维度由嵌入函数指定
            schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=self.dense_dim)
            # 添加稀疏向量字段，SPARSE_FLOAT_VECTOR 类型
            schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)
            # 添加父块 ID 字段，VARCHAR 类型，最大长度 100
            schema.add_field(field_name="parent_id", datatype=DataType.VARCHAR, max_length=100)
            # 添加父块内容字段，VARCHAR 类型，最大长度 65535
            schema.add_field(field_name="parent_content", datatype=DataType.VARCHAR, max_length=65535)
            # 添加学科类别字段，VARCHAR 类型，最大长度 50
            schema.add_field(field_name="source", datatype=DataType.VARCHAR, max_length=50)
            # 添加时间戳字段，VARCHAR 类型，最大长度 50
            schema.add_field(field_name="timestamp", datatype=DataType.VARCHAR, max_length=50)

            # 创建索引参数对象
            index_params = self.client.prepare_index_params()
            # 为稠密向量字段添加 IVF_FLAT 索引，度量类型为内积 (IP)
            index_params.add_index(
                field_name="dense_vector",
                index_name="dense_index",
                index_type="IVF_FLAT",
                metric_type="IP",
                params={"nlist": 128}
            )
            # 为稀疏向量字段添加索引（使用 AUTOINDEX）
            index_params.add_index(
                field_name="sparse_vector",
                index_name="sparse_index",
                index_type="AUTOINDEX",
                metric_type="IP"
            )

            # 创建 Milvus 集合，应用定义的 Schema 和索引参数
            self.client.create_collection(collection_name=self.collection_name, schema=schema,
                                          index_params=index_params)
            # 记录创建集合的日志
            logger.info(f"已创建集合 {self.collection_name}")
        # 如果集合已存在
        else:
            # 记录加载集合的日志
            logger.info(f"已加载集合 {self.collection_name}")
        # 将集合加载到内存，确保可立即查询
        self.client.load_collection(self.collection_name)

    def _get_sparse_indices_and_values(self, sparse_data, row_idx):
        """
        从稀疏矩阵中获取指定行的索引和值，兼容多种稀疏矩阵格式
        支持 csr_matrix, csr_array, coo_matrix, coo_array 等
        """
        try:
            self.logger.debug(f"处理稀疏矩阵，类型: {type(sparse_data)}, 行索引: {row_idx}")
            
            # 方法 1: 尝试转换为 CSR 格式（最通用的方法）
            if hasattr(sparse_data, 'tocsr'):
                csr_data = sparse_data.tocsr()
                self.logger.debug(f"转换后类型: {type(csr_data)}")
                
                # 尝试多种方式获取行数据
                # 方式 A: 使用 [[row_idx]] 索引（推荐，兼容新旧版本）
                try:
                    row = csr_data[[row_idx]]
                    if hasattr(row, 'indices') and hasattr(row, 'data'):
                        return row.indices, row.data
                except Exception as e:
                    self.logger.debug(f"方式 A 失败: {e}")
                
                # 方式 B: 使用 getrow 方法（兼容旧版本）
                if hasattr(csr_data, 'getrow'):
                    try:
                        row = csr_data.getrow(row_idx)
                        if hasattr(row, 'indices') and hasattr(row, 'data'):
                            return row.indices, row.data
                    except Exception as e:
                        self.logger.debug(f"方式 B 失败: {e}")
                
                # 方式 C: 直接索引访问
                try:
                    row = csr_data[row_idx]
                    if hasattr(row, 'indices') and hasattr(row, 'data'):
                        return row.indices, row.data
                except Exception as e:
                    self.logger.debug(f"方式 C 失败: {e}")
            
            # 方法 2: 如果没有 tocsr 方法，尝试直接操作
            # 尝试 [[row_idx]] 索引
            try:
                row = sparse_data[[row_idx]]
                if hasattr(row, 'indices') and hasattr(row, 'data'):
                    return row.indices, row.data
            except Exception as e:
                self.logger.debug(f"直接 [[row_idx]] 索引失败: {e}")
            
            # 尝试 getrow 方法
            if hasattr(sparse_data, 'getrow'):
                try:
                    row = sparse_data.getrow(row_idx)
                    if hasattr(row, 'indices') and hasattr(row, 'data'):
                        return row.indices, row.data
                except Exception as e:
                    self.logger.debug(f"直接 getrow 失败: {e}")
            
            # 尝试直接索引
            try:
                row = sparse_data[row_idx]
                if hasattr(row, 'indices') and hasattr(row, 'data'):
                    return row.indices, row.data
            except Exception as e:
                self.logger.debug(f"直接索引失败: {e}")
            
            # 方法 3: 最后尝试，使用 scipy 强制转换
            import scipy.sparse as sp
            try:
                csr_data = sp.csr_matrix(sparse_data)
                row = csr_data[[row_idx]]
                if hasattr(row, 'indices') and hasattr(row, 'data'):
                    return row.indices, row.data
                elif hasattr(csr_data, 'getrow'):
                    row = csr_data.getrow(row_idx)
                    return row.indices, row.data
            except Exception as e:
                self.logger.debug(f"scipy 强制转换失败: {e}")
            
            # 如果所有方法都失败，返回空
            self.logger.warning(f"无法从稀疏矩阵中提取行数据，类型: {type(sparse_data)}")
            return [], []
            
        except Exception as e:
            self.logger.error(f"处理稀疏矩阵时出错: {e}")
            self.logger.error(f"错误详情:", exc_info=True)
            # 最后的备选方案：返回空的索引和值
            return [], []

    # 定义方法，向向量存储添加文档
    def add_documents(self, documents):
        # print(f'documents--》{documents[0]}')
        # 提取所有文档的内容列表
        texts = [doc.page_content for doc in documents]

        # 使用 BGE-M3 嵌入函数生成文档的嵌入
        embeddings = self.embedding_function(texts)
        # print(f'embeddings--》{embeddings}')
        # print(f'embeddings--》{embeddings.keys()}')
        # 初始化空列表，存储插入的数据
        data = []
        # 遍历每个文档，带上索引i
        for i, doc in enumerate(documents):
            # 生成文档内容的哈希值作为唯一的ID
            text_hash = hashlib.md5(doc.page_content.encode('utf-8')).hexdigest()
            # print(f'text_hash--》{text_hash}')
            # print(f'text_hash--》{type(text_hash)}')
            # 初始化一个稀疏向量的字典（Milvus要求存储稀疏向量的格式）
            sparse_vector = {}
            # 获取第i行对应的稀疏向量数据[0.4, 0.2, 0, 0, 0.1]
            # 使用辅助方法兼容多种稀疏矩阵格式
            indics, values = self._get_sparse_indices_and_values(embeddings["sparse"], i)
            # 将索引和值进行配对，存储到字典中
            for idx, value in zip(indics, values):
                sparse_vector[idx] = value
            # print(f'sparse_vector--》{sparse_vector}')
            # print(f'sparse_vector--》{len(sparse_vector)}')
            # print(embeddings["dense"][i])
            # print(embeddings["dense"][i].shape)
            # 创建数据字典，包含所有字段
            data.append({
                "id": text_hash,
                "text": doc.page_content,
                "dense_vector": embeddings["dense"][i],
                "sparse_vector": sparse_vector,
                "parent_id": doc.metadata["parent_id"],
                "parent_content": doc.metadata["parent_content"],
                "source": doc.metadata.get("source", "unknown"),
                "timestamp": doc.metadata.get("timestamp", "unknown")
            })
        # 检查是否有数据需要插入
        if data:
            # 使用 upsert 操作插入数据，覆盖重复 ID
            self.client.upsert(collection_name=self.collection_name, data=data)
            # 记录插入或更新的文档数量日志
            logger.info(f"已插入或更新 {len(data)} 个文档")

    # 定义方法，执行混合检索并重排序
    def hybrid_search_with_rerank(self, query, k=conf.RETRIEVAL_K, source_filter=None):
        # 使用 BGE-M3 嵌入函数生成查询的嵌入
        query_embeddings = self.embedding_function([query])
        # 获取查询的稠密向量
        # print(f'query_embeddings---》{query_embeddings}')
        dense_query_vector = query_embeddings["dense"][0]
        # print(f'dense_query_vector--》{dense_query_vector.shape}')
        # 初始化查询的稀疏向量字典
        sparse_query_vector = {}
        # 获取查询稀疏向量的第 0 行数据
        # 使用辅助方法兼容多种稀疏矩阵格式
        indices, values = self._get_sparse_indices_and_values(query_embeddings["sparse"], 0)
        # 将索引和值配对，填充稀疏向量字典
        for idx, value in zip(indices, values):
            sparse_query_vector[idx] = value
        # print(f'sparse_query_vector-->{sparse_query_vector}')
        # 初始化过滤表达式，默认不过滤
        filter_expr = f"source == '{source_filter}'" if source_filter else ""
        # print(f'filter_expr--》{filter_expr}')
        # 创建稠密向量搜索请求
        dense_request = AnnSearchRequest(
            data=[dense_query_vector],
            anns_field="dense_vector",
            param={"metric_type": "IP", "params": {"nprobe": 10}},
            limit=k,
            expr=filter_expr
        )
        # 创建稀疏向量搜索请求
        sparse_request = AnnSearchRequest(
            data=[sparse_query_vector],
            anns_field="sparse_vector",
            param={"metric_type": "IP", "params": {}},
            limit=k,
            expr=filter_expr
        )

        # 创建加权排序器，稀疏向量权重 0.7，稠密向量权重 1.0
        ranker = WeightedRanker(1.0, 0.7)
        # 执行混合搜索，返回 Top-K 结果
        results = self.client.hybrid_search(
            collection_name=self.collection_name,
            reqs=[dense_request, sparse_request],
            ranker=ranker,
            limit=k,
            output_fields=["text", "parent_id", "parent_content", "source", "timestamp"]
        )[0]
        # print(f'results--》{results}')
        # print(f'results--》{type(results)}')
        # print(f'results--》{len(results)}')
        # 将上述搜索到的结果进行Document对象封装，便于查询使用
        sub_chunks = [self._doc_from_hit(hit["entity"])for hit in results]
        # print(f'sub_chunks--》{len(sub_chunks)}')
        # 从子块中提取去重的父文档
        parent_docs = self._get_unique_parent_docs(sub_chunks)
        # print(f'parent_docs--》{parent_docs}')
        # print(f'parent_docs--》{len(parent_docs)}')
        # # 如果只有1个文档或者没有，直接返回跳过重排序
        if len(parent_docs) < 2:
            return parent_docs[:conf.CANDIDATE_M]
            # 如果有父文档，进行重排序
        if parent_docs:
            # 创建查询与文档内容的配对列表
            pairs = [[query, doc.page_content] for doc in parent_docs]
            # 使用 BGE-Reranker 计算每个配对的得分
            scores = self.reranker.predict(pairs)
            # print(f'scores--》{scores}')
            # 根据得分从高到低排序文档
            ranked_parent_docs = [doc for _, doc in sorted(zip(scores, parent_docs), reverse=True)]
        # 如果没有父文档，返回空列表
        # 如果没有父文档，返回空列表
        else:
            ranked_parent_docs = []

        # 返回前 m 个重排序后的文档
        return ranked_parent_docs[:conf.CANDIDATE_M]

    def _get_unique_parent_docs(self, sub_chunks):
        # 初始化集合，用于存储已处理的父块内容（去重）
        parent_contents = set()
        # 初始化列表，用于存储唯一父文档
        unique_docs = []
        # 遍历所有子块
        for chunk in sub_chunks:
            # 获取子块的父块内容，默认为子块内容
            parent_content = chunk.metadata.get("parent_content", chunk.page_content)
            # 检查父块内容是否非空且未重复
            if parent_content and parent_content not in parent_contents:
                # 创建新的 Document 对象，包含父块内容和元数据
                unique_docs.append(Document(page_content=parent_content, metadata=chunk.metadata))
                # 将父块内容添加到去重集合
                parent_contents.add(parent_content)
            # 返回去重后的父文档列表
        return unique_docs

    # 定义类似私有方法，从 Milvus 查询结果创建 Document 对象
    def _doc_from_hit(self, hit):
        # 创建并返回 Document 对象，填充内容和元数据
        return Document(
            page_content=hit.get("text"),
            metadata={
                "parent_id": hit.get("parent_id"),
                "parent_content": hit.get("parent_content"),
                "source": hit.get("source"),
                "timestamp": hit.get("timestamp")
            }
        )
    
    # ==================== 数据持久化相关方法 ====================
    
    def initialize_persistence_manager(self, db_path: str = None):
        """
        初始化数据持久化管理器
        
        Args:
            db_path: SQLite数据库文件路径
        """
        from rag_qa.core.data_persistence import DataPersistenceManager
        self.persistence_manager = DataPersistenceManager(
            milvus_client=self.client,
            collection_name=self.collection_name,
            db_path=db_path
        )
        self.logger.info("数据持久化管理器已初始化")
    
    def check_source_data_availability(self, directory_path: str, source: str):
        """
        检查指定数据源是否已有可用数据
        
        Args:
            directory_path: 数据源目录
            source: 数据源类别
            
        Returns:
            (是否已有可用数据, 需要重新处理的文件列表, 已有数据的文件列表)
        """
        if not hasattr(self, 'persistence_manager'):
            self.initialize_persistence_manager()
        
        return self.persistence_manager.check_data_availability(directory_path, source)
    
    def verify_data_integrity(self, directory_path: str, source: str):
        """
        验证数据完整性
        
        Args:
            directory_path: 数据源目录
            source: 数据源类别
            
        Returns:
            完整性检查结果
        """
        if not hasattr(self, 'persistence_manager'):
            self.initialize_persistence_manager()
        
        return self.persistence_manager.verify_data_integrity(directory_path, source)
    
    def update_file_status(self, file_path: str, source: str, chunk_count: int):
        """
        更新文件处理状态
        
        Args:
            file_path: 文件路径
            source: 数据源类别
            chunk_count: 该文件生成的chunk数量
        """
        if not hasattr(self, 'persistence_manager'):
            self.initialize_persistence_manager()
        
        self.persistence_manager.update_file_status(file_path, source, chunk_count)
    
    def batch_update_file_status(self, file_status_list: list):
        """
        批量更新文件处理状态
        
        Args:
            file_status_list: 文件状态列表
        """
        if not hasattr(self, 'persistence_manager'):
            self.initialize_persistence_manager()
        
        self.persistence_manager.batch_update_file_status(file_status_list)
    
    def clear_source_data(self, source: str):
        """
        清除指定source的数据
        
        Args:
            source: 数据源类别
        """
        if not hasattr(self, 'persistence_manager'):
            self.initialize_persistence_manager()
        
        self.persistence_manager.clear_source_data(source)
    
    def get_persistence_statistics(self):
        """
        获取数据持久化统计信息
        
        Returns:
            统计信息字典
        """
        if not hasattr(self, 'persistence_manager'):
            self.initialize_persistence_manager()
        
        return self.persistence_manager.get_statistics()
    
    def add_documents_with_persistence(self, documents, source: str, directory_path: str = None):
        """
        添加文档并记录持久化信息
        
        Args:
            documents: 文档列表
            source: 数据源类别
            directory_path: 数据源目录（用于统计）
        """
        if not hasattr(self, 'persistence_manager'):
            self.initialize_persistence_manager()
        
        # 添加文档
        self.add_documents(documents)
        
        # 按文件分组统计chunk数量
        file_chunk_counts = {}
        for doc in documents:
            file_path = doc.metadata.get("file_path", "unknown")
            if file_path not in file_chunk_counts:
                file_chunk_counts[file_path] = 0
            file_chunk_counts[file_path] += 1
        
        # 更新文件状态
        file_status_list = []
        for file_path, chunk_count in file_chunk_counts.items():
            if os.path.exists(file_path):
                from datetime import datetime
                import hashlib
                
                file_size = os.path.getsize(file_path)
                modified_time = datetime.fromtimestamp(os.path.getmtime(file_path)).isoformat()
                processed_time = datetime.now().isoformat()
                
                # 计算文件哈希
                sha256_hash = hashlib.sha256()
                try:
                    with open(file_path, "rb") as f:
                        for byte_block in iter(lambda: f.read(4096), b""):
                            sha256_hash.update(byte_block)
                    file_hash = sha256_hash.hexdigest()
                except Exception:
                    file_hash = ""
                
                file_status_list.append({
                    "file_path": file_path,
                    "file_hash": file_hash,
                    "file_size": file_size,
                    "modified_time": modified_time,
                    "source": source,
                    "processed_time": processed_time,
                    "chunk_count": chunk_count
                })
        
        if file_status_list:
            self.batch_update_file_status(file_status_list)
        
        self.logger.info(f"已完成 {source} 数据的持久化，共 {len(documents)} 个chunk")

if __name__ == "__main__":
    vector_store = VectorStore()
    # directory_path = '../../../data/ai_data'
    # print(f"embedding_function.dim--》{vector_store.embedding_function.dim}")
    # documents = process_documents(directory_path)
    # vector_store.add_documents(documents)
    query = "AI学科的课程内容是什么"
    results = vector_store.hybrid_search_with_rerank(query, source_filter='ai')
    print(f'results-->{results}')
    print(f'results-->{len(results)}')