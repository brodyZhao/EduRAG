# -*- coding:utf-8 -*-
"""
数据持久化管理器 - 实现文本处理结果的持久化存储和加载
使用 SQLite 存储文件状态信息（更适合元数据存储）
"""
import os
import sys
import sqlite3
import hashlib
from datetime import datetime
from typing import List, Dict, Optional, Tuple
from pymilvus import MilvusClient

# 获取当前文件所在目录的绝对路径
current_dir = os.path.dirname(os.path.abspath(__file__))
rag_qa_path = os.path.dirname(current_dir)
sys.path.insert(0, rag_qa_path)
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.insert(0, project_root)

from base import logger, Config

conf = Config()


class DataPersistenceManager:
    """
    数据持久化管理器
    
    功能：
    1. 检查Milvus中是否已有处理好的数据
    2. 记录数据源文件的状态（哈希值、修改时间）
    3. 提供数据完整性校验
    4. 管理数据版本信息
    """
    
    def __init__(self, 
                 milvus_client: MilvusClient,
                 collection_name: str = conf.MILVUS_COLLECTION_NAME,
                 db_path: str = None):
        """
        初始化数据持久化管理器
        
        Args:
            milvus_client: Milvus客户端实例
            collection_name: 主数据集合名称
            db_path: SQLite数据库文件路径，默认在项目根目录的data目录下
        """
        self.client = milvus_client
        self.collection_name = collection_name
        self.logger = logger
        
        # 确定SQLite数据库路径
        if db_path is None:
            data_dir = os.path.join(project_root, 'data')
            os.makedirs(data_dir, exist_ok=True)
            self.db_path = os.path.join(data_dir, 'data_persistence.db')
        else:
            self.db_path = db_path
        
        # 初始化SQLite数据库
        self._init_sqlite_database()
    
    def _init_sqlite_database(self):
        """初始化SQLite数据库和表结构"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # 创建文件状态表
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS file_status (
                    file_path TEXT PRIMARY KEY,
                    file_hash TEXT,
                    file_size INTEGER,
                    modified_time TEXT,
                    source TEXT,
                    processed_time TEXT,
                    chunk_count INTEGER
                )
            ''')
            
            # 创建索引
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_source ON file_status(source)')
            
            conn.commit()
            conn.close()
            self.logger.info(f"SQLite数据库已初始化: {self.db_path}")
        except Exception as e:
            self.logger.error(f"初始化SQLite数据库失败: {e}")
            raise
    
    def _get_connection(self):
        """获取数据库连接"""
        return sqlite3.connect(self.db_path)
    
    def compute_file_hash(self, file_path: str) -> str:
        """
        计算文件的哈希值（SHA-256）
        
        Args:
            file_path: 文件路径
            
        Returns:
            文件哈希值
        """
        sha256_hash = hashlib.sha256()
        try:
            with open(file_path, "rb") as f:
                for byte_block in iter(lambda: f.read(4096), b""):
                    sha256_hash.update(byte_block)
            return sha256_hash.hexdigest()
        except Exception as e:
            self.logger.warning(f"计算文件哈希失败 {file_path}: {e}")
            return ""
    
    def get_file_status(self, file_path: str) -> Optional[Dict]:
        """
        获取文件的处理状态
        
        Args:
            file_path: 文件路径
            
        Returns:
            文件状态信息，不存在则返回None
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute('SELECT * FROM file_status WHERE file_path = ?', (file_path,))
            row = cursor.fetchone()
            conn.close()
            
            if row:
                return {
                    "file_path": row[0],
                    "file_hash": row[1],
                    "file_size": row[2],
                    "modified_time": row[3],
                    "source": row[4],
                    "processed_time": row[5],
                    "chunk_count": row[6]
                }
            return None
        except Exception as e:
            self.logger.debug(f"获取文件状态失败 {file_path}: {e}")
            return None
    
    def is_file_changed(self, file_path: str) -> bool:
        """
        检查文件是否发生变化
        
        Args:
            file_path: 文件路径
            
        Returns:
            文件是否发生变化
        """
        if not os.path.exists(file_path):
            return True
        
        status = self.get_file_status(file_path)
        if not status:
            return True
        
        # 检查文件大小和修改时间
        current_size = os.path.getsize(file_path)
        current_mtime = datetime.fromtimestamp(os.path.getmtime(file_path)).isoformat()
        
        if status.get("file_size") != current_size:
            return True
        
        # 重新计算哈希值进行更精确的比较
        current_hash = self.compute_file_hash(file_path)
        if current_hash and status.get("file_hash") != current_hash:
            return True
        
        return False
    
    def get_directory_files(self, directory_path: str) -> List[str]:
        """
        获取目录下所有支持的文件
        
        Args:
            directory_path: 目录路径
            
        Returns:
            文件路径列表
        """
        supported_extensions = {'.txt', '.pdf', '.docx', '.ppt', '.pptx', '.jpg', '.png', '.md'}
        files = []
        
        for root, _, filenames in os.walk(directory_path):
            for filename in filenames:
                ext = os.path.splitext(filename)[1].lower()
                if ext in supported_extensions:
                    files.append(os.path.join(root, filename))
        
        return files
    
    def check_data_availability(self, directory_path: str, source: str) -> Tuple[bool, List[str], List[str]]:
        """
        检查数据源的可用性
        
        Args:
            directory_path: 数据源目录
            source: 数据源类别
            
        Returns:
            (是否已有可用数据, 需要重新处理的文件列表, 已有数据的文件列表)
        """
        all_files = self.get_directory_files(directory_path)
        
        if not all_files:
            return False, [], []
        
        needs_processing = []
        already_processed = []
        
        # 检查每个文件的状态
        for file_path in all_files:
            if self.is_file_changed(file_path):
                needs_processing.append(file_path)
            else:
                already_processed.append(file_path)
        
        # 检查主集合中是否有该source的数据
        try:
            # 简单查询：检查是否有该source的数据
            filter_expr = f'source == "{source}"'
            res = self.client.query(
                collection_name=self.collection_name,
                filter=filter_expr,
                limit=1,
                output_fields=["id"]
            )
            has_data_in_collection = len(res) > 0
        except Exception as e:
            self.logger.warning(f"查询主集合失败: {e}")
            has_data_in_collection = False
        
        # 判断是否有可用数据
        has_available_data = has_data_in_collection and len(needs_processing) == 0
        
        return has_available_data, needs_processing, already_processed
    
    def update_file_status(self, file_path: str, source: str, chunk_count: int):
        """
        更新文件处理状态
        
        Args:
            file_path: 文件路径
            source: 数据源类别
            chunk_count: 该文件生成的chunk数量
        """
        try:
            file_size = os.path.getsize(file_path)
            file_hash = self.compute_file_hash(file_path)
            modified_time = datetime.fromtimestamp(os.path.getmtime(file_path)).isoformat()
            processed_time = datetime.now().isoformat()
            
            conn = self._get_connection()
            cursor = conn.cursor()
            
            # 使用INSERT OR REPLACE，不存在则插入，存在则更新
            cursor.execute('''
                INSERT OR REPLACE INTO file_status 
                (file_path, file_hash, file_size, modified_time, source, processed_time, chunk_count)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (file_path, file_hash, file_size, modified_time, source, processed_time, chunk_count))
            
            conn.commit()
            conn.close()
            self.logger.info(f"已更新文件状态: {file_path}, chunks: {chunk_count}")
        except Exception as e:
            self.logger.error(f"更新文件状态失败 {file_path}: {e}")
    
    def batch_update_file_status(self, file_status_list: List[Dict]):
        """
        批量更新文件处理状态
        
        Args:
            file_status_list: 文件状态列表
        """
        if not file_status_list:
            return
        
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            for status in file_status_list:
                cursor.execute('''
                    INSERT OR REPLACE INTO file_status 
                    (file_path, file_hash, file_size, modified_time, source, processed_time, chunk_count)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                ''', (
                    status["file_path"],
                    status["file_hash"],
                    status["file_size"],
                    status["modified_time"],
                    status["source"],
                    status["processed_time"],
                    status["chunk_count"]
                ))
            
            conn.commit()
            conn.close()
            self.logger.info(f"已批量更新 {len(file_status_list)} 个文件状态")
        except Exception as e:
            self.logger.error(f"批量更新文件状态失败: {e}")
    
    def verify_data_integrity(self, directory_path: str, source: str) -> Dict:
        """
        验证数据完整性
        
        Args:
            directory_path: 数据源目录
            source: 数据源类别
            
        Returns:
            完整性检查结果
        """
        result = {
            "source": source,
            "directory": directory_path,
            "is_complete": True,
            "missing_files": [],
            "changed_files": [],
            "total_expected_chunks": 0,
            "actual_chunks_in_db": 0
        }
        
        all_files = self.get_directory_files(directory_path)
        
        # 检查每个文件
        for file_path in all_files:
            status = self.get_file_status(file_path)
            if not status:
                result["missing_files"].append(file_path)
                result["is_complete"] = False
            elif self.is_file_changed(file_path):
                result["changed_files"].append(file_path)
                result["is_complete"] = False
            else:
                result["total_expected_chunks"] += status.get("chunk_count", 0)
        
        # 检查数据库中的实际chunk数量
        try:
            filter_expr = f'source == "{source}"'
            res = self.client.query(
                collection_name=self.collection_name,
                filter=filter_expr,
                output_fields=["count(*)"]
            )
            if res and len(res) > 0:
                result["actual_chunks_in_db"] = res[0].get("count(*)", 0)
        except Exception as e:
            self.logger.warning(f"查询chunk数量失败: {e}")
        
        return result
    
    def clear_source_data(self, source: str):
        """
        清除指定source的数据（包括主数据和状态数据）
        
        Args:
            source: 数据源类别
        """
        try:
            # 清除主集合中的数据
            filter_expr = f'source == "{source}"'
            self.client.delete(
                collection_name=self.collection_name,
                filter=filter_expr
            )
            self.logger.info(f"已清除主集合中 {source} 的数据")
            
            # 清除SQLite中的状态数据
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute('DELETE FROM file_status WHERE source = ?', (source,))
            conn.commit()
            conn.close()
            self.logger.info(f"已清除SQLite中 {source} 的状态数据")
        except Exception as e:
            self.logger.error(f"清除数据失败 {source}: {e}")
            raise
    
    def get_statistics(self) -> Dict:
        """
        获取数据统计信息
        
        Returns:
            统计信息字典
        """
        stats = {
            "total_files": 0,
            "total_chunks": 0,
            "sources": {}
        }
        
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute('SELECT file_path, source, chunk_count FROM file_status')
            rows = cursor.fetchall()
            conn.close()
            
            stats["total_files"] = len(rows)
            
            for row in rows:
                file_path, source, chunk_count = row
                
                if source not in stats["sources"]:
                    stats["sources"][source] = {"files": 0, "chunks": 0}
                
                stats["sources"][source]["files"] += 1
                stats["sources"][source]["chunks"] += chunk_count
                stats["total_chunks"] += chunk_count
            
        except Exception as e:
            self.logger.warning(f"获取统计信息失败: {e}")
        
        return stats
