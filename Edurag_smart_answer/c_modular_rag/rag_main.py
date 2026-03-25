# -*-coding:utf-8-*-
import os
import sys
# 获取当前文件所在目录的绝对路径
rag_qa_path  = os.path.dirname(os.path.abspath(__file__))
# print(f'current_dir--》{rag_qa_path }')
sys.path.insert(0, rag_qa_path)
core_path = os.path.join(rag_qa_path, 'core')
sys.path.insert(0, core_path)
# 获取根目录文件所在的绝对位置
project_root = os.path.dirname(rag_qa_path)
sys.path.insert(0, project_root)

from base import Config, logger
from rag_qa.core.document_processor import process_documents # 导入处理文档的函数
from rag_qa.core.vector_store import VectorStore
from rag_qa.core.rag_system import RAGSystem
from openai import OpenAI # 使用 OpenAI 接口
import ollama

conf = Config()

def main(query_mode=True, directory_path="data"):

    # 将 directory_path 转换为相对于项目根目录的绝对路径
    if not os.path.isabs(directory_path):
        directory_path = os.path.abspath(os.path.join(project_root, directory_path))

    #   初始化 DashScope API 客户端 (通过 OpenAI 接口)
    #   确保环境变量 DASHSCOPE_API_KEY 和 DASHSCOPE_BASE_URL 已设置
    try:

        client = OpenAI(api_key=conf.DASHSCOPE_API_KEY,
               base_url=conf.DASHSCOPE_BASE_URL)

    except Exception as e:
        logger.error(f"初始化 OpenAI 客户端失败 (请检查 API Key 和 Base URL): {e}")
        # 如果客户端初始化失败，可能无法继续，取决于模式
        if query_mode: # 查询模式下必须要有 LLM
             print("错误：无法初始化语言模型客户端，无法进入查询模式。")
             return
        # 数据处理模式可能不需要 LLM，可以继续，但最好记录错误
        client = None # 标记客户端不可用


    """# 定义 LLM 调用函数 (仅在需要时定义和使用)
    def call_dashscope(prompt):
        if not client: # 检查客户端是否可用
            logger.error("LLM 客户端未初始化，无法调用 call_dashscope")
            return f"错误: LLM客户端不可用"
        try:
            completion = client.chat.completions.create(
                model=conf.LLM_MODEL,
                messages=[
                    {"role": "system", "content": "你是一个有用的助手."},
                    {"role": "user", "content": prompt},
                ]
                # 可以添加 temperature 等参数
            )
            # print(f'completion--》{completion}')
            if completion.choices and completion.choices[0].message:
                 return completion.choices[0].message.content
            else:
                 logger.error("LLM API 调用返回无效响应或空消息")
                 return "错误: LLM返回无效响应"
        except Exception as e:
            logger.error(f"LLM API (call_dashscope) 调用失败: {e}")
            return f"错误: 调用LLM失败 - {e}"""

    def call_dashscope(prompt):
        result = "错误: LLM返回无效响应"
        try:
            response = ollama.chat(model='qwen2.5:7b',
                                   messages=[
                                       {"role": "system", "content": "你是一个有用的助手。"},
                                       {"role": "user", "content": prompt},
                                   ],
                                   options={
                                       "temperature": 0.5
                                   }
                                   )
            result = response['message']['content']

            # print(f'completion--》{completion}')
            if result != "错误: LLM返回无效响应":
                return result
            else:
                logger.error("LLM API 调用返回无效响应或空消息")
                return result
        except Exception as e:
            logger.error(f"LLM API (call_dashscope) 调用失败: {e}")
            return f"错误: 调用LLM失败 - {e}"

    # print(call_dashscope(prompt='你是谁'))
    # 初始化 VectorStore
    try:
        vector_store = VectorStore(
            collection_name=conf.MILVUS_COLLECTION_NAME,
            host=conf.MILVUS_HOST,
            port=conf.MILVUS_PORT,
            database=conf.MILVUS_DATABASE_NAME,
        )
    except Exception as e:
        logger.error(f"初始化 VectorStore 失败 (请检查 Milvus 连接配置): {e}")
        print("错误：无法连接到向量数据库，程序无法继续。")
        return
    # 根据模式执行不同操作
        # 根据模式执行不同操作
    if not query_mode:
        # --- 数据处理模式 ---
        logger.info("进入数据处理模式...")
        total_chunks_added = 0
        
        for source_dir in conf.VALID_SOURCES:
            dir_path = os.path.join(directory_path, f"{source_dir}_data")
            if os.path.exists(dir_path):
                logger.info(f"开始处理数据源: {source_dir}, 目录: {dir_path}")
                
                try:
                    # 检查数据是否已存在且未变化
                    has_available_data, needs_processing, already_processed = \
                        vector_store.check_source_data_availability(dir_path, source_dir)
                    
                    if has_available_data:
                        logger.info(f"✓ {source_dir} 数据已存在且未变化，跳过处理")
                        # 获取统计信息
                        stats = vector_store.get_persistence_statistics()
                        if source_dir in stats.get("sources", {}):
                            source_stats = stats["sources"][source_dir]
                            logger.info(f"  - 已处理文件数: {source_stats['files']}")
                            logger.info(f"  - 已有chunk数: {source_stats['chunks']}")
                        continue
                    
                    # 显示需要处理的文件
                    if already_processed:
                        logger.info(f"✓ {len(already_processed)} 个文件未变化，无需重新处理")
                    
                    if needs_processing:
                        logger.info(f"⚠️ {len(needs_processing)} 个文件需要处理或重新处理")
                        for f in needs_processing[:5]:  # 只显示前5个
                            logger.info(f"   - {os.path.basename(f)}")
                        if len(needs_processing) > 5:
                            logger.info(f"   ... 还有 {len(needs_processing) - 5} 个文件")
                        
                        # 清除旧数据（如果有变化）
                        if has_available_data is False and len(already_processed) > 0:
                            logger.info(f"清除 {source_dir} 的旧数据...")
                            vector_store.clear_source_data(source_dir)
                    else:
                        # 没有需要处理的文件，但数据库中可能没有数据
                        # 需要检查数据库
                        logger.info(f"检查 {source_dir} 数据库状态...")
                    
                    # 处理文档
                    logger.info(f"开始处理 {source_dir} 的文档...")
                    chunks = process_documents(
                        dir_path,
                        conf.PARENT_CHUNK_SIZE,
                        conf.CHILD_CHUNK_SIZE,
                        conf.CHUNK_OVERLAP,
                    )
                    
                    if chunks:
                        # 使用持久化方式添加文档
                        vector_store.add_documents_with_persistence(chunks, source_dir, dir_path)
                        total_chunks_added += len(chunks)
                        logger.info(f"✓ 成功处理 {source_dir}，添加了 {len(chunks)} 个文档块")
                    else:
                        logger.info(f"目录 {dir_path} 未发现有效文档或处理结果为空")
                
                except Exception as e:
                    logger.error(f"处理数据源 {source_dir} 时出错: {e}")
                    import traceback
                    traceback.print_exc()
            else:
                logger.warning(f"目录 {dir_path} 不存在，跳过处理")
        
        # 显示最终统计
        logger.info("=" * 60)
        logger.info("数据处理完成！")
        if total_chunks_added > 0:
            logger.info(f"本次共添加了 {total_chunks_added} 个新文档块")
        else:
            logger.info("所有数据都是最新的，无需重新处理")
        
        # 显示总体统计
        stats = vector_store.get_persistence_statistics()
        logger.info(f"总体统计:")
        logger.info(f"  - 总文件数: {stats.get('total_files', 0)}")
        logger.info(f"  - 总chunk数: {stats.get('total_chunks', 0)}")
        for source, source_stats in stats.get("sources", {}).items():
            logger.info(f"  - {source}: {source_stats['files']} 个文件, {source_stats['chunks']} 个chunks")
        logger.info("=" * 60)
    else:
        # --- 交互式查询模式 ---
        if not client: # 再次检查 LLM 客户端是否必须且可用
            print("错误：查询模式需要语言模型客户端，但初始化失败。")
            return

        logger.info("进入交互式查询模式...")
        try:
            rag_system = RAGSystem(vector_store, call_dashscope)
        except Exception as e:
             logger.error(f"初始化 RAGSystem 失败: {e}")
             print("错误：无法初始化 RAG 系统，无法进入查询模式。")
             return

        valid_sources = conf.VALID_SOURCES
        print("\n欢迎使用 EduRAG 交互式查询系统！")
        print(f"支持的学科类别：{valid_sources}")
        print("输入您的问题，或输入 'exit' 退出。")
        while True:
            query = input("\n请输入您的问题：")
            if query.lower() == "exit":
                logger.info("用户退出查询模式")
                print("再见！")
                break

            source_filter_input = input(f"请输入学科类别 ({'/'.join(valid_sources)}) (直接回车默认不过滤)：").strip()
            source_filter = None  # 默认不过滤
            # print(f'source_filter_input-->{source_filter_input}')
            # print(f'source_filter-->{source_filter}')
            if source_filter_input:
                if source_filter_input in valid_sources:
                    source_filter = source_filter_input
                    logger.info(f"用户选择了学科过滤: {source_filter}")
                else:
                    logger.warning(
                        f"无效的学科类别 '{source_filter_input}'，将不过滤"
                    )
                    print(f"提示：输入的学科 '{source_filter_input}' 无效，将不过滤。")

            try:
                print("正在生成答案，请稍候...")
                answer = rag_system.generate_answer(query, source_filter=source_filter)
                print("-" * 30)
                print(f"问题: {query}")
                print(f"回答: {answer}")
                print("-" * 30)
            except Exception as e:
                import traceback
                traceback.print_exc()
                logger.error(f"处理查询 '{query}' 时失败: {str(e)}")
                print(f"抱歉，处理您的问题时遇到了错误，请稍后重试或联系管理员。\n")

if __name__ == '__main__':
    main(query_mode=False, directory_path="data")
    main(query_mode=True)
    # 或者通过命令行参数控制
    """import argparse
    parser = argparse.ArgumentParser(description="EduRAG System Main Entry Point")
    parser.add_argument('--data-processing', action='store_true', help='Run in data processing mode instead of query mode.')
    parser.add_argument('--data-dir', type=str, default='./data', help='Path to the data directory.')
    args = parser.parse_args()
    main(query_mode=(not args.data_processing), directory_path=args.data_dir)"""