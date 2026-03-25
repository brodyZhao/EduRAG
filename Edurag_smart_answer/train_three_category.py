# -*- coding:utf-8 -*-
"""
三类分类模型重新训练脚本
使用新的三类分类数据集训练BERT分类器
"""
import sys
import os

# 获取项目根目录（当前脚本所在目录就是项目根目录）
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = current_dir
sys.path.insert(0, project_root)

from c_modular_rag.rag_qa.core.query_classifier import QueryClassifier

print('=' * 60)
print('三类分类模型重新训练')
print('=' * 60)
print()

# 训练数据文件路径
data_file = os.path.join(project_root, 'data', 'classify_data', 'model_three_category.json')

print('训练数据文件:', data_file)
print()

# 检查数据文件是否存在
if not os.path.exists(data_file):
    print('❌ 错误：训练数据文件不存在！')
    sys.exit(1)

print('✅ 数据文件存在，开始训练...')
print()

# 初始化分类器
classifier = QueryClassifier()

# 开始训练
try:
    classifier.train_model(data_file=data_file)
    print()
    print('=' * 60)
    print('✅ 训练完成！')
    print('=' * 60)
    print()
    print('模型已保存至: models/bert_query_classifier_new')
    print()
    print('您可以重命名该文件夹为 bert_query_classifier 来使用新模型')
except Exception as e:
    print()
    print('=' * 60)
    print('❌ 训练失败！')
    print('=' * 60)
    print('错误信息:', str(e))
    import traceback
    traceback.print_exc()