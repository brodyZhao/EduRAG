import json
import re

input_file = r'c:\Users\86150\Desktop\NPU\rag\Edurag_smart_answer\edurag_smart_answer\data\classify_data\model_generic_5000.json'
output_file = r'c:\Users\86150\Desktop\NPU\rag\Edurag_smart_answer\edurag_smart_answer\data\classify_data\model_three_category.json'

print('=' * 60)
print('转换两类分类数据为三类分类数据')
print('=' * 60)

# 课程咨询关键词 - 用于判断是否为课程咨询
course_keywords = [
    '课程', '大纲', '安排', '学费', '老师', '教师', '教授',
    '课时', '周期', '报名', '优惠', '证书', '学历', '要求',
    '配置', '电脑', '就业', '前景', '教材', '教学点', '上课',
    '晚班', '线上', '线下', '项目', '小组', '合作', '分期',
    '贷款', '截止', '日期', '包含', '内容', '案例', '实战',
    '零基础', '入门', '进阶', '高级', '班'
]

# 专业知识关键词 - 用于判断是否为专业知识
professional_keywords = [
    '什么是', '解释', '区别', '如何', '怎样', '方法', '原理',
    '作用', '功能', '特点', '优势', '劣势', '流程', '步骤',
    '算法', '数据结构', '操作系统', '网络', '协议', '数据库',
    '编程', '代码', '写一个', '实现', '示例', '范例',
    '三大范式', 'TCP', 'UDP', 'HTTP', 'HTTPS', 'DNS', 'Docker',
    'GIL', '死锁', '调度', '进程', '线程', '栈', '队列',
    '二分查找', '冒泡排序', '敏捷开发', 'RESTful', 'API'
]

def classify_query(query, original_label):
    """
    将查询分类为三类：通用知识、专业知识、课程咨询
    """
    if original_label == '通用知识':
        return '通用知识'
    
    # 检查是否为课程咨询
    for keyword in course_keywords:
        if keyword in query:
            return '课程咨询'
    
    # 检查是否为专业知识
    for keyword in professional_keywords:
        if keyword in query:
            return '专业知识'
    
    # 默认：如果包含疑问词但不包含课程关键词，归为专业知识
    question_words = ['什么', '怎么', '如何', '为什么', '哪些', '哪个']
    for word in question_words:
        if word in query:
            return '专业知识'
    
    # 兜底：归为专业知识
    return '专业知识'

# 读取和转换数据
data = []
stats = {'通用知识': 0, '专业知识': 0, '课程咨询': 0}

with open(input_file, 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        original_label = item['label']
        new_label = classify_query(item['query'], original_label)
        item['label'] = new_label
        data.append(item)
        stats[new_label] += 1

# 写入新文件
with open(output_file, 'w', encoding='utf-8') as f:
    for item in data:
        f.write(json.dumps(item, ensure_ascii=False) + '\n')

print()
print('转换完成！')
print('=' * 60)
print('统计结果:')
for label, count in sorted(stats.items()):
    print('  {}: {} 条'.format(label, count))
print('总计: {} 条'.format(sum(stats.values())))
print()
print('输出文件: {}'.format(output_file))
print()
print('示例数据:')
for i, item in enumerate(data[:5], 1):
    print('  {}. {}: {}'.format(i, item['label'], item['query']))