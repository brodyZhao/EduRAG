from c_modular_rag.rag_main import main
from c_modular_rag.base import Config
from pymilvus import MilvusClient
from c_modular_rag.rag_qa.edu_document_loaders import edu_docloader,edu_imgloader,edu_pdfloader,edu_pptloader
from c_modular_rag.rag_qa.edu_text_spliter import edu_chinese_recursive_text_splitter
from c_modular_rag.rag_qa.core import document_processor,vector_store,query_classifier,strategy_selector,prompts


def test_split():
    text_splitter = edu_chinese_recursive_text_splitter.ChineseRecursiveTextSplitter(
        keep_separator=True,
        is_separator_regex=True,
        chunk_size=150,
        chunk_overlap=10
    )

    ls = [
        '''午后的阳光总带着几分慵懒，透过窗棂，在书桌铺下一层暖融融的光晕。风从半开的窗缝溜进来，携着楼下草木的清香，轻轻翻动摊开的书页，字里行间都浸着松弛的暖意。案头的玻璃杯盛着温水，水汽袅袅，模糊了杯壁上淡淡的水珠，也温柔了眼底的疲惫。
            不必追赶时间的脚步，此刻只需静下来，听窗外偶尔掠过的鸟鸣，看光影在纸上缓缓移动，感受风拂过耳畔的温柔。生活的美好，从不是轰轰烈烈的奔赴，而是藏在这些细碎的瞬间里——一杯温热的水，一缕轻柔的风，一页耐人寻味的文字，一份不慌不忙的心境。
            日子平淡，却也藏着无限温柔，那些看似不起眼的片刻，拼凑起来，便是生活最动人的模样，治愈着每一个奔波忙碌的日常，也让我们在平凡中，遇见属于自己的小欢喜。'''
          ]

    for inum,text in enumerate(ls):
        chunks = text_splitter.split_text(text)
        for chunk in chunks:
            print(len(chunk),chunk)
            print('*' * 80)


if __name__ == '__main__':
    test_split()