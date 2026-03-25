# -*-coding:utf-8-*-
from pymilvus import MilvusClient,DataType


def getConnection():
    client = MilvusClient(uri="http://localhost:19530")
    return client

def createDataBase():
    client = getConnection()
    databases = client.list_databases()
    print(databases)
    if "test" not in databases:
        client.create_database(db_name="test")
    else:
        client.using_database(db_name='test')


def createCollection():
    client = getConnection()
    client.using_database(db_name='test')
    #定义schema
    ## 注意：在定义集合 Schema 时，enable_dynamic_field=True 使得您可以插入未定义的字段。一般动态字段以 JSON 格式存储，通常命名为 $meta。在插入数据时，所有未定义的字段及其值将被保存为键值对。
    ## 在定义集合 Schema 时，auto_id=True 可以对主键自动增长id。
    schema = client.create_schema(auto_id=False, enable_dynamic_field=True)
    # 添加字段
    # is_primary=True,意味着当前的字段为主键
    schema.add_field(field_name='id', datatype=DataType.INT64, is_primary=True)
    schema.add_field(field_name='vector', datatype=DataType.FLOAT_VECTOR, dim=5)
    schema.add_field(field_name='scalar', datatype=DataType.VARCHAR, max_length=256, description="标量字段")

    # 创建一个集合（表）
    client.create_collection(collection_name="demo_v1", schema=schema)
    # 添加索引
    prepare_indexs = client.prepare_index_params()
    prepare_indexs.add_index(field_name='vector', index_type='', metric_type='COSINE', index_name='vector_index')
    client.create_index(collection_name='demo_v1', index_params=prepare_indexs)
    # 查看索引信息
    res = client.list_indexes(collection_name='demo_v1')
    print(f'索引信息--》{res}')
    res1 = client.describe_index(collection_name='demo_v1', index_name="vector_index")
    print(f'索引的详细信息：--》{res1}')
    # 判断集合是否加载:默认：{'state': <LoadState: NotLoad>}
    print(client.get_load_state(collection_name="demo_v1"))
    # {'state': <LoadState: Loaded>}
    client.load_collection(collection_name='demo_v1')
    print(client.get_load_state(collection_name="demo_v1"))
    # 如果想删除索引，一定要释放集合
    client.release_collection(collection_name='demo_v1')
    print(client.get_load_state(collection_name="demo_v1"))
    #删除索引
    client.drop_index(collection_name="demo_v1", index_name="vector_index")
    # 索引标量字段
    prepare_indexs.add_index(field_name='scalar', index_type='', index_name='scalar_index')
    client.create_index(collection_name='demo_v1', index_params=prepare_indexs)
    print(client.list_indexes(collection_name='demo_v1'))

def insertData():
    client = getConnection()
    client.using_database(db_name='test')
    client.create_collection(collection_name='demo_v2', dimension=5, metric_type='IP')
    data = [
        {"id": 0, "vector": [0.3580376395471989, -0.6023495712049978, 0.18414012509913835, -0.26286205330961354,
                             0.9029438446296592], "color": "pink_8682"},
        {"id": 1, "vector": [0.19886812562848388, 0.06023560599112088, 0.6976963061752597, 0.2614474506242501,
                             0.838729485096104], "color": "red_7025"},
        {"id": 2, "vector": [0.43742130801983836, -0.5597502546264526, 0.6457887650909682, 0.7894058910881185,
                             0.20785793220625592], "color": "orange_6781"},
        {"id": 3, "vector": [0.3172005263489739, 0.9719044792798428, -0.36981146090600725, -0.4860894583077995,
                             0.95791889146345], "color": "pink_9298"},
        {"id": 4, "vector": [0.4452349528804562, -0.8757026943054742, 0.8220779437047674, 0.46406290649483184,
                             0.30337481143159106], "color": "red_4794"},
        {"id": 5, "vector": [0.985825131989184, -0.8144651566660419, 0.6299267002202009, 0.1206906911183383,
                             -0.1446277761879955], "color": "yellow_4222"},
        {"id": 6, "vector": [0.8371977790571115, -0.015764369584852833, -0.31062937026679327, -0.562666951622192,
                             -0.8984947637863987], "color": "red_9392"},
        {"id": 7, "vector": [-0.33445148015177995, -0.2567135004164067, 0.8987539745369246, 0.9402995886420709,
                             0.5378064918413052], "color": "grey_8510"},
        {"id": 8, "vector": [0.39524717779832685, 0.4000257286739164, -0.5890507376891594, -0.8650502298996872,
                             -0.6140360785406336], "color": "white_9381"},
        {"id": 9, "vector": [0.5718280481994695, 0.24070317428066512, -0.3737913482606834, -0.06726932177492717,
                             -0.6980531615588608], "color": "purple_4976"}
    ]
    # 插入数据
    client.insert(collection_name='demo_v2', data=data)
    # upsert:去重，保留一个不重复的样本；也可以添加新的数据
    client.upsert(collection_name='demo_v2', data=data)

def insertDataToPatition():
    client = getConnection()
    client.using_database(db_name='test')
    client.create_partition(collection_name='demo_v2', partition_name="partitionA")
    data = [
        {"id": 10, "vector": [-0.5570353903748935, -0.8997887893201304, -0.7123782431855732, -0.6298990746450119,
                              0.6699215060604258], "color": "red_1202"},
        {"id": 11, "vector": [0.6319019033373907, 0.6821488267878275, 0.8552303045704168, 0.36929791364943054,
                              -0.14152860714878068], "color": "blue_4150"},
        {"id": 12, "vector": [0.9483947484855766, -0.32294203351925344, 0.9759290319978025, 0.8262982148666174,
                              -0.8351194181285713], "color": "orange_4590"},
        {"id": 13, "vector": [-0.5449109892498731, 0.043511240563786524, -0.25105249484790804, -0.012030655265886425,
                              -0.0010987671273892108], "color": "pink_9619"},
        {"id": 14, "vector": [0.6603339372951424, -0.10866551787442225, -0.9435597754324891, 0.8230244263466688,
                              -0.7986720938400362], "color": "orange_4863"},
        {"id": 15, "vector": [-0.8825129181091456, -0.9204557711667729, -0.935350065513425, 0.5484069690287079,
                              0.24448151140671204], "color": "orange_7984"},
        {"id": 16, "vector": [0.6285586391568163, 0.5389064528263487, -0.3163366239905099, 0.22036279378888013,
                              0.15077052220816167], "color": "blue_9010"},
        {"id": 17, "vector": [-0.20151825016059233, -0.905239387635804, 0.6749305353372479, -0.7324272081377843,
                              -0.33007998971889263], "color": "blue_4521"},
        {"id": 18, "vector": [0.2432286610792349, 0.01785636564206139, -0.651356982731391, -0.35848148851027895,
                              -0.7387383128324057], "color": "orange_2529"},
        {"id": 19, "vector": [0.055512329053363674, 0.7100266349039421, 0.4956956543575197, 0.24541352586717702,
                              0.4209030729923515], "color": "red_9437"}
    ]
    #向分区中添加数据
    client.upsert(collection_name='demo_v2', data=data, partition_name="partitionA")
    client.upsert(collection_name='demo_v2', data=data)

def getPartitions():
    client = getConnection()
    client.using_database(db_name='test')
    res = client.list_partitions(collection_name="demo_v2")
    print(res)

def deleteData():
    client = getConnection()
    client.using_database(db_name='test')
    #按照过滤器删除；如果不指定分区，默认情况下会在整个集合中进行删除
    res = client.delete(collection_name='demo_v2', filter='id in [12, 5, 6]')
    print(res)
    #按照id进行删除；指定分区删除数据
    res = client.delete(collection_name='demo_v2', ids=[13, 5], partition_name='partitionA')
    print(res)

def getData():
    client = getConnection()
    client.using_database(db_name='test')
    # todo:1 .单一向量查询
    result1 = client.search(collection_name='demo_v2',
                              data=[[0.19886812562848388, 0.06023560599112088, 0.6976963061752597, 0.2614474506242501, 0.838729485096104]],
                              limit=2,
                              search_params={"metric_type": "IP"},
                              output_fields=['id', "vector", "color"])
    print(f'result1-->{result1}')
    # todo: 2. 批量向量搜索
    res2 = client.search(collection_name='demo_v2',
                          data=[[0.19886812562848388, 0.06023560599112088, 0.6976963061752597, 0.2614474506242501, 0.838729485096104],
                                [0.3172005263489739, 0.9719044792798428, -0.36981146090600725, -0.4860894583077995, 0.95791889146345]],
                          limit=2,
                          search_params={"metric_type": "IP"},
                          output_fields=["id", 'vector']) # search_params是在查询时执行距离计算方式，如果定义索引的时候，已经制定了方式可以不写
    print(f'result2-->{res2}')
    #todo: 3. 分区搜索
    #要进行分区搜索，只需在搜索请求的 partition_names 中包含目标分区的名称即可。这指定search操作仅考虑指定分区内的向量。
    res3 = client.search(
          collection_name="demo_v2",
          data=[[0.02174828545444263, 0.058611125483182924, 0.6168633415965343, -0.7944160935612321, 0.5554828317581426]],
          limit=5,
          search_params={"metric_type": "IP"},
          partition_names=["partitionA"]  # 这里指定搜索的分区
      )
    print(f'result3-->{res3}')

    #限定搜索结果中应该包含哪些字段
    res4 = client.search(
          collection_name="demo_v2",
          data=[[0.3580376395471989, -0.6023495712049978, 0.18414012509913835, -0.26286205330961354, 0.9029438446296592]],
          limit=5,
          search_params={"metric_type": "IP", "params": {}},
          output_fields=['vector', "color"]  # 返回定义的字段
      )
    print(f'result4-->{res4}')

    #模糊匹配
    res5 = client.search(
          collection_name="demo_v2",
          data=[[0.3580376395471989, -0.6023495712049978, 0.18414012509913835, -0.26286205330961354, 0.9029438446296592]],
          limit=5,
          search_params={"metric_type": "IP", "params": {}},
          output_fields=["color"],
          filter='color like "red%"'
      )
    print(f'result5-->{res5}')

    #添加搜索参数
    search_params = {
        "metric_type": "IP",
        "params": {
            "radius": 0.8,  # 搜索圆的半径
            "range_filter": 1  # 范围过滤器，用于过滤出不在搜索圆内的向量。
        }
    }
    # "radius": 0.8,   "range_filter": 1 本质在这里就是一个范围约束[0.8, 1]

    res6 = client.search(
        collection_name="demo_v2",
        data=[[0.3580376395471989, -0.6023495712049978, 0.18414012509913835, -0.26286205330961354, 0.9029438446296592]],
        limit=6,  # 返回的搜索结果最大数量
        search_params=search_params,
        output_fields=["color"],
    )
    print(f'result6-->{res6}')

def showDataBases():
    client = getConnection()
    databases = client.list_databases()
    print(databases)

def showCollections(dbName,collectionName):
    client = getConnection()
    client.using_database(db_name=dbName)
    collections = client.list_collections()
    print(collections)




def deleteDataBase():
    client = getConnection()
    client.using_database(db_name='test')
    client.release_collection(collection_name='demo_v1')
    client.release_collection(collection_name='demo_v2')
    client.drop_index(collection_name="demo_v1", index_name="vector_index")
    client.drop_index(collection_name="demo_v2", index_name="vector_index")
    client.drop_collection(collection_name='demo_v1')
    client.drop_collection(collection_name='demo_v2')
    client.drop_database(
        db_name="test"
    )



if __name__ == '__main__':
    # dbName = 'test'
    # collectionName = 'demo_v1'
    # showDataBases()
    # showCollections(dbName, collectionName)

    createDataBase()
    # createCollection()
    # insertData()
    # insertDataToPatition()
    # getPartitions()
    # deleteData()
    # getData()
    # deleteDataBase()