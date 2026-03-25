from pymilvus import MilvusClient, DataType


def getConnection():
    clent = MilvusClient(uri="http://localhost:19530")
    return clent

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
    schema = client.create_schema(auto_id=False, enable_dynamic_field=True)
    schema.add_field(field_name='id', datatype=DataType.INT64, is_primary=True)
    schema.add_field(field_name='vector', datatype=DataType.FLOAT_VECTOR, dim=5)
    schema.add_field(field_name='scalar', datatype=DataType.VARCHAR, max_length=256, description="标量字段")

    client.create_collection(collection_name="demo_v1", schema=schema)
    #添加索引
    prepare_indexs = client.prepare_index_params()
    prepare_indexs.add_index(field_name='vector', index_type='', metric_type='COSINE', index_name='vector_index')
    client.create_index(collection_name='demo_v1', index_params=prepare_indexs)
    # #查看索引
    # res = client.list_indexes(collection_name='demo_v1')
    # print(f'索引信息--》{res}')
    # res1 = client.describe_index(collection_name='demo_v1', index_name="vector_index")
    # print(f'索引的详细信息：--》{res1}')
    # #判断集合是否加载:默认：{'state': <LoadState: NotLoad>}
    # print(client.get_load_state(collection_name="demo_v1"))
    # client.load_collection(collection_name="demo_v1")
    # print(client.get_load_state(collection_name="demo_v1"))
    # #如果要删除索引 一定要释放集合
    # client.release_collection(collection_name="demo_v1")
    # print(client.get_load_state(collection_name="demo_v1"))
    # #删除索引
    # client.drop_index(collection_name="demo_v1", index_name="vector_index")
    # print(client.list_indexes(collection_name='demo_v1'))
    # #索引标量字段
    # prepare_indexs.add_index(field_name='scalar', index_type='', index_name='scalar_index')
    # client.create_index(collection_name='demo_V1',index_params=prepare_indexs)
    # print(client.list_indexes(collection_name='demo_v1'))

def insertData():
    client = getConnection()
    client.using_database(db_name='test')
    client.create_collection(collection_name='demo_v2', dimension=5, metric_type='IP')
    data = [{"id": 0, "vector": [0.3580376395471989, -0.6023495712049978, 0.18414012509913835, -0.26286205330961354,
                             0.9029438446296592], "color": "pink_8682"}]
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
    res = client.delete(collection_name='demo_v2', filter='id in [1,2,3]')
    print(res)
    #按照id进行删除；指定分区删除数据
    res = client.delete(collection_name='demo_v2', ids=[13, 5], partition_name='partitionA')
    print(res)


if __name__ == '__main__':
    createDataBase()
    createCollection()
    insertData()
    insertDataToPatition()
    getPartitions()
    deleteData()