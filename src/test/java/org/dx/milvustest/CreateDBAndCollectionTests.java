package org.dx.milvustest;

import io.milvus.v2.client.MilvusClientV2;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.DropCollectionReq;
import io.milvus.v2.service.database.request.CreateDatabaseReq;
import io.milvus.v2.service.collection.request.HasCollectionReq;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.collection.request.AddFieldReq;
import io.milvus.v2.service.index.request.CreateIndexReq;
import jakarta.annotation.Resource;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.test.context.SpringBootTest;
import io.milvus.v2.common.DataType;

import java.util.Map;
import java.util.List;

@SpringBootTest
public class CreateDBAndCollectionTests {

    @Value("${milvus.uri}")
    private String uri;

    @Value("${milvus.token}")
    private String token;

    @Value("${milvus.database}")
    private String database;

    @Value("${milvus.collection}")
    private String collection;

    @Value("${milvus.dimension}")
    private int dimension;

    @Resource
    private MilvusClientV2 client;

    /*
     * 测试创建数据库
     * 1. 连接到 Milvus 服务器
     * 2. 创建数据库
     */
    @Test
    void testCreateDatabase() throws InterruptedException {
        try {
            // 若已存在会抛出异常
            client.createDatabase(CreateDatabaseReq.builder().databaseName(database).build());
            System.out.println("create database succeed: " + database);
        } catch (Exception e) {
            if ((e.getMessage()).contains("database already exists")) {
                System.out.println("database already exists: " + database);
            } else {
                throw e;
            }
        }

        // 切换到目标数据库
        client.useDatabase(database);

    }

    @Test
    void testCreateCollection() throws InterruptedException {
        // 切换到目标数据库
        client.useDatabase(database);

        boolean exists = client.hasCollection(HasCollectionReq.builder().collectionName(collection).build());

        if (!exists) {
            // 创建集合Schema：定义字段结构
            CreateCollectionReq.CollectionSchema schema = client.createSchema();

            // 字段1：主键（img_id）- Int64类型，自动生成（autoID=true）
            schema.addField(AddFieldReq.builder()
                    .fieldName("img_id")
                    .dataType(DataType.Int64)
                    .isPrimaryKey(true)
                    .autoID(true)
                    .description("图像主键（自动生成）")
                    .build());

            // 字段2：向量字段（img_vector）- FloatVector类型
            schema.addField(AddFieldReq.builder()
                    .fieldName("img_vector")
                    .dataType(DataType.FloatVector)
                    .dimension(dimension)
                    .description("图像向量")
                    .build());

            // 字段3：标量字段（label）- Int64类型，用于标记图像类别（0=猫，1=狗，2=鸟）
            schema.addField(AddFieldReq.builder()
                    .fieldName("label")
                    .dataType(DataType.Int64)
                    .description("图像类别标签（0=猫，1=狗，2=鸟）")
                    .build());

            // 5. 创建集合：传入集合名和Schema
            client.createCollection(CreateCollectionReq.builder()
                    .collectionName(collection)
                    .collectionSchema(schema)
                    .build());

            System.out.println("create collection succeed: " + collection);
        } else {
            System.out.println("collection already exist: " + collection);
        }
    }

    @Test
    void testDeleteCollection() throws InterruptedException {

        client.useDatabase(database);

        boolean exists = client.hasCollection(HasCollectionReq.builder().collectionName(collection).build());

        if (exists) {
            DropCollectionReq dropCollectionReq = DropCollectionReq.builder()
                   .collectionName(collection)
                   .build();
            client.dropCollection(dropCollectionReq);

            System.out.println("delete collection succeed: " + collection);
        } else {
            System.out.println("not exists: " + collection);
        }
    }


    @Test
    void testCreateIndex() throws InterruptedException {

        client.useDatabase(database);

        // 向量字段img_vector创建索引
        IndexParam indexParam = IndexParam.builder()
                .fieldName("img_vector") // 索引关联的向量字段
                .indexType(IndexParam.IndexType.IVF_FLAT) // 索引类型
                .metricType(IndexParam.MetricType.L2)     // 相似度计算方式：L2距离
                .extraParams(Map.of("nlist", 128)) // 聚类数量：默认128，可按数据量调整
                .build();

        // 创建索引：传入集合名和索引参数
        client.createIndex(CreateIndexReq.builder()
                .collectionName(collection)
                .indexParams(List.of(indexParam))
                .build());

        System.out.println("索引创建成功: IVF_FLAT / L2 / nlist=128");
    }
}
