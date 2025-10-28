package org.dx.milvustest;

import io.milvus.v2.client.MilvusClientV2;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.LoadCollectionReq;
import io.milvus.v2.service.collection.request.ReleaseCollectionReq;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.data.BaseVector;
import io.milvus.v2.service.vector.request.data.FloatVec;
import io.milvus.v2.service.vector.response.SearchResp;
import jakarta.annotation.Resource;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.test.context.SpringBootTest;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

@SpringBootTest
public class QueryDataTests {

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

    // 工具方法：将float数组转为List<Float>（适配Milvus字段类型）
    private List<Float> toFloatList(float[] a) {
        List<Float> list = new ArrayList<>(a.length);
        for (float v : a)
            list.add(v);
        return list;
    }


    public void loadCollectionToMemory() throws InterruptedException {
        // 加载集合到内存：检索前必须执行
        client.loadCollection(LoadCollectionReq.builder()
                .collectionName(collection)
                .build());

        System.out.println("集合已加载到内存: " + collection);
    }


    @Test
    void testSearch() throws InterruptedException {
        // 待检索的查询向量（模拟一张“猫”的图像向量）
        final float[] queryVector = new float[]{0.15f, 0.25f, 0.35f, 0.45f, 0.55f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        client.useDatabase(database);

        loadCollectionToMemory();

        // 构建查询向量：转为Milvus支持的FloatVec类型
        List<BaseVector> queryVectors = List.of(new FloatVec(queryVector));

        // 构建检索请求：配置核心参数
        SearchReq searchReq = SearchReq.builder()
                .collectionName(collection) // 目标集合
                .annsField("img_vector")    // 检索的向量字段
                .metricType(IndexParam.MetricType.L2) // 相似度计算方式（与索引一致）
                .data(queryVectors)         // 查询向量列表（本文仅1条）
                .limit(3)                   // TopK：返回前3条最相似结果
                .searchParams(Map.of("nprobe", 10)) // 检索参数：nprobe越大精度越高（默认10）
                .outputFields(List.of("label")) // 需返回的标量字段（如标签）
                .build();

        // 4. 执行检索并获取结果
        SearchResp resp = client.search(searchReq);

        // 5. 解析检索结果：遍历输出ID、距离、标签
        List<List<SearchResp.SearchResult>> results = resp.getSearchResults();
        for (List<SearchResp.SearchResult> perQueryResult : results) {
            for (SearchResp.SearchResult result : perQueryResult) {
                Object imgId = result.getId(); // 图像主键（autoID生成）
                Float distance = result.getScore(); // L2距离（越小越相似）
                Map<String, Object> fields = result.getEntity(); // 标量字段（如label）
                System.out.printf("ID:%s 距离:%.3f 标签:%s%n",
                        imgId, distance, fields.get("label"));
            }
        }

        // 6. 检索完成后释放集合内存（可选：避免占用过多内存）
        client.releaseCollection(ReleaseCollectionReq.builder()
                .collectionName(collection)
                .build());

        client.close();
        System.out.println("Milvus客户端已关闭，资源清理完成");


    }

}
