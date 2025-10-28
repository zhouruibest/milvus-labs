package org.dx.milvustest;

import com.google.gson.Gson;
import com.google.gson.JsonObject;
import io.milvus.v2.client.MilvusClientV2;
import io.milvus.v2.service.vector.request.InsertReq;
import jakarta.annotation.Resource;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.test.context.SpringBootTest;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

@SpringBootTest
public class InsertDataTests {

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


    @Test
    void testInsert() throws InterruptedException {
        client.useDatabase(database);

        // 准备测试数据：5条图像向量 + 对应标签
        List<float[]> vectors = List.of(
                new float[]{0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 3.0f, 0.0f, 0.0f, 0.0f, 0.0f}, // 标签0（猫）
                new float[]{0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 3.0f, 0.1f, 0.0f, 0.0f, 0.0f}, // 标签0（猫）
                new float[]{0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.0f, 0.5f, 0.0f, 0.0f, 0.0f}, // 标签1（狗）
                new float[]{0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.0f, 0.0f, 3.0f, 0.0f, 0.0f}, // 标签1（狗）
                new float[]{0.5f, 0.6f, 0.7f, 0.8f, 0.9f, 3.0f, 0.0f, 0.0f, 3.0f, 3.0f}  // 标签2（鸟）
        );
        List<Integer> labels = List.of(0, 0, 1, 1, 2);

        // 组装数据：转为Milvus支持的Map格式（key=字段名，value=字段值）
        List<Map<String, Object>> rows = new ArrayList<>();
        for (int i = 0; i < vectors.size(); i++) {
            Map<String, Object> row = new HashMap<>();
            row.put("img_vector", toFloatList(vectors.get(i))); // 向量字段
            row.put("label", labels.get(i)); // 标量字段（标签）
            // 主键img_id无需手动传入（autoID=true）
            rows.add(row);
        }

        // 转为JsonObject格式：Milvus SDK要求的入参类型
        Gson gson = new Gson();
        List<JsonObject> jsonObjects = rows.stream()
                .map(m -> gson.toJsonTree(m).getAsJsonObject())
                .toList();

        // 执行插入操作
        client.insert(InsertReq.builder()
                .collectionName(collection)
                .data(jsonObjects)
                .build());

        System.out.println("插入测试数据 5 行完成");
        // 关键注意点：Milvus 2.x默认开启自动flush，插入后无需手动调用（数据会定期落盘）

    }

}
