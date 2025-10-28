package org.dx.milvustest.config;

import io.milvus.v2.client.ConnectConfig;
import io.milvus.v2.client.MilvusClientV2;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

/**
 * Milvus客户端配置类：将MilvusClientV2注入Spring容器
 */
@Configuration
public class MilvusConfig {
    @Value("${milvus.uri}")
    private String uri;

    @Value("${milvus.token}")
    private String token;

    @Bean
    public MilvusClientV2 milvusClient() {
        // 构建连接配置：传入地址和鉴权令牌
        ConnectConfig config = ConnectConfig.builder().uri(uri).token(token).build();
        // 创建客户端实例并返回
        MilvusClientV2 client = new MilvusClientV2(config);
        return client;
    }
}