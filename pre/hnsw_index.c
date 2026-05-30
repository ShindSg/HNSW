#include "hnsw.h"

#define HNSW_MAGIC   0x484E5357UL  /* "HNSW" в ASCII */
#define HNSW_VERSION 1

/* Вспомогательные макросы чтобы не писать проверки вручную каждый раз */
#define WRITE(ptr, size)  \
    if (fwrite((ptr), (size), 1, f) != 1) { fclose(f); return HNSW_ERR_IO; }

#define READ(ptr, size)   \
    if (fread((ptr), (size), 1, f) != 1) { fclose(f); goto read_fail; }



HNSWIndex *hnsw_create(size_t dim, uint32_t M, uint32_t ef_construction, size_t max_elements, HNSWMetric metric, uint64_t seed) {
    if (dim == 0 || M == 0 || ef_construction == 0 || max_elements == 0) return NULL;
    
    HNSWIndex *index = (HNSWIndex *)calloc(1, sizeof(HNSWIndex));
    if (!index) return NULL;

    hnsw_stats_reset(index);
    index->entry_point = HNSW_NO_NODE;
    index->alive_count = 0;
    index->max_level = -1;
    index->node_count = 0;
    
    HNSWConfig conf;
    conf.level_mult = 1.0f / logf((float)M);
    conf.ef_construction = ef_construction;
    conf.max_elements = max_elements;
    conf.random_seed = seed ? seed : 12345678ULL;
    conf.metric = metric;
    conf.M0 = 2 * M;
    conf.dim = dim;
    conf.M = M;
    index->config = conf;


    index->nodes = (HNSWNode *)calloc(max_elements, sizeof(HNSWNode));
    if (!index->nodes) goto fail;

    float *vec_buf = (float *)calloc(max_elements * dim, sizeof(float));
    if (!vec_buf) goto fail;

    for (size_t i = 0; i < max_elements; i++) {
        index->nodes[i].vector = vec_buf + i * dim;
    }
    index->vec_buf = vec_buf;

    return index;

fail:
    hnsw_free(index);
    return NULL;
}

void hnsw_free(HNSWIndex *index) {
    if (!index) return;

    free(index->vec_buf);
    for (size_t i = 0; i < index->node_count; i++) {
        if (index->nodes[i].levels) {
            for (int L = 0; L <= index->nodes[i].max_level; L++)
                free(index->nodes[i].levels[L].ids);
            free(index->nodes[i].levels);
        }
    }

    free(index->nodes);
    free(index->label_map.slots);
    free(index);
}

/**
 * сохранение индекса в бинарный файл.
 * 
 * @attention
 * 
 * Формат файла:
 * 
 * [4B magic] [4B version]
 * [HNSWConfig]
 * [8B node_count] [8B alive_count] [4B entry_point] [4B max_level]
 * 
 * Для каждого из node_count узлов:
 *   [8B label] [1B deleted] [4B max_level]
 *   [dim * 4B vector]
 *   Для каждого уровня 0..max_level:
 *     [4B count] [count * 4B ids]
 * 
 * @param index сохраняемый индекс
 * @param filepath путь к файлу
 * 
 * @return HNSW_OK или код ошибки
 */
HNSWError hnsw_save(const HNSWIndex *index, const char *filepath) {
    if (!index || !filepath) return HNSW_ERR_INVALID_ARG;

    FILE *f = fopen(filepath, "wb");
    if (!f) return HNSW_ERR_IO;

    /* Заголовок */
    uint32_t magic   = HNSW_MAGIC;
    uint32_t version = HNSW_VERSION;
    WRITE(&magic,   sizeof(uint32_t));
    WRITE(&version, sizeof(uint32_t));

    /* Конфигурация целиком одним куском */
    WRITE(&index->config, sizeof(HNSWConfig));

    /* Метаданные индекса */
    WRITE(&index->node_count,  sizeof(size_t));
    WRITE(&index->alive_count, sizeof(size_t));
    WRITE(&index->entry_point, sizeof(uint32_t));
    WRITE(&index->max_level,   sizeof(int));

    /* Узлы */
    for (size_t i = 0; i < index->node_count; i++) {
        const HNSWNode *nd = &index->nodes[i];

        WRITE(&nd->label,     sizeof(uint64_t));
        WRITE(&nd->deleted,   sizeof(bool));
        WRITE(&nd->max_level, sizeof(int));

        /* Вектор */
        WRITE(nd->vector, index->config.dim * sizeof(float));

        /* Списки соседей для каждого уровня */
        for (int L = 0; L <= nd->max_level; L++) {
            uint32_t cnt = nd->levels[L].count;
            WRITE(&cnt,           sizeof(uint32_t));
            WRITE(nd->levels[L].ids, cnt * sizeof(uint32_t));
        }
    }

    fclose(f);
    return HNSW_OK;
}


HNSWIndex *hnsw_load(const char *filepath, HNSWError *err) {
    /* Макрос для goto при ошибке чтения */
    #define SET_ERR(e) do { if (err) *err = (e); } while(0)

    if (!filepath) { SET_ERR(HNSW_ERR_INVALID_ARG); return NULL; }

    FILE *f = fopen(filepath, "rb");
    if (!f) { SET_ERR(HNSW_ERR_IO); return NULL; }

    HNSWIndex *index = NULL;

    /* проверка заголовка */
    uint32_t magic, version;
    READ(&magic,   sizeof(uint32_t));
    READ(&version, sizeof(uint32_t));
    if (magic != HNSW_MAGIC || version != HNSW_VERSION) {
        SET_ERR(HNSW_ERR_CORRUPT);
        goto read_fail;
    }

    /* чтение конфига, получение из него dim и max_elements для аллокаций */
    HNSWConfig config;
    READ(&config, sizeof(HNSWConfig));

    /* создание пустого индекса с теми же параметрами */
    index = hnsw_create(config.dim, config.M, config.ef_construction,
                        config.max_elements, config.metric, config.random_seed);
    if (!index) { SET_ERR(HNSW_ERR_OOM); goto read_fail; }

    /* метаданные */
    READ(&index->node_count,  sizeof(size_t));
    READ(&index->alive_count, sizeof(size_t));
    READ(&index->entry_point, sizeof(uint32_t));
    READ(&index->max_level,   sizeof(int));

    /* узлы */
    for (size_t i = 0; i < index->node_count; i++) {
        HNSWNode *nd = &index->nodes[i];

        READ(&nd->label,     sizeof(uint64_t));
        READ(&nd->deleted,   sizeof(bool));
        READ(&nd->max_level, sizeof(int));

        /* вектор уже указывает на vec_buf[i*dim], просто читаем туда */
        READ(nd->vector, config.dim * sizeof(float));

        /* выделение массива списков соседей */
        nd->levels = (HNSWNeighborList *)calloc(nd->max_level + 1,
                                                sizeof(HNSWNeighborList));
        if (!nd->levels) { SET_ERR(HNSW_ERR_OOM); goto read_fail; }

        for (int L = 0; L <= nd->max_level; L++) {
            uint32_t cnt;
            READ(&cnt, sizeof(uint32_t));

            uint32_t cap = (L == 0) ? config.M0 : config.M;
            nd->levels[L].ids = (uint32_t *)malloc(cap * sizeof(uint32_t));
            if (!nd->levels[L].ids) { SET_ERR(HNSW_ERR_OOM); goto read_fail; }

            nd->levels[L].count    = cnt;
            nd->levels[L].capacity = cap;
            READ(nd->levels[L].ids, cnt * sizeof(uint32_t));
        }
    }

    fclose(f);
    if (err) *err = HNSW_OK;
    return index;

read_fail:
    fclose(f);
    hnsw_free(index);
    return NULL;

    #undef SET_ERR
}

#undef WRITE
#undef READ