#include "hnsw.h"


void hnsw_result_free(HNSWResult *result){
    if(!result) return;
    free(result->distances);
    free(result->labels);
    result->count = 0;
    result->distances = NULL;
    result->labels = NULL;
}


bool hnsw_contains(const HNSWIndex *index, uint64_t label) {
    if (!index) return HNSW_ERR_INVALID_ARG;
    return label_map_find(&index->label_map, label) != HNSW_NO_NODE;
}


const float *hnsw_get_vector(const HNSWIndex *index, uint64_t label) {
    if (!index) return HNSW_ERR_INVALID_ARG;
    uint32_t id = label_map_find(&index->label_map, label);
    if (id == HNSW_NO_NODE) return NULL;
    if (index->nodes[id].deleted) return NULL;
    return index->nodes[id].vector;
}


void hnsw_stats_reset(HNSWIndex *index){
    assert(index != NULL);
    index->stat_dist_calcs = 0;
    index->stat_searches = 0;
    index->stat_inserts = 0;
    return;
}


void hnsw_stats_print(const HNSWIndex *index){
    assert(index != NULL);
    fprintf(stderr, "%" PRIu64 " %" PRIu64 " %" PRIu64 "\n", 
            index->stat_searches, 
            index->stat_inserts, 
            index->stat_dist_calcs);
    return;
}


const char *hnsw_error_str(HNSWError err){
    switch(err){
        case HNSW_ERR_CORRUPT:
            return("Ошибка: повреждённые файлы при загрузке\n");

        case HNSW_ERR_FULL:
            return("Ошибка: index заполнен\n");

        case HNSW_ERR_INVALID_ARG:
            return("Ошибка: некорректный аргумент\n");

        case HNSW_ERR_IO:
            return("Ошибка вывода/ввода\n");

        case HNSW_ERR_NOT_FOUND:
            return("Ошибка: узел не найден\n");

        case HNSW_ERR_OOM:
            return("Ошибка: нехватка памяти\n");

        default:
            return("Неизвестная ошибка\n");
    }
}


size_t hnsw_size(const HNSWIndex *index) {
    if (!index) { return HNSW_ERR_INVALID_ARG; }
    return index->node_count;
}


size_t hnsw_alive_size(const HNSWIndex *index) {
    if (!index) { return HNSW_ERR_INVALID_ARG; }
    return index->alive_count;
}

