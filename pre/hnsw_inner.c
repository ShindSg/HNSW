#include "hnsw.h"
#include "hnsw_heap.c"
#include "hnsw_aux.c"


int hnsw_random_level(HNSWIndex *index){
    if (!index) return HNSW_ERR_INVALID_ARG;

    uint64_t x = index->rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    index->rng_state = x;

    double uniform = (double)(x >> 11) / (double)(1ULL << 53); /* Равномерное [0,1) из uint64 */
    if (uniform < 1e-15) uniform = 1e-15;                      /* защита от log(0) */

    int level = (int)(-log(uniform) * index->config.level_mult);
    return level < HNSW_MAX_LEVELS ? level : HNSW_MAX_LEVELS - 1;
}


float hnsw_distance(const HNSWIndex *index, const float *a, const float *b) {
    if (!index || !a || !b) return HNSW_ERR_INVALID_ARG;

    const size_t dim = index->config.dim;

    ((HNSWIndex *)index)->stat_dist_calcs++; /* обновление статистики */

    switch (index->config.metric) {

    case HNSW_METRIC_L2: {
        float sum = 0.0f;
        for (size_t i = 0; i < dim; i++) {
            float diff = a[i] - b[i];
            sum += diff * diff;
        }
        return sum;
    }

    case HNSW_METRIC_COSINE: {
        float dot   = 0.0f;
        float norm_a = 0.0f;
        float norm_b = 0.0f;
        for (size_t i = 0; i < dim; i++) {
            dot    += a[i] * b[i];
            norm_a += a[i] * a[i];
            norm_b += b[i] * b[i];
        }
        /* Защита от нулевого вектора */
        float denom = sqrtf(norm_a) * sqrtf(norm_b);
        if (denom < 1e-10f) return 1.0f;
        return 1.0f - (dot / denom);
    }

    case HNSW_METRIC_DOT: {
        float dot = 0.0f;
        for (size_t i = 0; i < dim; i++) {
            dot += a[i] * b[i];
        }
        return -dot;
    }

    default:
        return 1e38f;
    }
}


static uint32_t label_map_find(const LabelMap *m, uint64_t label) {
    if (!m) return HNSW_ERR_INVALID_ARG;
    size_t i = (size_t)(label * 2654435761ULL) & (m->capacity - 1); /* FNV-подобный хэш */
    while (m->slots[i].occupied) {
        if (m->slots[i].label == label) return m->slots[i].node_id;
        i = (i + 1) & (m->capacity - 1);  /* следующий слот */
    }
    return HNSW_NO_NODE;
}


HNSWError hnsw_search_layer(const HNSWIndex *index,
                            const float     *query,
                            uint32_t         entry_id,
                            size_t           ef,
                            int              level,
                            HNSWHeap        *out_heap) {
    assert(index != NULL);
    assert(query != NULL);
    assert(entry_id != HNSW_NO_NODE);
    assert(out_heap != NULL);

    HNSWError err = HNSW_OK;

    HNSWHeap candidates; /* min-heap, ёмкость на M0 * ef элементов */
    size_t cand_cap = ef * index->config.M0 + 1;
    err = hnsw_heap_init(&candidates, cand_cap);
    if (err != HNSW_OK) return err;

    err = hnsw_heap_init(out_heap, ef + 1); /* max-heap, хранит не более ef лучших кандидатов */
    if (err != HNSW_OK) {
        hnsw_heap_free(&candidates);
        return err;
    }

    VisitedSet visited; /* битовый массив на max_elements узлов */
    err = visited_init(&visited, index->config.max_elements);
    if (err != HNSW_OK) {
        hnsw_heap_free(&candidates);
        hnsw_heap_free(out_heap);
        return err;
    }

    float entry_dist = hnsw_distance(index, query, index->nodes[entry_id].vector);

    err = hnsw_heap_push(&candidates, entry_dist, entry_id);
    if (err != HNSW_OK) goto cleanup;

    err = heap_push_max(out_heap, entry_dist, entry_id);
    if (err != HNSW_OK) goto cleanup;

    visited_mark(&visited, entry_id);


    while (candidates.size > 0) {
        HNSWCandidate closest = hnsw_heap_pop(&candidates); /* ближайший */

        HNSWCandidate worst_found = hnsw_heap_top(out_heap); /* худший из найденных */

        if (closest.distance > worst_found.distance) break; /* критерий остановки жадного обхода */

        const HNSWNeighborList *nbrs = &index->nodes[closest.node_id].levels[level]; /* соседи ближайшего */

        for (uint32_t j = 0; j < nbrs->count; j++) {
            uint32_t neighbor_id = nbrs->ids[j];

            if (visited_check(&visited, neighbor_id)) continue; /* пропуск посещенных и удаленных */
            if (index->nodes[neighbor_id].deleted)    continue;

            visited_mark(&visited, neighbor_id); /* пометка о посещении */

            float d = hnsw_distance(index, query, index->nodes[neighbor_id].vector); /* новое расстояние */

            worst_found = hnsw_heap_top(out_heap); /* худший в найденных */

            if (d < worst_found.distance || out_heap->size < ef) { /* ближе худшего из найденных или есть место */
                err = hnsw_heap_push(&candidates, d, neighbor_id); /* добавление в кандидаты */
                if (err != HNSW_OK) goto cleanup;

                err = heap_push_max(out_heap, d, neighbor_id); /* добавление в найденные */
                if (err != HNSW_OK) goto cleanup;

                /* Trim: держим в found не более ef элементов */
                if (out_heap->size > ef) {
                    heap_pop_max(out_heap);   /* Выбрасываем худшего */
                }
            }
        }
    }
cleanup:
    visited_free(&visited);
    hnsw_heap_free(&candidates);

    if (err != HNSW_OK) {
        hnsw_heap_free(out_heap);
    }
    return err;
}


HNSWError hnsw_select_neighbors_heuristic(const HNSWIndex     *index,
                                          const float         *query,
                                          const HNSWHeap      *candidates,
                                          size_t               M,
                                          HNSWNeighborList    *out) {
    if (!index || !query || !candidates || !out) return HNSW_ERR_INVALID_ARG;

    size_t n = candidates->size;
    if (n == 0) { out->count = 0; return HNSW_OK; }

    /* ── Шаг 1: скопировать кандидатов и отсортировать по расстоянию ── */

    /* копирование кандидатов */
    HNSWCandidate *sorted = (HNSWCandidate *)malloc(n * sizeof(HNSWCandidate));
    if (!sorted) return HNSW_ERR_OOM;
    memcpy(sorted, candidates->data, n * sizeof(HNSWCandidate));

    /* сортировка кандидатов (очень медленная, O(n^2), заменить) */
    for (size_t i = 1; i < n; i++) {
        HNSWCandidate key = sorted[i];
        size_t j = i;
        while (j > 0 && sorted[j-1].distance > key.distance) {
            sorted[j] = sorted[j-1];
            j--;
        }
        sorted[j] = key;
    }


    /* выделение массива выбранных размером M с векторами для dist(c, r) */
    const float **chosen_vecs = (const float **)malloc(M * sizeof(float *));
    if (!chosen_vecs) { free(sorted); return HNSW_ERR_OOM; }
    size_t chosen_count = 0;


    out->count = 0;

    for (size_t i = 0; i < n && out->count < M; i++) {
        uint32_t    cand_id   = sorted[i].node_id;
        float       dist_to_q = sorted[i].distance; /*           dist(c, query)          */

        if (index->nodes[cand_id].deleted) continue; /*          пропуск удалённых узлов */

        const float *cand_vec = index->nodes[cand_id].vector; /* вектор кандидата        */

        /* исключение кандидатов, находящихся ближе к уже найденным, чем к запросу */
        bool shadowed = false;
        for (size_t r = 0; r < chosen_count; r++) {
            float dist_to_chosen = hnsw_distance(index, cand_vec, chosen_vecs[r]);
            if (dist_to_chosen < dist_to_q) {
                shadowed = true;
                break;
            }
        }

        if (!shadowed) {
            /* добавление в результат */
            out->ids[out->count] = cand_id;
            out->count++;

            /* добавление в выбранные для проверки следующих кандидатов */
            chosen_vecs[chosen_count] = cand_vec;
            chosen_count++;
        }
    }

    free(sorted);
    free(chosen_vecs);
    return HNSW_OK;
}