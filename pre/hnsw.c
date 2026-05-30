#include "hnsw.h"

/* heap_push_max объявлена static в hnsw_heap.c — чтобы не делать её
 * публичной, используем hnsw_heap_push (min) + hnsw_heap_to_max там
 * где нужен max-heap из нуля. select_neighbors_heuristic всё равно
 * копирует и сортирует массив внутри, тип heap ей не важен.       */


 /**
  * добавление обратного ребра соседу
  * 
  * @param index текущий индекс
  * @param neighbor_id идентификатор соседа
  * @param new_id идентификатор нового узла
  * @param level номер уровня
  * 
  * @return HNSWError ошибка для отладки
  */
static HNSWError add_reverse_edge(HNSWIndex *index, uint32_t neighbor_id, uint32_t new_id, int level) {
    if (!index || level < 0) return HNSW_ERR_INVALID_ARG;

    HNSWNeighborList *nbr = &index->nodes[neighbor_id].levels[level]; // получение узла-соседа по идентификатору
    uint32_t cap = nbr->capacity;

    /* добавление идентификатора нового узла при условии свободного места */
    if (nbr->count < cap) {
        nbr->ids[nbr->count++] = new_id;
        return HNSW_OK;
    }

    /**
     * пересчет соседей через эвристику в случае недостатка места
     * кандидаты: текущие соседи + новый узел
     */
    HNSWHeap cands;
    HNSWError err = hnsw_heap_init(&cands, cap + 1);
    if (err != HNSW_OK) return err;

    const float *nbr_vec = index->nodes[neighbor_id].vector; // вектор (эмбеддинг) соседа

    /* итерация по соседям узла-соседа */
    for (uint32_t k = 0; k < nbr->count; k++) {
        float d = hnsw_distance(index, nbr_vec,
                                index->nodes[nbr->ids[k]].vector); // расстояние до текущего соседа
        err = hnsw_heap_push(&cands, d, nbr->ids[k]); // добавление текущего соседа в heap кандидатов
        if (err != HNSW_OK) { hnsw_heap_free(&cands); return err; }
    }
    float d_new = hnsw_distance(index, nbr_vec,
                                index->nodes[new_id].vector); // расстояние до нового узла
    err = hnsw_heap_push(&cands, d_new, new_id); // добавление нового узла в кандидаты
    if (err != HNSW_OK) { hnsw_heap_free(&cands); return err; }

    /* временный список для результата эвристики */
    HNSWNeighborList pruned;
    pruned.ids      = (uint32_t *)malloc(cap * sizeof(uint32_t));
    pruned.count    = 0;
    pruned.capacity = cap;
    if (!pruned.ids) { hnsw_heap_free(&cands); return HNSW_ERR_OOM; }

    /* отбор новых соседей */
    err = hnsw_select_neighbors_heuristic(index, nbr_vec, &cands, cap, &pruned);

    if (err == HNSW_OK) {
        memcpy(nbr->ids, pruned.ids, pruned.count * sizeof(uint32_t));
        nbr->count = pruned.count;
    }

    free(pruned.ids);
    hnsw_heap_free(&cands);
    return err;
}


HNSWError hnsw_insert(HNSWIndex *index, const float *vector, uint64_t label) {
    if (!index || !vector) return HNSW_ERR_INVALID_ARG;
    if (index->node_count >= index->config.max_elements) return HNSW_ERR_FULL;

    uint32_t  new_id = (uint32_t)index->node_count;
    HNSWNode *nd     = &index->nodes[new_id];
    HNSWError err    = HNSW_OK;

    /* инициализация нового узла */
    memcpy(nd->vector, vector, index->config.dim * sizeof(float));
    nd->label   = label;
    nd->deleted = false;

    int new_level  = hnsw_random_level(index);
    nd->max_level  = new_level;

    /* выделение массива списков соседей для уровней от 0 до new_level */
    nd->levels = (HNSWNeighborList *)calloc(new_level + 1,
                                            sizeof(HNSWNeighborList));
    if (!nd->levels) return HNSW_ERR_OOM;

    for (int L = 0; L <= new_level; L++) {
        uint32_t cap = (L == 0) ? index->config.M0 : index->config.M;
        nd->levels[L].ids = (uint32_t *)malloc(cap * sizeof(uint32_t));
        if (!nd->levels[L].ids) {
            /* Откатываем выделенное */
            for (int j = 0; j < L; j++) free(nd->levels[j].ids);
            free(nd->levels);
            nd->levels = NULL;
            return HNSW_ERR_OOM;
        }
        nd->levels[L].count    = 0;
        nd->levels[L].capacity = cap;
    }

    /* Шаг 2: особый случай — первый узел в индексе */

    if (index->entry_point == HNSW_NO_NODE) {
        index->entry_point = new_id;
        index->max_level   = new_level;
        goto done;
    }

    /* Шаг 3: спуск с глобального уровня до new_level+1 с ef=1
     *
     * На этих уровнях новый узел не существует — только ищем
     * хорошую точку входа для фазы назначения соседей.             */
    {
        uint32_t ep = index->entry_point;

        for (int L = index->max_level; L > new_level; L--) {
            HNSWHeap found;
            err = hnsw_search_layer(index, vector, ep, 1, L, &found);
            if (err != HNSW_OK) goto fail;

            /* found — max-heap с 1 элементом; единственный элемент
             * одновременно и минимум и максимум                     */
            ep = hnsw_heap_top(&found).node_id;
            hnsw_heap_free(&found);
        }

        /* ── Шаг 4: спуск от min(new_level, global_max) до 0 ───────
         *
         * На каждом уровне:
         *   a) beam search → кандидаты
         *   b) эвристика   → выбранные соседи
         *   c) соединяем новый узел с соседями
         *   d) добавляем обратные рёбра (с возможной обрезкой)
         *   e) обновляем точку входа для следующего уровня вниз     */
        int start_level = (new_level < index->max_level)
                        ? new_level : index->max_level;

        for (int L = start_level; L >= 0; L--) {
            uint32_t M_now = (L == 0) ? index->config.M0 : index->config.M;

            /* beam search кандидатов на уровне L */
            HNSWHeap candidates;
            err = hnsw_search_layer(index, vector, ep,
                                    index->config.ef_construction,
                                    L, &candidates);
            if (err != HNSW_OK) goto fail;

            /* отбор M_now лучших кандидатов через эвристику */
            HNSWNeighborList chosen;
            chosen.ids      = (uint32_t *)malloc(M_now * sizeof(uint32_t));
            chosen.count    = 0;
            chosen.capacity = M_now;
            if (!chosen.ids) {
                hnsw_heap_free(&candidates);
                err = HNSW_ERR_OOM;
                goto fail;
            }

            err = hnsw_select_neighbors_heuristic(index, vector,
                                                  &candidates, M_now, &chosen);
            if (err != HNSW_OK) {
                free(chosen.ids);
                hnsw_heap_free(&candidates);
                goto fail;
            }

            /* запись соседей нового узла на уровне L */
            memcpy(nd->levels[L].ids, chosen.ids,
                   chosen.count * sizeof(uint32_t));
            nd->levels[L].count = chosen.count;

            /* запись обратных рёбер для каждого соседа итеративно с add_reverse_edge */
            for (uint32_t j = 0; j < chosen.count; j++) {
                err = add_reverse_edge(index, chosen.ids[j], new_id, L);
                if (err != HNSW_OK) {
                    free(chosen.ids);
                    hnsw_heap_free(&candidates);
                    goto fail;
                }
            }

            /* новая точка входа для следующего уровня - ближайшая из выбранных, ids[0] */
            if (chosen.count > 0)
                ep = chosen.ids[0];

            free(chosen.ids);
            hnsw_heap_free(&candidates);
        }

        /* ── Шаг 5: обновляем глобальный entry point если нужно ──── */
        if (new_level > index->max_level) {
            index->entry_point = new_id;
            index->max_level   = new_level;
        }
    }

done:
    index->node_count++;
    index->alive_count++;
    index->stat_inserts++;

    /* Обновляем хэш-таблицу label → node_id */
    label_map_insert(&index->label_map, label, new_id);

    return HNSW_OK;

fail:
    /* Откатываем выделенную память нового узла.
     * node_count не увеличивали — узел как будто не существует. */
    for (int L = 0; L <= nd->max_level; L++)
        free(nd->levels[L].ids);
    free(nd->levels);
    nd->levels  = NULL;
    nd->deleted = true;   /* на случай если кто-то уже добавил обратное ребро */
    return err;
}



HNSWError hnsw_search(const HNSWIndex *index, const float *query, size_t k, size_t ef, HNSWResult *result) {
    if (!index || !query || !result) return HNSW_ERR_INVALID_ARG;
    if (k == 0)                      return HNSW_ERR_INVALID_ARG;
    if (index->entry_point == HNSW_NO_NODE) {
        /* Индекс пуст */
        result->labels    = NULL;
        result->distances = NULL;
        result->count     = 0;
        return HNSW_OK;
    }

    /* ef должен быть не меньше k */
    if (ef < k) ef = k;

    HNSWError err = HNSW_OK;
    uint32_t  ep  = index->entry_point;


    /* спуск от max_level до 1 с ef=1 (обновление точек входа) */
    for (int L = index->max_level; L >= 1; L--) {
        HNSWHeap found;
        err = hnsw_search_layer(index, query, ep, 1, L, &found);
        if (err != HNSW_OK) return err;

        /* found - max-heap с 1 элементом (ближайшим) */
        ep = hnsw_heap_top(&found).node_id;
        hnsw_heap_free(&found);
    }

    /* поиск на уровне 0 с ef кандидатами 
     * результат: max-heap с ef лучшими элементами (в корне самый далёкий) */
    HNSWHeap found;
    err = hnsw_search_layer(index, query, ep, ef, 0, &found);
    if (err != HNSW_OK) return err;

    /* отбор k лучших из ef найденных */
    while (found.size > k) {
        heap_pop_max(&found);   /* исключение худшего с вершины */
    }

    size_t actual = found.size;   /* может быть меньше k если узлов мало */

    /* выделение памяти для результата */
    result->labels    = (uint64_t *)malloc(actual * sizeof(uint64_t));
    result->distances = (float    *)malloc(actual * sizeof(float));
    result->count     = actual;

    if (!result->labels || !result->distances) {
        free(result->labels);
        free(result->distances);
        hnsw_heap_free(&found);
        return HNSW_ERR_OOM;
    }

    /* извлечение элементов из max-heap, их реверс */
    for (size_t i = actual; i-- > 0; ) {
        HNSWCandidate c      = heap_pop_max(&found);
        result->distances[i] = c.distance;
        result->labels[i]    = index->nodes[c.node_id].label;
    }

    hnsw_heap_free(&found);
    ((HNSWIndex *)index)->stat_searches++;
    return HNSW_OK;
}

HNSWError hnsw_delete(HNSWIndex *index, uint64_t label) {
    if (!index) return HNSW_ERR_INVALID_ARG;

    uint32_t node_id = label_map_find(&index->label_map, label);
    if (node_id == HNSW_NO_NODE) return HNSW_ERR_NOT_FOUND;

    if (index->nodes[node_id].deleted) return HNSW_ERR_NOT_FOUND;

    index->nodes[node_id].deleted = true;
    index->alive_count--;
    return HNSW_OK;
}

HNSWError hnsw_update(HNSWIndex *index, uint64_t label, const float *new_vector) {
    if (!index || !new_vector) return HNSW_ERR_INVALID_ARG;

    uint32_t node_id = label_map_find(&index->label_map, label);
    if (node_id == HNSW_NO_NODE)          return HNSW_ERR_NOT_FOUND;
    if (index->nodes[node_id].deleted)    return HNSW_ERR_NOT_FOUND;

    /* мягкое удаление старого узла */
    index->nodes[node_id].deleted = true;
    index->alive_count--;

    /* вставка нового вектора с тем же label */
    return hnsw_insert(index, new_vector, label);
}