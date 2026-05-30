/**
 * hnsw_heap.c — реализация heap и жадного поиска
 *
 * Содержит Heap API  (init, free, push, pop, top, to_max)
 */

#include "hnsw.h"

#define HNSW_MAGIC   0x484E5357UL  /* "HNSW" в ASCII */
#define HNSW_VERSION 1


/* ============================================================================= */
/* ============================================================================= */

/* индексы в бинарном дереве, уложенном в массив */
#define HEAP_PARENT(i)  (((i) - 1) / 2)
#define HEAP_LEFT(i)    (2*(i) + 1)
#define HEAP_RIGHT(i)   (2*(i) + 2)

/* обмен двух элементов кучи без временной переменной на стеке */
static inline void heap_swap(HNSWCandidate *a, HNSWCandidate *b) {
    HNSWCandidate tmp = *a;
    *a = *b;
    *b = tmp;
}


/* Просеивание ВВЕРХ для min-heap: новый элемент в конце всплывает */
static void sift_up_min(HNSWHeap *h, size_t i) {
    while (i > 0) {
        size_t p = HEAP_PARENT(i);
        if (h->data[i].distance >= h->data[p].distance) break;
        heap_swap(&h->data[i], &h->data[p]);
        i = p;
    }
}

/* Просеивание ВВЕРХ для max-heap */
static void sift_up_max(HNSWHeap *h, size_t i) {
    while (i > 0) {
        size_t p = HEAP_PARENT(i);
        if (h->data[i].distance <= h->data[p].distance) break;
        heap_swap(&h->data[i], &h->data[p]);
        i = p;
    }
}

/* Просеивание ВНИЗ для min-heap: корень тонет на своё место */
static void sift_down_min(HNSWHeap *h, size_t i) {
    for (;;) {
        size_t best  = i;
        size_t left  = HEAP_LEFT(i);
        size_t right = HEAP_RIGHT(i);

        if (left  < h->size && h->data[left].distance  < h->data[best].distance)
            best = left;
        if (right < h->size && h->data[right].distance < h->data[best].distance)
            best = right;

        if (best == i) break;
        heap_swap(&h->data[i], &h->data[best]);
        i = best;
    }
}

/* Просеивание ВНИЗ для max-heap */
static void sift_down_max(HNSWHeap *h, size_t i) {
    for (;;) {
        size_t best  = i;
        size_t left  = HEAP_LEFT(i);
        size_t right = HEAP_RIGHT(i);

        if (left  < h->size && h->data[left].distance  > h->data[best].distance)
            best = left;
        if (right < h->size && h->data[right].distance > h->data[best].distance)
            best = right;

        if (best == i) break;
        heap_swap(&h->data[i], &h->data[best]);
        i = best;
    }
}


/**
 * выделение памяти для min-heap заданной ёмкости
 *
 * по умолчанию:
 * size == 0
 * min-семантика встроена в push/pop ниже.
 * Для использования как max-heap нужно либо вызывать отдельные
 * функции push_max/pop_max, либо конвертировать через hnsw_heap_to_max.
 * 
 * @param h указатель на возвращаемый heap
 * @param capacity ёмкость heap
 * 
 * @return HNSWError ошибка для отладки
 */
HNSWError hnsw_heap_init(HNSWHeap *h, size_t capacity) {
    assert(h != NULL);
    assert(capacity > 0);

    h->data = (HNSWCandidate *)malloc(capacity * sizeof(HNSWCandidate));
    if (!h->data) return HNSW_ERR_OOM;

    h->size     = 0;
    h->capacity = capacity;
    return HNSW_OK;
}

/**
 * освобождение внутренние буфера
 * 
 * @param h ссылка на освобождаемый heap
 */
void hnsw_heap_free(HNSWHeap *h) {
    if (!h) return;
    free(h->data);
    h->data     = NULL;
    h->size     = 0;
    h->capacity = 0;
}

/**
 * добавление кандидата в min-heap
 *
 * При заполнении буфера realloc x2.
 * Амортизированная стоимость O(log n).
 * 
 * @param h указатель на heap
 * @param dist расстояние до кандидата
 * @param id идентификатор кандидата
 * 
 * @return HNSWError ошибка для отладки
 */
HNSWError hnsw_heap_push(HNSWHeap *h, float dist, uint32_t id) {
    assert(h != NULL);

    /* Расширение буфера при необходимости */
    if (h->size == h->capacity) {
        size_t new_cap = h->capacity * 2;
        HNSWCandidate *new_data = (HNSWCandidate *)realloc(
            h->data, new_cap * sizeof(HNSWCandidate));
        if (!new_data) return HNSW_ERR_OOM;
        h->data     = new_data;
        h->capacity = new_cap;
    }

    /* Кладём в хвост и всплываем вверх (min-heap) */
    h->data[h->size].distance = dist;
    h->data[h->size].node_id  = id;
    sift_up_min(h, h->size);
    h->size++;
    return HNSW_OK;
}

/**
 * извлечение минимального элемента (корня min-heap).
 *
 * Корень заменяется последним элементом, затем просеивается вниз.
 * Вызывается только при h->size > 0 - иначе UB.
 * 
 * @param h указатель на heap
 * 
 * @return минимальный HNSWCandidate элемент
 */
HNSWCandidate hnsw_heap_pop(HNSWHeap *h) {
    assert(h != NULL && h->size > 0);

    HNSWCandidate result = h->data[0];       /* Сохраняем корень (минимум) */
    h->size--;
    if (h->size > 0) {
        h->data[0] = h->data[h->size];       /* Последний на место корня   */
        sift_down_min(h, 0);                 /* Тонем вниз                 */
    }
    return result;
}

/**
 * чтение корня без извлечения
 * 
 * Для min-heap минимум, для max-heap максимум
 * 
 * @param h указатель на heap
 * 
 * @return копия HNSWCandidate корня
 */
HNSWCandidate hnsw_heap_top(const HNSWHeap *h) {
    assert(h != NULL && h->size > 0);
    return h->data[0];
}

/**
 * конвертация min-heap в max-heap на месте
 *
 * Используется в search_layer: после сбора ef кандидатов
 * нам нужно быстро выбрасывать худших (максимум), а не лучших.
 *
 * Алгоритм: heapify снизу вверх — O(n), быстрее чем n раз push.
 * Начинаем с последнего не-листового узла (size/2 - 1).
 * 
 * @param h указатель на heap
 */
void hnsw_heap_to_max(HNSWHeap *h) {
    assert(h != NULL);
    if (h->size <= 1) return;

    /* Heapify: просеиваем каждый внутренний узел сверху вниз */
    for (size_t i = h->size / 2; i-- > 0; ) {
        sift_down_max(h, i);
    }
}

/* ── Дополнительные функции для max-heap семантики ──────────────
 *
 * В search_layer нам нужны ОБА heap одновременно:
 *   candidates — min-heap  (pop минимум → раскрываем ближайшего)
 *   found      — max-heap  (pop максимум → выбрасываем худшего)
 *
 * Чтобы не хранить флаг типа внутри HNSWHeap, даём отдельные
 * функции с суффиксом _max для found-heap.
 * ──────────────────────────────────────────────────────────────── */

/** push в max-heap (используется для found) 
 * 
 * @param h указатель на heap
 * @param dist расстояние до кандидата
 * @param id идентификатор кандидата
 * 
 * @return HNSWError ошибка для отладки
*/
static HNSWError heap_push_max(HNSWHeap *h, float dist, uint32_t id) {
    if (h->size == h->capacity) {
        size_t new_cap = h->capacity * 2;
        HNSWCandidate *new_data = (HNSWCandidate *)realloc(
            h->data, new_cap * sizeof(HNSWCandidate));
        if (!new_data) return HNSW_ERR_OOM;
        h->data     = new_data;
        h->capacity = new_cap;
    }
    h->data[h->size].distance = dist;
    h->data[h->size].node_id  = id;
    sift_up_max(h, h->size);
    h->size++;
    return HNSW_OK;
}

/** извлечение максимального элемента (корня max-heap)
 * 
 * (используется для trim found до ef) 
 * 
 * @param h указатель на heap
 * 
 * @return копия HNSWCandidate элемента
*/
static HNSWCandidate heap_pop_max(HNSWHeap *h) {
    assert(h != NULL && h->size > 0);
    HNSWCandidate result = h->data[0];
    h->size--;
    if (h->size > 0) {
        h->data[0] = h->data[h->size];
        sift_down_max(h, 0);
    }
    return result;
}



/** битовый массив посещений узлов
 * O(1) проверка и установка
 * очистка через memset за O(n/64)
 * размер ceil(max_elements / 8) байт
 * 
 * @param bits массив бит
 * @param n_bytes число байт в массиве
*/
typedef struct {
    uint8_t *bits;       /* Массив бит                     */
    size_t   n_bytes;    /* Число байт в массиве           */
} VisitedSet;


/** выделение памяти для visited set
 * 
 * @param v указатель на visited set
 * @param max_nodes ёмкость сета
 * 
 * @return HNSWError ошибка для отладки
 */
static HNSWError visited_init(VisitedSet *v, size_t max_nodes) {
    v->n_bytes = (max_nodes + 7) / 8;
    v->bits    = (uint8_t *)calloc(v->n_bytes, 1);
    return v->bits ? HNSW_OK : HNSW_ERR_OOM;
}


/** освобождение visited set
 * 
 * @param v указатель на visited set
 */
static void visited_free(VisitedSet *v) {
    free(v->bits);
    v->bits = NULL;
}


/** очистка visited set
 * 
 * @param v указатель на visited set
 */
static void visited_clear(VisitedSet *v) {
    memset(v->bits, 0, v->n_bytes);
}


/** проверка узла на посещённость
 * 
 * @param v
 * @param id
 * 
 * @return bool посещённости
 */
static inline bool visited_check(const VisitedSet *v, uint32_t id) {
    return (v->bits[id >> 3] >> (id & 7)) & 1;
}


/** пометка о посещении
 * 
 * @param v указатель на visited set
 * @param id идентификатор узла
 */
static inline void visited_mark(VisitedSet *v, uint32_t id) {
    v->bits[id >> 3] |= (uint8_t)(1u << (id & 7));
}

/* ============================================================================== */
/* ============================================================================== */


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
    
    
/* ============================================================================== */
/* ============================================================================== */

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
        
        
/* ============================================================================== */
/* ============================================================================== */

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


/* ================================================================================== */
/* ================================================================================== */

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