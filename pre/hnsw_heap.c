/**
 * hnsw_heap.c — реализация heap и жадного поиска
 *
 * Содержит Heap API  (init, free, push, pop, top, to_max)
 */

#include "hnsw.h"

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