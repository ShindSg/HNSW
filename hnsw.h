/**
 * hnsw.h — Hierarchical Navigable Small World graph
 *
 * Приближённый поиск ближайших соседей (ANN) в многомерном пространстве.
 * Сложность поиска: O(log n), вставки: O(log n * M * ef_construction)
 *
 * Использование:
 *   HNSWIndex *idx = hnsw_create(128, 16, 200, 42);
 *   hnsw_insert(idx, vector_float_ptr, user_id);
 *   HNSWResult res = hnsw_search(idx, query_ptr, k=10, ef=50);
 *   hnsw_result_free(&res);
 *   hnsw_free(idx);
 */

#ifndef HNSW_H
#define HNSW_H

#include <stddef.h>   /* size_t   */
#include <stdint.h>   /* uint32_t */
#include <inttypes.h>
#include <stdbool.h>  /* bool     */
#include <stdlib.h>   /* malloc, realloc, free */
#include <string.h>   /* memset                */
#include <math.h>     /* sqrtf                 */
#include <assert.h>   /* assert                */
#include <stdio.h>    /* fprintf (для ошибок)  */

#ifdef __cplusplus
extern "C" {
#endif


/* ─────────────────────────────────────────────
 * 1. КОНСТАНТЫ И ПАРАМЕТРЫ
 * ───────────────────────────────────────────── */

#define HNSW_VERSION_MAJOR 1
#define HNSW_VERSION_MINOR 0

/* Максимально допустимое число измерений вектора */
#define HNSW_MAX_DIM       4096

/* Максимальное число уровней в графе (обычно log(n) / log(M)) */
#define HNSW_MAX_LEVELS    32

/* Sentinel для «нет узла» */
#define HNSW_NO_NODE       UINT32_MAX


/* ─────────────────────────────────────────────
 * 2. МЕТРИКИ РАССТОЯНИЯ
 * ───────────────────────────────────────────── */

typedef enum {
    HNSW_METRIC_L2        = 0,  /* Евклидово расстояние (L2 squared) */
    HNSW_METRIC_COSINE    = 1,  /* Косинусное расстояние (1 - cosine_similarity) */
    HNSW_METRIC_DOT       = 2,  /* Скалярное произведение (IP, inner product) */
} HNSWMetric;


typedef enum {
    HNSW_OK               =  0,  /* Успех */
    HNSW_ERR_OOM          = -1,  /* Нехватка памяти */
    HNSW_ERR_INVALID_ARG  = -2,  /* Некорректный аргумент */
    HNSW_ERR_NOT_FOUND    = -3,  /* Узел не найден */
    HNSW_ERR_FULL         = -4,  /* Индекс заполнен (max_elements исчерпан) */
    HNSW_ERR_IO           = -5,  /* Ошибка ввода/вывода (save/load) */
    HNSW_ERR_CORRUPT      = -6,  /* Повреждённые данные при загрузке */
} HNSWError;


typedef struct {
    uint64_t  label;    /* ключ; 0 = пустой слот (или отдельный флаг) */
    uint32_t  node_id;
    bool      occupied;
} LabelMapEntry;

typedef struct {
    LabelMapEntry *slots;
    size_t         capacity;  /* всегда степень двойки для быстрого % */
    size_t         count;
} LabelMap;


/**
 * Список соседей одного узла на одном уровне.
 * Хранит до M (или 2*M на уровне 0) идентификаторов соседей.
 */
typedef struct {
    uint32_t *ids;          /* Массив ID соседей                  */
    uint32_t  count;        /* Текущее число соседей              */
    uint32_t  capacity;     /* Выделенная ёмкость (M или 2*M)     */
} HNSWNeighborList;

/**
 * Один узел графа.
 * Хранит вектор и списки соседей для каждого уровня.
 */
typedef struct {
    float            *vector;       /* Вектор размерности dim              */
    uint64_t          label;        /* Внешний идентификатор (user ID)     */
    HNSWNeighborList *levels;       /* levels[0..max_level] — соседи       */
    int               max_level;   /* Верхний уровень, на котором живёт   */
    bool              deleted;     /* Мягкое удаление (lazy delete)       */
} HNSWNode;

/**
 * Элемент приоритетной очереди (min-heap / max-heap).
 * Используется при поиске ef-кандидатов.
 */
typedef struct {
    float    distance;   /* Расстояние до запроса   */
    uint32_t node_id;    /* Внутренний ID узла       */
} HNSWCandidate;

/**
 * Динамическая очередь с приоритетом.
 * Используется как min-heap (кандидаты) и max-heap (результаты).
 */
typedef struct {
    HNSWCandidate *data;     /* Массив элементов          */
    size_t         size;     /* Текущий размер            */
    size_t         capacity; /* Ёмкость массива           */
} HNSWHeap;


/* ─────────────────────────────────────────────
 * 5. КОНФИГУРАЦИЯ ИНДЕКСА
 * ───────────────────────────────────────────── */

/**
 * Гиперпараметры HNSW.
 * Передаются при создании индекса; после вставки первого узла — readonly.
 */
typedef struct {
    size_t     dim;               /* Размерность векторов              */
    size_t     max_elements;      /* Максимальное число векторов       */
    uint32_t   M;                 /* Макс. соседей на уровень (>= 2)   */
    uint32_t   M0;                /* Макс. соседей на уровне 0 (2*M)   */
    uint32_t   ef_construction;   /* Кандидаты при построении          */
    float      level_mult;        /* 1 / ln(M) — коэф. высоты уровня  */
    HNSWMetric metric;            /* Функция расстояния                */
    uint64_t   random_seed;       /* Seed для генератора уровней       */
} HNSWConfig;


/* ─────────────────────────────────────────────
 * 6. ОСНОВНАЯ СТРУКТУРА ИНДЕКСА
 * ───────────────────────────────────────────── */

/**
 * Весь HNSW-индекс.
 * Владеет всеми узлами и графовыми связями.
 */
typedef struct {
    HNSWConfig  config;             /* Параметры (копия)                  */

    HNSWNode   *nodes;              /* Массив всех узлов [0..count)       */
    float *vec_buf;
    LabelMap label_map;
    
    size_t      node_count;         /* Число вставленных узлов            */
    size_t      alive_count;        /* Узлы без учёта удалённых           */

    uint32_t    entry_point;        /* ID точки входа (верхний уровень)   */
    int         max_level;          /* Текущий максимальный уровень       */

    uint64_t    rng_state;          /* Состояние PRNG (xorshift64)        */

    /* Статистика (опционально, обнуляется через hnsw_stats_reset) */
    uint64_t    stat_inserts;       /* Всего вставок                      */
    uint64_t    stat_searches;      /* Всего поисков                      */
    uint64_t    stat_dist_calcs;    /* Всего вычислений расстояния        */
} HNSWIndex;


/**
 * Результат запроса hnsw_search.
 * Освобождается через hnsw_result_free().
 */
typedef struct {
    uint64_t *labels;    // Внешние ID найденных векторов (user labels)
    float    *distances; // Расстояния в том же порядке                
    size_t    count;     // Фактическое число результатов (<= k)       
} HNSWResult;


/* ─────────────────────────────────────────────
 * 8. ЖИЗНЕННЫЙ ЦИКЛ ИНДЕКСА
 * ───────────────────────────────────────────── */

/**
 * создание нового пустого индекса
 *
 * @param dim             Размерность векторов
 * @param M               Параметр связности
 * @param ef_construction Точность построения
 * @param max_elements    Максимальная ёмкость
 * @param metric          Метрика расстояния
 * @param seed            Случайное зерно
 * 
 * @return  Указатель на индекс или NULL при ошибке (OOM)
 */
HNSWIndex *hnsw_create(size_t     dim,
                       uint32_t   M,
                       uint32_t   ef_construction,
                       size_t     max_elements,
                       HNSWMetric metric,
                       uint64_t   seed);

/**
 * освобождение индекса
 * 
 * @param index освобождаемый индекс
 */
void hnsw_free(HNSWIndex *index);

/**
 * сохранение индекса в бинарный файл.
 * 
 * @attention
 * 
 * формат файла:
 * 
 * [4B magic] [4B version]
 * [HNSWConfig]
 * [8B node_count] [8B alive_count] [4B entry_point] [4B max_level]
 * 
 * для каждого из node_count узлов:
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
HNSWError hnsw_save(const HNSWIndex *index, const char *filepath);

/**
 * загрузка индекса из бинарного файла
 * 
 * возвращает NULL при ошибке; err заполняется кодом причины.
 * 
 * @param filepath путь к файлу
 * @param err HNSWError ошибка для отладки
 * 
 * @return указатель на загруженный индекс
 */
HNSWIndex *hnsw_load(const char *filepath, HNSWError *err);


/**
 * 
 *  hnsw.c (основные функции, работа с данными)
 * 
 */


/**
 * Вставить вектор в индекс.
 *
 * @param index   Индекс
 * @param vector  Вектор размерности index->config.dim (не NULL)
 * @param label   Внешний идентификатор (любое uint64)
 * 
 * @return  HNSW_OK, HNSW_ERR_FULL или HNSW_ERR_OOM
 *
 * Потокобезопасность: НЕ потокобезопасна без внешней синхронизации.
 */
HNSWError hnsw_insert(HNSWIndex   *index,
                      const float *vector,
                      uint64_t     label);

/**
 * Найти k ближайших соседей к вектору query.
 *
 * @param index   Индекс
 * @param query   Вектор запроса (размерность = dim)
 * @param k       Желаемое число результатов
 * @param ef      Размер очереди кандидатов (ef >= k, рекомендуется 50–200)
 * @param result  Выходная структура; освободить через hnsw_result_free()
 * 
 * @return  HNSW_OK или код ошибки
 */
HNSWError hnsw_search(const HNSWIndex *index,
                      const float     *query,
                      size_t           k,
                      size_t           ef,
                      HNSWResult      *result);

/**
 * Пометить вектор с данным label как удалённый (soft delete).
 * Узел исключается из результатов поиска, память не освобождается.
 * Для полной очистки используй hnsw_compact().
 *
 * @return HNSW_OK или HNSW_ERR_NOT_FOUND
 */
HNSWError hnsw_delete(HNSWIndex *index, uint64_t label);

/**
 * Обновить вектор существующего узла (delete + insert).
 * label должен существовать в индексе.
 *
 * @return HNSW_OK или код ошибки
 */
HNSWError hnsw_update(HNSWIndex   *index,
                      uint64_t     label,
                      const float *new_vector);

/**
 * Перестроить граф без удалённых узлов.
 * Операция «дорогая» — O(n * log(n)).
 * После выполнения все внутренние ID меняются.
 *
 * @return HNSW_OK или HNSW_ERR_OOM
 */
HNSWError hnsw_compact(HNSWIndex *index);



/**
 * 
 *  hnsw_aux.c (вспомогательные функции)
 * 
 */


/** 
 * освобождение результата поиска
 * 
 * @param result результат 
 */
void hnsw_result_free(HNSWResult *result);

/**
 * Получить текущую конфигурацию индекса (копию).
 */
HNSWConfig hnsw_get_config(const HNSWIndex *index);

/** 
 * получение общего размера графа
 * 
 * @param index индекс графа
 * 
 * @return size_t размер
 */
size_t hnsw_size(const HNSWIndex *index);

/** 
 * получение размера графа без мягко удаленных узлов
 * 
 * @param index индекс графа
 * 
 * @return размер
 */
size_t hnsw_alive_size(const HNSWIndex *index);

/** 
 * проверка на содержание узла в индексе по ключу (с использованием хэш-таблицы)
 * 
 * @param index индекс для поиска
 * @param label искомый ключ
 * 
 * @return bool присутствия узла
 */
bool hnsw_contains(const HNSWIndex *index, uint64_t label);

/** 
 * получение вектора по ключу (копия, read-only)
 * NULL, если совпадений с ключом нет
 * 
 * @param index индекс для поиска
 * @param label искомый ключ
 * 
 * @return config.dim-размерный вектор по ключу
 */
const float *hnsw_get_vector(const HNSWIndex *index, uint64_t label);

/** 
 * обнуление статистики
 * 
 * @param index индекс для обнуления
 */
void hnsw_stats_reset(HNSWIndex *index);

/** 
 * вывод статистики
 * 
 * @param index индекс с этой статистикой
 */
void hnsw_stats_print(const HNSWIndex *index);

/** 
 * перевод ошибки в строковый формат
 * 
 * @param err ошибка
 * 
 * @return const char* строка
 */
const char *hnsw_error_str(HNSWError err);



/**
 * 
 *  hnsw_inner.c (внутренние функции)
 * 
 */



/** 
 * выбор случайного максимального уровня для узла
 * 
 * @param индекс узла
 * 
 * @return int максимальный уровень
 */
int hnsw_random_level(HNSWIndex *index);

/**
 * расстояние между двумя векторами.
 * 
 * L2:     sum((a[i] - b[i])^2)       — квадрат евклидова расстояния
 *         (корень не берём: монотонное преобразование, порядок не меняется)
 *
 * DOT:    -dot(a,b)                   — минус, чтобы "меньше = ближе"
 *         (inner product similarity → dissimilarity)
 * 
 * COSINE: 1 - dot(a,b) / (|a| * |b|) — от 0 (одинаковые) до 2 (противоположные)
 * 
 * @param index индекс для информации о размерностях и метриках
 * @param a     вектор 1
 * @param b     вектор 2
 * 
 * @return float-расстояние между векторами
 */
float hnsw_distance(const HNSWIndex *index,
                    const float     *a,
                    const float     *b);


/** 
 * поиск по хэш-таблице
 * 
 * @param m     хэш-таблица для поиска
 * @param label искомый ключ
 * 
 * @return индекс узла с искомым ключом или HNSW_NO_NODE
 */
static uint32_t label_map_find(const LabelMap *m, uint64_t label);




/** 
 * жадный поиск ближайшего соседа на уровне
 * 
 * @param index     индекс графа
 * @param query     запрашиваемый вектор
 * @param entry_id  идентификатор входного узла
 * @param ef        константа на количество кандидатов
 * @param level     номер уровня
 * @param out_heap  выходная куча ближайших соседей (для последующего поиска)
 * 
 * @return HNSWError ошибка для отладки
 */
HNSWError hnsw_search_layer(const HNSWIndex *index,
                            const float     *query,
                            uint32_t         entry_id,
                            size_t           ef,
                            int              level,
                            HNSWHeap        *out_heap);


/** 
 * отбор M лучших соседей из кандидатов (эвристика Malkov–Yashunin)
 * 
 * @param index      индекс графа 
 * @param query      вектор нового узла
 * @param candidates кандидаты
 * @param M          число соседей
 * @param out        список на вывод
 * 
 * @return HNSWError ошибка для отладки
 */
HNSWError hnsw_select_neighbors_heuristic(const HNSWIndex     *index,
                                          const float         *query,
                                          const HNSWHeap      *candidates,
                                          size_t               M,
                                          HNSWNeighborList    *out);

/* Heap API — используются внутри поиска */
HNSWError hnsw_heap_init   (HNSWHeap *h, size_t capacity);
void      hnsw_heap_free   (HNSWHeap *h);
HNSWError hnsw_heap_push   (HNSWHeap *h, float dist, uint32_t id);
HNSWCandidate hnsw_heap_pop(HNSWHeap *h);         /* Извлечь минимум (min-heap) */
HNSWCandidate hnsw_heap_top(const HNSWHeap *h);   /* Посмотреть без извлечения  */
void      hnsw_heap_to_max (HNSWHeap *h);         /* Превратить min-heap в max  */


#ifdef __cplusplus
}
#endif

#endif
