import implicit
import numpy as np
from scipy.sparse import coo_matrix
import polars as pl

def build_i2i_model(history_train):
    """Обучаем ALS модель для поиска похожих товаров"""
    # Формируем веса: просмотр=1, избранное=3, сообщение=5
    h = history_train.with_columns(
        pl.when(pl.col('event_type') == 'view').then(1)
        .when(pl.col('event_type') == 'favorite').then(3)
        .when(pl.col('event_type') == 'first_text_message').then(5)
        .alias('weight')
    )
    
    # Создаем разряженную матрицу user-item
    user_item_matrix = coo_matrix(
        (h['weight'].to_numpy(), (h['user_id'].to_numpy(), h['item_id'].to_numpy()))
    ).tocsr()

    # Обучаем модель
    model = implicit.als.AlternatingLeastSquares(factors=64, iterations=10, random_state=42)
    model.fit(user_item_matrix)
    
    # Получаем векторы товаров
    item_factors = model.item_factors
    # Нормализуем для косинусного сходства
    item_factors /= np.linalg.norm(item_factors, axis=1, keepdims=True) + 1e-10
    return item_factors

def get_candidates(req_df, item_factors, catalog, top_k=100):
    """Генерирует кандидатов с фильтрацией"""
    # Создаем маппинги
    item_to_idx = {item: i for i, item in enumerate(catalog['item_id'].to_list())}
    
    # Для быстрой фильтрации подготовим словари каталога
    cat_dict = {row['item_id']: row for row in catalog.iter_rows(named=True)}
    
    candidates = []
    for req in req_df.iter_rows(named=True):
        anchor = req['anchor_item_id']
        if anchor not in item_to_idx: continue
        
        anchor_idx = item_to_idx[anchor]
        anchor_info = cat_dict[anchor]
        
        # 1. Считаем сходство со всеми (косинусное = скалярное произведение нормализованных)
        scores = item_factors @ item_factors[anchor_idx]
        
        # 2. Берем топ-5000 по скору, чтобы потом отфильтровать (для скорости)
        top_indices = np.argsort(scores)[::-1][:5000]
        
        # 3. Фильтрация по правилам задачи
        valid_items = []
        for idx in top_indices:
            cand_item = catalog['item_id'][idx]
            cand_info = cat_dict[cand_item]
            
            # Условия: та же микрокатегория, регион и не якорь
            if (cand_info['microcat_id'] == anchor_info['microcat_id'] and
                cand_info['region_id'] == anchor_info['region_id'] and
                cand_item != anchor):
                valid_items.append(cand_item)
            
            if len(valid_items) == top_k:
                break
                
        candidates.append({
            'request_id': req['request_id'],
            'item_id': valid_items
        })
    return pl.DataFrame(candidates)