import polars as pl

def build_features(candidates_df, requests, history_train, catalog):
    # Считаем популярность айтемов в прошлом
    item_pop = history_train.group_by('item_id').agg([
        pl.len().alias('item_views'),
        (pl.col('event_type') == 'favorite').sum().alias('item_favorites'),
        (pl.col('event_type') == 'first_text_message').sum().alias('item_contacts')
    ])
    
    # Объединяем кандидатов с запросами и каталогом
    # Explode разворачивает список кандидатов в строки
    features = candidates_df.explode('item_id').rename({'item_id': 'candidate_id'})
    features = features.join(requests, on='request_id')
    
    # Добавляем инфу о якоре и кандидате
    features = features.join(catalog.select(['item_id', 'microcat_id', 'region_id']).rename({'item_id': 'candidate_id'}), on='candidate_id')
    features = features.join(catalog.select(['item_id', 'microcat_id', 'region_id']).rename({'item_id': 'anchor_item_id', 'microcat_id': 'anchor_microcat', 'region_id': 'anchor_region'}), on='anchor_item_id')
    
    # Признаки совпадения (в задаче это жесткий фильтр, но для ранкера дадим модели понять)
    features = features.with_columns([
        (pl.col('microcat_id') == pl.col('anchor_microcat')).cast(pl.Int8).alias('microcat_match'),
        (pl.col('region_id') == pl.col('anchor_region')).cast(pl.Int8).alias('region_match')
    ])
    
    # Добавляем популярность
    features = features.join(item_pop, left_on='candidate_id', right_on='item_id', how='left').fill_null(0)
    
    # Признак: писал ли пользователь уже продавцу по этому айтему (если писал - рекомендовать нельзя)
    contacts = history_train.filter(pl.col('event_type') == 'first_text_message').select(['user_id', 'item_id'])
    contacts = contacts.with_columns(pl.lit(1).alias('has_contact'))
    features = features.join(contacts, left_on=['user_id', 'candidate_id'], right_on=['user_id', 'item_id'], how='left').fill_null(0)
    
    # Сортируем для удобства
    features = features.sort(['request_id', 'candidate_id'])
    return features