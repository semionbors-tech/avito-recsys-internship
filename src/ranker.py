import lightgbm as lgb
import polars as pl

def train_ranker(train_features, feature_cols):
    # Определяем таргет: 1, если был контакт (first_text_message)
    # В нашем фича-инжиниринге has_contact=1 означает, что контакт БЫЛ, 
    # но так как мы берем историю до cutoff, мы не знаем будущего.
    # Для обучения ранкера нам нужны настоящие лейблы. 
    # (В реальном проекте мы бы сгенерировали train-запросы и посмотрели в history_test)
    
    # Для примера кода просто иллюстрируем структуру:
    X = train_features.select(feature_cols).to_numpy()
    y = train_features['label'].to_numpy() # 1 или 0
    group = train_features.group_by('request_id').agg(pl.len()).sort('request_id')['len'].to_list()
    
    train_data = lgb.Dataset(X, label=y, group=group)
    params = {
        'objective': 'lambdarank',
        'metric': 'ndcg',
        'ndcg_eval_at': [10],
        'num_leaves': 31,
        'learning_rate': 0.05,
        'verbose': -1
    }
    model = lgb.train(params, train_data, num_boost_round=100)
    return model