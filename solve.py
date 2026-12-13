import polars as pl
import os
from collections import defaultdict

def main():
    os.makedirs('output', exist_ok=True)
    print("Загружаем данные...")
    catalog = pl.read_parquet('data/catalog.parquet')
    history = pl.read_parquet('data/history.parquet')
    requests = pl.read_parquet('data/requests.parquet')
    requests_extra = pl.read_parquet('data/requests_extra.parquet')

    max_time = history['event_time_offset_us'].max()
    cutoff_time = max_time - 24 * 60 * 60 * 1_000_000  
    history_train = history.filter(pl.col('event_time_offset_us') < cutoff_time)

    item_stats = history_train.group_by('item_id').agg([
        (pl.col('event_type') == 'first_text_message').sum().alias('contacts'),
        (pl.col('event_type') == 'favorite').sum().alias('favorites'),
        pl.len().alias('views')
    ]).with_columns(
        (pl.col('contacts') * 100 + pl.col('favorites') * 10 + pl.col('views')).alias('score')
    ).select(['item_id', 'score'])

    catalog_with_stats = catalog.join(item_stats, on='item_id', how='left').fill_null(0)
    top_catalog = catalog_with_stats.sort('score', descending=True).group_by(['microcat_id', 'region_id']).head(200)

    cat_dict = defaultdict(list)
    for row in top_catalog.iter_rows(named=True):
        cat_dict[(row['microcat_id'], row['region_id'])].append((row['item_id'], row['score']))

    contacts = history.filter(pl.col('event_type') == 'first_text_message').select(['user_id', 'item_id']).unique()
    user_contacts = defaultdict(set)
    for row in contacts.iter_rows(named=True):
        user_contacts[row['user_id']].add(row['item_id'])

    views = history_train.filter(pl.col('event_type') == 'view').select(['user_id', 'item_id']).unique()
    user_views = defaultdict(set)
    for row in views.iter_rows(named=True):
        user_views[row['user_id']].add(row['item_id'])

    anchor_meta = {row['item_id']: (row['microcat_id'], row['region_id']) for row in catalog.select(['item_id', 'microcat_id', 'region_id']).iter_rows(named=True)}

    def generate_recommendations(req_df, filename):
        results = []
        for req in req_df.iter_rows(named=True):
            req_id, user_id, anchor = req['request_id'], req['user_id'], req['anchor_item_id']
            if anchor not in anchor_meta:
                results.append({'request_id': req_id, 'item_ids': ''})
                continue
            
            candidates = cat_dict.get(anchor_meta[anchor], [])
            bad_items = user_contacts.get(user_id, set())
            viewed = user_views.get(user_id, set())

            scored = []
            for item_id, score in candidates:
                if item_id == anchor or item_id in bad_items:
                    continue
                boost = 500 if item_id in viewed else 0
                scored.append((item_id, score + boost))

            scored.sort(key=lambda x: x[1], reverse=True)
            results.append({'request_id': req_id, 'item_ids': ' '.join([str(x[0]) for x in scored[:10]])})

        pl.DataFrame(results).write_csv(f'output/{filename}')

    generate_recommendations(requests, 'answer.csv')
    generate_recommendations(requests_extra, 'answer_extra.csv')

if __name__ == "__main__":
    main()
