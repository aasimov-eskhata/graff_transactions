import psycopg2
import pandas as pd
import os
from datetime import datetime

# === 1. Подключение к Greenplum ===
conn = psycopg2.connect(
    host="",
    port="",
    database="",
    user="",
    password=""
)

# === 2. Загружаем результаты кластеризации ===
print("Загрузка результатов кластеризации...")
output_dir = "/home/aasimov/geojson/output"
date_str = datetime.now().strftime("%Y-%m-%d")
clusters_file = os.path.join(output_dir, f"client_embeddings_clusters_{date_str}.csv")

clusters_df = pd.read_csv(clusters_file)
print(f"Загружено {len(clusters_df)} клиентов с кластерами")

# === 3. Получаем список всех текстовых колонок из оригинальной таблицы ===
print("\nПолучение списка закодированных колонок...")
query = """
        SELECT column_name
        FROM information_schema.columns
        WHERE table_schema = 'graff'
          AND table_name = 'client_features_expended'
          AND data_type IN ('character varying', 'text')
          AND column_name <> 'client_id'
        ORDER BY ordinal_position \
        """
text_columns = pd.read_sql(query, conn)['column_name'].tolist()
print(f"Найдено {len(text_columns)} текстовых колонок для декодирования")

# === 4. Загружаем все таблицы кодировок ===
print("\nЗагрузка таблиц кодировок...")
encodings = {}
for col in text_columns:
    encoding_table = f"graff.client_features_expended_{col}_encoding"
    try:
        enc_df = pd.read_sql(f"SELECT code, value FROM {encoding_table}", conn)
        encodings[col] = dict(zip(enc_df['code'], enc_df['value']))
        print(f"  ✓ {col}: {len(enc_df)} значений")
    except Exception as e:
        print(f"  ✗ {col}: {e}")

# === 5. Декодируем закодированные колонки ===
print("\nДекодирование данных...")
decoded_df = clusters_df.copy()

for col in text_columns:
    if col in decoded_df.columns and col in encodings:
        # Создаем новую колонку с декодированным значением
        decoded_col_name = f"{col}_decoded"
        decoded_df[decoded_col_name] = decoded_df[col].map(encodings[col])
        print(f"  ✓ Декодирована колонка: {col}")

# === 6. Сохраняем декодированные результаты ===
print("\nСохранение декодированных результатов...")
decoded_file = os.path.join(output_dir, f"client_clusters_decoded_{date_str}.csv")
decoded_df.to_csv(decoded_file, index=False)
print(f"✅ Декодированные данные сохранены: {decoded_file}")

# === 7. Создаем читаемый отчёт по кластерам ===
print("\nГенерация читаемого отчёта...")

# Выбираем важные колонки для отчёта
important_cols = [
    'client_id', 'cluster',
    'total_outgoing', 'unique_partners', 'avg_tx', 'tx_count',
    'loan_agreement_amt', 'effective_interest_rate', 'loan_cnt',
    'client_age', 'client_with_bank_mnth_cnt',
    'centrality'
]

# Добавляем декодированные колонки
decoded_cols = [
    'economic_sector_name_decoded',
    'loan_usage_region_name_decoded',
    'client_city_name_decoded',
    'loan_purpose_name_decoded',
    'product_type_decoded',
    'loan_industry_name_decoded',
    'client_segment_decoded',
    'loan_risk_group_decoded',
    'agreement_status_decoded'
]

# Фильтруем только существующие колонки
report_cols = [c for c in important_cols if c in decoded_df.columns]
report_cols += [c for c in decoded_cols if c in decoded_df.columns]

report_df = decoded_df[report_cols].copy()

# === 8. Создаём сводку по кластерам с читаемыми значениями ===
print("\nГенерация сводки по кластерам...")
cluster_summary = []

for cluster_id in sorted(decoded_df['cluster'].unique()):
    cluster_data = decoded_df[decoded_df['cluster'] == cluster_id]

    summary = {
        'Кластер': cluster_id,
        'Количество клиентов': len(cluster_data),
        'Средний оборот': f"{cluster_data['total_outgoing'].mean():,.0f}",
        'Средний возраст': f"{cluster_data['client_age'].mean():.0f}",
    }

    # Топ сектора экономики
    if 'economic_sector_name_decoded' in cluster_data.columns:
        top_sector = cluster_data['economic_sector_name_decoded'].mode()
        if len(top_sector) > 0:
            summary['Топ сектор'] = top_sector.iloc[0]

    # Топ регион
    if 'loan_usage_region_name_decoded' in cluster_data.columns:
        top_region = cluster_data['loan_usage_region_name_decoded'].mode()
        if len(top_region) > 0:
            summary['Топ регион'] = top_region.iloc[0]

    # Топ город
    if 'client_city_name_decoded' in cluster_data.columns:
        top_city = cluster_data['client_city_name_decoded'].mode()
        if len(top_city) > 0:
            summary['Топ город'] = top_city.iloc[0]

    # Топ продукт
    if 'product_type_decoded' in cluster_data.columns:
        top_product = cluster_data['product_type_decoded'].mode()
        if len(top_product) > 0:
            summary['Топ продукт'] = top_product.iloc[0]

    # Топ цель кредита
    if 'loan_purpose_name_decoded' in cluster_data.columns:
        top_purpose = cluster_data['loan_purpose_name_decoded'].mode()
        if len(top_purpose) > 0:
            summary['Топ цель кредита'] = top_purpose.iloc[0]

    cluster_summary.append(summary)

summary_df = pd.DataFrame(cluster_summary)

# === 9. Сохраняем отчёты ===
report_file = os.path.join(output_dir, f"client_clusters_report_{date_str}.csv")
summary_file = os.path.join(output_dir, f"cluster_summary_readable_{date_str}.csv")

report_df.to_csv(report_file, index=False)
summary_df.to_csv(summary_file, index=False)

# === 10. Выводим красивый отчёт ===
print("\n" + "=" * 100)
print("📊 ЧИТАЕМАЯ СВОДКА ПО КЛАСТЕРАМ")
print("=" * 100)
print(summary_df.to_string(index=False))

print("\n" + "=" * 100)
print("✅ ФАЙЛЫ СОХРАНЕНЫ")
print("=" * 100)
print(f"📄 Полные декодированные данные: {decoded_file}")
print(f"📄 Отчёт с важными колонками: {report_file}")
print(f"📄 Читаемая сводка: {summary_file}")

# === 11. Детальный анализ каждого кластера ===
print("\n" + "=" * 100)
print("🔍 ДЕТАЛЬНЫЙ АНАЛИЗ КЛАСТЕРОВ")
print("=" * 100)

for cluster_id in sorted(decoded_df['cluster'].unique()):
    cluster_data = decoded_df[decoded_df['cluster'] == cluster_id]

    print(f"\n{'=' * 100}")
    print(f"📌 КЛАСТЕР {cluster_id} — {len(cluster_data)} клиентов")
    print(f"{'=' * 100}")

    # Топ-5 секторов экономики
    if 'economic_sector_name_decoded' in cluster_data.columns:
        print("\n🏭 Топ-5 секторов экономики:")
        top_sectors = cluster_data['economic_sector_name_decoded'].value_counts().head(5)
        for sector, count in top_sectors.items():
            pct = count / len(cluster_data) * 100
            print(f"   • {sector}: {count} ({pct:.1f}%)")

    # Топ-5 регионов
    if 'loan_usage_region_name_decoded' in cluster_data.columns:
        print("\n📍 Топ-5 регионов использования кредитов:")
        top_regions = cluster_data['loan_usage_region_name_decoded'].value_counts().head(5)
        for region, count in top_regions.items():
            pct = count / len(cluster_data) * 100
            print(f"   • {region}: {count} ({pct:.1f}%)")

    # Топ-5 городов
    if 'client_city_name_decoded' in cluster_data.columns:
        print("\n🏙️ Топ-5 городов клиентов:")
        top_cities = cluster_data['client_city_name_decoded'].value_counts().head(5)
        for city, count in top_cities.items():
            pct = count / len(cluster_data) * 100
            print(f"   • {city}: {count} ({pct:.1f}%)")

    # Топ-5 целей кредитов
    if 'loan_purpose_name_decoded' in cluster_data.columns:
        print("\n🎯 Топ-5 целей кредитования:")
        top_purposes = cluster_data['loan_purpose_name_decoded'].value_counts().head(5)
        for purpose, count in top_purposes.items():
            pct = count / len(cluster_data) * 100
            print(f"   • {purpose}: {count} ({pct:.1f}%)")

    # Топ-5 продуктов
    if 'product_type_decoded' in cluster_data.columns:
        print("\n💼 Топ-5 продуктов:")
        top_products = cluster_data['product_type_decoded'].value_counts().head(5)
        for product, count in top_products.items():
            pct = count / len(cluster_data) * 100
            print(f"   • {product}: {count} ({pct:.1f}%)")

    # Распределение по рискам
    if 'loan_risk_group_decoded' in cluster_data.columns:
        print("\n⚠️ Распределение по рискам:")
        risk_dist = cluster_data['loan_risk_group_decoded'].value_counts().sort_index()
        for risk, count in risk_dist.items():
            pct = count / len(cluster_data) * 100
            print(f"   • {risk}: {count} ({pct:.1f}%)")

    # Сегменты клиентов
    if 'client_segment_decoded' in cluster_data.columns:
        print("\n👥 Сегменты клиентов:")
        segment_dist = cluster_data['client_segment_decoded'].value_counts()
        for segment, count in segment_dist.items():
            pct = count / len(cluster_data) * 100
            print(f"   • {segment}: {count} ({pct:.1f}%)")

conn.close()
print("\n🎉 Декодирование завершено!")