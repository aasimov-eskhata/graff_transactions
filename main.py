import psycopg2
import pandas as pd
import networkx as nx
from karateclub import Node2Vec
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import numpy as np
import os
import time
from datetime import datetime
import pickle

# === 1. Подключение к Greenplum ===
conn = psycopg2.connect(
    host="",
    port="",
    database="",
    user="",
    password=""
)

# === 2. Загрузка данных ===
print("Загрузка данных...")
t0 = time.time()
links = pd.read_sql('SELECT * FROM graff.client_graph_links', conn)
features = pd.read_sql('SELECT * FROM graff.client_features_encoded', conn)
print(f"Загружено {len(links)} связей и {len(features)} клиентов за {time.time() - t0:.2f} сек")

# === 3. Приведение client_id к строкам ===
links['from_client'] = links['from_client'].astype(str)
links['to_client'] = links['to_client'].astype(str)
features['client_id'] = features['client_id'].astype(str)

# === 4. Строим граф ===
print("\nПостроение графа...")
G = nx.from_pandas_edgelist(
    links,
    source='from_client',
    target='to_client',
    edge_attr=['tx_count', 'total_amount'],
    create_using=nx.Graph()
)
print(f"Исходный граф: {G.number_of_nodes()} узлов, {G.number_of_edges()} рёбер")

# === 5. Удаляем изолированные узлы ===
isolated_nodes = list(nx.isolates(G))
if isolated_nodes:
    print(f"Удаление {len(isolated_nodes)} изолированных узлов...")
    G.remove_nodes_from(isolated_nodes)
    print(f"После удаления: {G.number_of_nodes()} узлов")

# === 6. Работаем с крупнейшей связной компонентой ===
if not nx.is_connected(G):
    print("Граф не связный, выделяем крупнейшую компоненту...")
    components = list(nx.connected_components(G))
    print(f"Найдено {len(components)} связных компонент")
    largest_cc = max(components, key=len)
    G = G.subgraph(largest_cc).copy()
    print(f"Крупнейшая компонента: {G.number_of_nodes()} узлов, {G.number_of_edges()} рёбер")
else:
    print("Граф связный ✓")

# === 7. Конвертируем в граф с числовыми узлами (требование karateclub) ===
print("\nПодготовка графа для Node2Vec...")
original_nodes = list(G.nodes())
node_to_id = {node: i for i, node in enumerate(original_nodes)}
id_to_node = {i: node for node, i in node_to_id.items()}

# Создаём граф с числовыми ID (karateclub требует узлы от 0 до N-1)
G_numeric = nx.Graph()
G_numeric.add_nodes_from(range(len(original_nodes)))
for u, v, data in G.edges(data=True):
    G_numeric.add_edge(node_to_id[u], node_to_id[v])

print(f"Числовой граф: {G_numeric.number_of_nodes()} узлов, {G_numeric.number_of_edges()} рёбер")

# === 8. Node2Vec: обучение или загрузка ===
output_dir = "/home/aasimov/geojson/output/node2vec"
os.makedirs(output_dir, exist_ok=True)
model_path = os.path.join(output_dir, "node2vec_model.pkl")

if os.path.exists(model_path):
    print("\n🧠 Найдена сохранённая модель Node2Vec — загружаем...")
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    print("✅ Модель успешно загружена.")
else:
    print("\n🚀 Обучение новой модели Node2Vec...")
    t1 = time.time()
    model = Node2Vec(
        walk_number=10,
        walk_length=80,
        dimensions=64,
        workers=4,
        window_size=5,
        epochs=5,
        p=1,
        q=1
    )
    model.fit(G_numeric)
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    print(f"✅ Node2Vec обучен за {time.time() - t1:.2f} сек и сохранён в {model_path}")

# Получаем эмбеддинги
embeddings_array = model.get_embedding()
print(f"Размерность эмбеддингов: {embeddings_array.shape}")

# === 9. Создаём DataFrame с оригинальными строковыми ID ===
embeddings = pd.DataFrame(
    embeddings_array,
    index=[id_to_node[i] for i in range(len(embeddings_array))]
)
embeddings.columns = [f"dim_{i}" for i in range(embeddings.shape[1])]
print(f"Эмбеддинги созданы для {len(embeddings)} клиентов")

# === 10. Фильтруем features по узлам графа ===
graph_nodes = set(original_nodes)
features_filtered = features[features['client_id'].isin(graph_nodes)].copy()
print(f"Клиентов с признаками в графе: {len(features_filtered)}")

# === 11. Объединяем эмбеддинги с признаками ===
emb_df = embeddings.join(features_filtered.set_index('client_id'), how='inner')
print(f"Итоговая таблица: {emb_df.shape}")

# Проверка на NaN
if emb_df.isnull().any().any():
    print("⚠️ Найдены NaN, заполняем нулями...")
    emb_df = emb_df.fillna(0)

# === 12. Подготовка признаков для кластеризации ===
print("\nПодготовка признаков для кластеризации...")

# Числовые признаки для кластеризации
numeric_features = [
    # Транзакционные фичи
    'unique_partners', 'total_outgoing', 'avg_tx', 'max_tx', 'tx_count',
    # Кредитные параметры
    'agreement_prc', 'loan_agreement_amt', 'effective_interest_rate', 'requested_amt',
    'first_agreement_prc',
    # Периоды и счетчики
    'abs_calc_reduced_interest_period_cnt', 'abs_calc_reduced_primary_debt_month_cnt',
    'ts_calc_reduced_interest_period_cnt', 'ts_calc_reduced_primary_debt_month_cnt',
    # Клиентские характеристики
    'client_age', 'loan_cnt', 'client_with_bank_mnth_cnt', 'client_employment_mnth_cnt',
]

# Категориальные признаки (закодированные)
categorical_features = [
    'project_type', 'client_credit_rating_code', 'economic_sector_name', 'economic_sector_code',
    'loan_usage_region_code', 'loan_usage_region_name', 'loan_extended_reason_name',
    'period_name', 'risk_disparity_type_name', 'risk_degree_code', 'product_type',
    'short_economy_sector_name', 'prev_loan_risk_group', 'agreement_status',
    'loan_kind_name', 'business_group', 'loan_purpose_name', 'loan_sector_name',
    'economy_sector_name', 'agreement_num', 'payment_loan_type', 'loan_risk_group',
    'loan_industry_name', 'currency_code', 'loan_type', 'industry_name',
    'client_segment', 'client_address_type_code', 'client_city_name', 'client_district_name',
    'client_city_type_name', 'client_street_name', 'client_gender_code',
    'client_group_id', 'client_sector_name', 'client_industry_segment_name',
    'client_industry_subsegment_name', 'client_marital_status', 'client_employment_type',
    'client_social_status', 'client_registration_city_name', 'client_registration_region_name'
]

# Булевые признаки
boolean_features = [
    'primary_debt_benefit_flg', 'interest_benefit_flg', 'loan_extended_period_flg',
    'tjs_currency_exchange_2_intrntnl_flg', 'allowed_credit_bureau_exchange_flg',
    'legal_procedure_flg'
]

# Собираем все доступные фичи
available_numeric = [f for f in numeric_features if f in emb_df.columns]
available_categorical = [f for f in categorical_features if f in emb_df.columns]
available_boolean = [f for f in boolean_features if f in emb_df.columns]

# Добавляем эмбеддинги
embedding_cols = [f"dim_{i}" for i in range(embeddings.shape[1])]

# Финальный список признаков для кластеризации
cluster_features = available_numeric + available_categorical + available_boolean + embedding_cols

print(f"Использовано признаков для кластеризации:")
print(f"  - Числовые: {len(available_numeric)}")
print(f"  - Категориальные: {len(available_categorical)}")
print(f"  - Булевые: {len(available_boolean)}")
print(f"  - Эмбеддинги: {len(embedding_cols)}")
print(f"  ИТОГО: {len(cluster_features)}")

# === 13. Стандартизация и кластеризация ===
print("\nКластеризация...")
X = StandardScaler().fit_transform(emb_df[cluster_features])
kmeans = KMeans(n_clusters=10, random_state=42, n_init=10, max_iter=300)
emb_df['cluster'] = kmeans.fit_predict(X)

print(f"Распределение по кластерам:")
print(emb_df['cluster'].value_counts().sort_index())

# === 14. Центральность узлов ===
print("\nВычисление центральности...")
centrality = nx.degree_centrality(G)
emb_df['centrality'] = emb_df.index.map(lambda x: centrality.get(x, 0))

# Для больших графов betweenness слишком медленный - используем другие метрики
print("Вычисление дополнительных метрик центральности...")

if G.number_of_nodes() < 5000:
    print("  Вычисление betweenness centrality...")
    betweenness = nx.betweenness_centrality(G, normalized=True)
    emb_df['betweenness'] = emb_df.index.map(lambda x: betweenness.get(x, 0))
else:
    print("  ⚠️ Граф слишком большой для betweenness, используем eigenvector centrality")
    try:
        eigenvector = nx.eigenvector_centrality(G, max_iter=100)
        emb_df['eigenvector'] = emb_df.index.map(lambda x: eigenvector.get(x, 0))
        print("  ✓ Eigenvector centrality вычислена")
    except:
        print("  ⚠️ Eigenvector centrality не сошлась, используем только degree")
        emb_df['eigenvector'] = emb_df['centrality']

# === 15. Генерация маркетинговых инсайтов ===
print("\nГенерация инсайтов...")
insights = []
for cluster_id, group in emb_df.groupby('cluster'):
    # === ТРАНЗАКЦИОННЫЕ МЕТРИКИ ===
    avg_outgoing = group['total_outgoing'].mean()
    median_outgoing = group['total_outgoing'].median()
    max_outgoing = group['total_outgoing'].max()
    avg_partners = group['unique_partners'].mean()
    median_partners = group['unique_partners'].median()
    max_partners = group['unique_partners'].max()
    avg_tx = group['avg_tx'].mean()
    median_tx = group['avg_tx'].median()
    max_tx = group['max_tx'].max()
    total_tx_count = group['tx_count'].sum()
    avg_tx_count = group['tx_count'].mean()

    # === СЕТЕВЫЕ МЕТРИКИ ===
    avg_centrality = group['centrality'].mean()
    max_centrality = group['centrality'].max()
    median_centrality = group['centrality'].median()
    avg_eigenvector = group.get('eigenvector', group['centrality']).mean()
    avg_betweenness = group.get('betweenness', pd.Series([0] * len(group))).mean()

    # === КРЕДИТНЫЕ ПАРАМЕТРЫ ===
    avg_loan_amt = group['loan_agreement_amt'].mean() if 'loan_agreement_amt' in group.columns else 0
    median_loan_amt = group['loan_agreement_amt'].median() if 'loan_agreement_amt' in group.columns else 0
    max_loan_amt = group['loan_agreement_amt'].max() if 'loan_agreement_amt' in group.columns else 0
    avg_requested_amt = group['requested_amt'].mean() if 'requested_amt' in group.columns else 0

    avg_interest_rate = group['effective_interest_rate'].mean() if 'effective_interest_rate' in group.columns else 0
    median_interest_rate = group[
        'effective_interest_rate'].median() if 'effective_interest_rate' in group.columns else 0
    min_interest_rate = group['effective_interest_rate'].min() if 'effective_interest_rate' in group.columns else 0

    avg_first_rate = group['first_agreement_prc'].mean() if 'first_agreement_prc' in group.columns else 0
    avg_current_rate = group['agreement_prc'].mean() if 'agreement_prc' in group.columns else 0

    avg_loan_cnt = group['loan_cnt'].mean() if 'loan_cnt' in group.columns else 0
    total_loan_volume = group['loan_agreement_amt'].sum() if 'loan_agreement_amt' in group.columns else 0

    # === ПЕРИОДЫ И ЛЬГОТЫ ===
    avg_reduced_interest_periods = group[
        'abs_calc_reduced_interest_period_cnt'].mean() if 'abs_calc_reduced_interest_period_cnt' in group.columns else 0
    avg_reduced_debt_months = group[
        'abs_calc_reduced_primary_debt_month_cnt'].mean() if 'abs_calc_reduced_primary_debt_month_cnt' in group.columns else 0

    benefit_interest_pct = (group['interest_benefit_flg'].sum() / len(
        group) * 100) if 'interest_benefit_flg' in group.columns else 0
    benefit_debt_pct = (group['primary_debt_benefit_flg'].sum() / len(
        group) * 100) if 'primary_debt_benefit_flg' in group.columns else 0
    extended_period_pct = (group['loan_extended_period_flg'].sum() / len(
        group) * 100) if 'loan_extended_period_flg' in group.columns else 0

    # === ДЕМОГРАФИЧЕСКИЕ ХАРАКТЕРИСТИКИ ===
    avg_age = group['client_age'].mean() if 'client_age' in group.columns else 0
    median_age = group['client_age'].median() if 'client_age' in group.columns else 0
    age_under_30_pct = ((group['client_age'] < 30).sum() / len(group) * 100) if 'client_age' in group.columns else 0
    age_30_50_pct = (((group['client_age'] >= 30) & (group['client_age'] < 50)).sum() / len(
        group) * 100) if 'client_age' in group.columns else 0
    age_over_50_pct = ((group['client_age'] >= 50).sum() / len(group) * 100) if 'client_age' in group.columns else 0

    male_pct = ((group['client_gender_code'] == 1).sum() / len(
        group) * 100) if 'client_gender_code' in group.columns else 0

    # === ЛОЯЛЬНОСТЬ И ОПЫТ ===
    avg_time_with_bank = group[
        'client_with_bank_mnth_cnt'].mean() if 'client_with_bank_mnth_cnt' in group.columns else 0
    median_time_with_bank = group[
        'client_with_bank_mnth_cnt'].median() if 'client_with_bank_mnth_cnt' in group.columns else 0
    new_clients_pct = ((group['client_with_bank_mnth_cnt'] < 12).sum() / len(
        group) * 100) if 'client_with_bank_mnth_cnt' in group.columns else 0
    loyal_clients_pct = ((group['client_with_bank_mnth_cnt'] >= 36).sum() / len(
        group) * 100) if 'client_with_bank_mnth_cnt' in group.columns else 0

    avg_employment_time = group[
        'client_employment_mnth_cnt'].mean() if 'client_employment_mnth_cnt' in group.columns else 0

    # === РИСК-ПРОФИЛЬ ===
    high_risk_pct = (
                (group['loan_risk_group'] >= 3).sum() / len(group) * 100) if 'loan_risk_group' in group.columns else 0
    low_risk_pct = (
                (group['loan_risk_group'] <= 1).sum() / len(group) * 100) if 'loan_risk_group' in group.columns else 0
    legal_procedure_pct = (
                group['legal_procedure_flg'].sum() / len(group) * 100) if 'legal_procedure_flg' in group.columns else 0

    avg_credit_rating = group['client_credit_rating_code'].mean() if 'client_credit_rating_code' in group.columns else 0

    # === ВАЛЮТА И МЕЖДУНАРОДНОСТЬ ===
    foreign_currency_pct = (group['tjs_currency_exchange_2_intrntnl_flg'].sum() / len(
        group) * 100) if 'tjs_currency_exchange_2_intrntnl_flg' in group.columns else 0
    credit_bureau_allowed_pct = (group['allowed_credit_bureau_exchange_flg'].sum() / len(
        group) * 100) if 'allowed_credit_bureau_exchange_flg' in group.columns else 0

    # === ОТРАСЛЕВОЕ РАСПРЕДЕЛЕНИЕ ===
    top_sectors = group['economic_sector_name'].value_counts().head(
        3).to_dict() if 'economic_sector_name' in group.columns else {}
    top_industries = group['loan_industry_name'].value_counts().head(
        3).to_dict() if 'loan_industry_name' in group.columns else {}

    # === ГЕОГРАФИЧЕСКОЕ РАСПРЕДЕЛЕНИЕ ===
    top_regions = group['loan_usage_region_name'].value_counts().head(
        3).to_dict() if 'loan_usage_region_name' in group.columns else {}
    top_cities = group['client_city_name'].value_counts().head(
        3).to_dict() if 'client_city_name' in group.columns else {}

    # === ПРОДУКТОВЫЙ ПРОФИЛЬ ===
    top_products = group['product_type'].value_counts().head(3).to_dict() if 'product_type' in group.columns else {}
    top_loan_purposes = group['loan_purpose_name'].value_counts().head(
        3).to_dict() if 'loan_purpose_name' in group.columns else {}

    # === АКТИВНЫЕ СТАТУСЫ ===
    active_agreements_pct = (
                (group['agreement_status'] == 1).sum() / len(group) * 100) if 'agreement_status' in group.columns else 0

    # === КЛЮЧЕВЫЕ КЛИЕНТЫ ===
    top_clients = group.sort_values('centrality', ascending=False).head(10).index.tolist()
    top_by_volume = group.sort_values('total_outgoing', ascending=False).head(5).index.tolist()
    top_by_partners = group.sort_values('unique_partners', ascending=False).head(5).index.tolist()

    insights.append({
        "cluster": cluster_id,
        "num_clients": len(group),

        # Транзакционные
        "avg_total_outgoing": round(avg_outgoing, 2),
        "median_total_outgoing": round(median_outgoing, 2),
        "max_total_outgoing": round(max_outgoing, 2),
        "avg_unique_partners": round(avg_partners, 2),
        "median_unique_partners": round(median_partners, 2),
        "max_unique_partners": int(max_partners),
        "avg_tx_amount": round(avg_tx, 2),
        "median_tx_amount": round(median_tx, 2),
        "max_tx_amount": round(max_tx, 2),
        "total_tx_count": int(total_tx_count),
        "avg_tx_count": round(avg_tx_count, 2),

        # Сетевые
        "avg_degree_centrality": round(avg_centrality, 4),
        "max_degree_centrality": round(max_centrality, 4),
        "median_degree_centrality": round(median_centrality, 4),
        "avg_eigenvector_centrality": round(avg_eigenvector, 4),
        "avg_betweenness_centrality": round(avg_betweenness, 4),

        # Кредитные
        "avg_loan_amount": round(avg_loan_amt, 2),
        "median_loan_amount": round(median_loan_amt, 2),
        "max_loan_amount": round(max_loan_amt, 2),
        "avg_requested_amount": round(avg_requested_amt, 2),
        "total_loan_volume": round(total_loan_volume, 2),
        "avg_interest_rate": round(avg_interest_rate, 2),
        "median_interest_rate": round(median_interest_rate, 2),
        "min_interest_rate": round(min_interest_rate, 2),
        "avg_first_agreement_rate": round(avg_first_rate, 2),
        "avg_current_agreement_rate": round(avg_current_rate, 2),
        "avg_loans_per_client": round(avg_loan_cnt, 2),

        # Льготы
        "avg_reduced_interest_periods": round(avg_reduced_interest_periods, 2),
        "avg_reduced_debt_months": round(avg_reduced_debt_months, 2),
        "interest_benefit_pct": round(benefit_interest_pct, 2),
        "debt_benefit_pct": round(benefit_debt_pct, 2),
        "extended_period_pct": round(extended_period_pct, 2),

        # Демография
        "avg_client_age": round(avg_age, 1),
        "median_client_age": round(median_age, 1),
        "age_under_30_pct": round(age_under_30_pct, 2),
        "age_30_50_pct": round(age_30_50_pct, 2),
        "age_over_50_pct": round(age_over_50_pct, 2),
        "male_pct": round(male_pct, 2),

        # Лояльность
        "avg_months_with_bank": round(avg_time_with_bank, 1),
        "median_months_with_bank": round(median_time_with_bank, 1),
        "new_clients_pct": round(new_clients_pct, 2),
        "loyal_clients_pct": round(loyal_clients_pct, 2),
        "avg_employment_months": round(avg_employment_time, 1),

        # Риск
        "high_risk_clients_pct": round(high_risk_pct, 2),
        "low_risk_clients_pct": round(low_risk_pct, 2),
        "legal_procedure_pct": round(legal_procedure_pct, 2),
        "avg_credit_rating": round(avg_credit_rating, 2),

        # Международность
        "foreign_currency_pct": round(foreign_currency_pct, 2),
        "credit_bureau_allowed_pct": round(credit_bureau_allowed_pct, 2),

        # Статусы
        "active_agreements_pct": round(active_agreements_pct, 2),

        # Топ распределения
        "top_sectors": str(top_sectors),
        "top_industries": str(top_industries),
        "top_regions": str(top_regions),
        "top_cities": str(top_cities),
        "top_products": str(top_products),
        "top_loan_purposes": str(top_loan_purposes),

        # Ключевые клиенты
        "top_central_clients": top_clients,
        "top_by_volume": top_by_volume,
        "top_by_partners": top_by_partners
    })

insights_df = pd.DataFrame(insights).sort_values('cluster')

# === 16. Вывод статистики ===
print("\n" + "=" * 100)
print("📊 КРАТКАЯ СТАТИСТИКА КЛАСТЕРИЗАЦИИ")
print("=" * 100)
summary_cols = ['cluster', 'num_clients', 'avg_total_outgoing', 'avg_unique_partners',
                'avg_loan_amount', 'avg_interest_rate', 'avg_client_age', 'high_risk_clients_pct']
print(insights_df[summary_cols].to_string(index=False))

print("\n" + "=" * 100)
print("🎯 ДЕТАЛЬНЫЙ ПРОФИЛЬ КЛАСТЕРОВ")
print("=" * 100)
for _, row in insights_df.iterrows():
    print(f"\n{'=' * 100}")
    print(f"📌 КЛАСТЕР {row['cluster']} — {row['num_clients']} КЛИЕНТОВ")
    print(f"{'=' * 100}")

    print(f"\n💰 ФИНАНСОВЫЕ ПОКАЗАТЕЛИ:")
    print(f"   Оборот:")
    print(
        f"      • Средний: {row['avg_total_outgoing']:,.0f} | Медиана: {row['median_total_outgoing']:,.0f} | Макс: {row['max_total_outgoing']:,.0f}")
    print(f"   Транзакции:")
    print(
        f"      • Средняя сумма: {row['avg_tx_amount']:,.0f} | Медиана: {row['median_tx_amount']:,.0f} | Макс: {row['max_tx_amount']:,.0f}")
    print(f"      • Всего транзакций: {row['total_tx_count']:,} | В среднем на клиента: {row['avg_tx_count']:.1f}")
    print(f"   Кредиты:")
    print(
        f"      • Средняя сумма: {row['avg_loan_amount']:,.0f} | Медиана: {row['median_loan_amount']:,.0f} | Макс: {row['max_loan_amount']:,.0f}")
    print(f"      • Запрошено в среднем: {row['avg_requested_amount']:,.0f}")
    print(f"      • Общий объем портфеля: {row['total_loan_volume']:,.0f}")
    print(f"      • Кредитов на клиента: {row['avg_loans_per_client']:.2f}")
    print(f"   Процентные ставки:")
    print(
        f"      • Средняя: {row['avg_interest_rate']:.2f}% | Медиана: {row['median_interest_rate']:.2f}% | Минимум: {row['min_interest_rate']:.2f}%")
    print(
        f"      • Первоначальная ставка: {row['avg_first_agreement_rate']:.2f}% | Текущая: {row['avg_current_agreement_rate']:.2f}%")

    print(f"\n🎁 ЛЬГОТЫ И РЕСТРУКТУРИЗАЦИЯ:")
    print(f"   • Льгота по процентам: {row['interest_benefit_pct']:.1f}% клиентов")
    print(f"   • Льгота по основному долгу: {row['debt_benefit_pct']:.1f}% клиентов")
    print(f"   • Продление срока: {row['extended_period_pct']:.1f}% клиентов")
    print(f"   • Средний льготный период (проценты): {row['avg_reduced_interest_periods']:.1f} мес")
    print(f"   • Средний льготный период (долг): {row['avg_reduced_debt_months']:.1f} мес")

    print(f"\n👥 ДЕМОГРАФИЯ И ПРОФИЛЬ:")
    print(f"   Возраст:")
    print(f"      • Средний: {row['avg_client_age']:.0f} лет | Медиана: {row['median_client_age']:.0f} лет")
    print(
        f"      • До 30 лет: {row['age_under_30_pct']:.1f}% | 30-50 лет: {row['age_30_50_pct']:.1f}% | 50+ лет: {row['age_over_50_pct']:.1f}%")
    print(f"   • Доля мужчин: {row['male_pct']:.1f}%")
    print(f"   • Средний стаж работы: {row['avg_employment_months']:.0f} месяцев")

    print(f"\n🤝 ЛОЯЛЬНОСТЬ И ОПЫТ:")
    print(
        f"   • Работают с банком: {row['avg_months_with_bank']:.0f} мес (медиана: {row['median_months_with_bank']:.0f} мес)")
    print(f"   • Новые клиенты (<1 года): {row['new_clients_pct']:.1f}%")
    print(f"   • Лояльные клиенты (3+ года): {row['loyal_clients_pct']:.1f}%")

    print(f"\n⚠️ РИСК-ПРОФИЛЬ:")
    print(f"   • Высокий риск: {row['high_risk_clients_pct']:.1f}% | Низкий риск: {row['low_risk_clients_pct']:.1f}%")
    print(f"   • Средний кредитный рейтинг: {row['avg_credit_rating']:.2f}")
    print(f"   • Судебные процедуры: {row['legal_procedure_pct']:.1f}% клиентов")
    print(f"   • Активные договора: {row['active_agreements_pct']:.1f}%")

    print(f"\n🌍 МЕЖДУНАРОДНАЯ АКТИВНОСТЬ:")
    print(f"   • Валютные операции: {row['foreign_currency_pct']:.1f}% клиентов")
    print(f"   • Согласие на обмен с БКИ: {row['credit_bureau_allowed_pct']:.1f}%")

    print(f"\n🔗 СЕТЕВАЯ АКТИВНОСТЬ:")
    print(f"   Партнёры:")
    print(
        f"      • Среднее: {row['avg_unique_partners']:.1f} | Медиана: {row['median_unique_partners']:.0f} | Максимум: {row['max_unique_partners']}")
    print(f"   Центральность:")
    print(
        f"      • Degree (средняя): {row['avg_degree_centrality']:.4f} | Максимум: {row['max_degree_centrality']:.4f}")
    print(f"      • Eigenvector: {row['avg_eigenvector_centrality']:.4f}")
    print(f"      • Betweenness: {row['avg_betweenness_centrality']:.4f}")

    print(f"\n📍 ГЕОГРАФИЯ И ОТРАСЛИ:")
    print(f"   • Топ секторы экономики: {row['top_sectors'][:100]}...")
    print(f"   • Топ отрасли: {row['top_industries'][:100]}...")
    print(f"   • Топ регионы использования: {row['top_regions'][:100]}...")
    print(f"   • Топ города клиентов: {row['top_cities'][:100]}...")

    print(f"\n💼 ПРОДУКТОВЫЙ ПРОФИЛЬ:")
    print(f"   • Топ продукты: {row['top_products'][:100]}...")
    print(f"   • Топ цели кредитов: {row['top_loan_purposes'][:100]}...")

    print(f"\n🏆 КЛЮЧЕВЫЕ КЛИЕНТЫ:")
    print(f"   По центральности (топ-5): {', '.join(map(str, row['top_central_clients'][:5]))}")
    print(f"   По объему (топ-5): {', '.join(map(str, row['top_by_volume'][:5]))}")
    print(f"   По партнёрам (топ-5): {', '.join(map(str, row['top_by_partners'][:5]))}")

# === 17. Сохраняем результаты ===
output_dir = "/home/aasimov/geojson/output"
os.makedirs(output_dir, exist_ok=True)

date_str = datetime.now().strftime("%Y-%m-%d")
output_embeddings = os.path.join(output_dir, f"client_embeddings_clusters_{date_str}.csv")
output_insights = os.path.join(output_dir, f"client_clusters_insights_{date_str}.csv")

emb_df.to_csv(output_embeddings, index_label="client_id")
insights_df.to_csv(output_insights, index=False)

print(f"\n" + "=" * 80)
print("✅ РЕЗУЛЬТАТЫ СОХРАНЕНЫ")
print("=" * 80)
print(f"📄 Эмбеддинги и кластеры: {output_embeddings}")
print(f"📄 Инсайты по кластерам: {output_insights}")
print(f"📊 Обработано клиентов: {len(emb_df)}")
print(f"📊 Кластеров: {emb_df['cluster'].nunique()}")
print(f"📊 Использовано признаков: {len(cluster_features)}")

conn.close()
print("\n🎉 Анализ завершён!")