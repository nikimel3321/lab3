import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from sklearn.datasets import load_iris
import os

os.makedirs('results', exist_ok=True)
pd.set_option('display.max_columns', None)
print('1. Подготовка данных')
rng = np.random.default_rng(67)

A = rng.normal(0, 1, 1000)
B = rng.uniform(-3, 3, 1000)
C1 = rng.normal(-2, 0.5, 500)
C2 = rng.normal(2, 0.5, 500)
C = np.concatenate([C1, C2])
rng.shuffle(C)

samples = pd.DataFrame({'A': A, 'B': B, 'C': C})
samples.to_csv('results/samples.csv', index=False)
print('\nПервые пять строк выборок:')
print(samples.head())

iris = load_iris(as_frame=True)
df = iris.data.copy()
df.columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
df['species'] = iris.target.map(dict(enumerate(iris.target_names)))
df.to_csv('results/iris.csv', index=False)
print('\nПервые пять строк Iris:')
print(df.head())

print('Размер:', df.shape)
print('Типы столбцов:')
print(df.dtypes)
print('Пропуски:')
print(df.isna().sum())
print('Количество растений каждого вида:')
print(df['species'].value_counts())

print('\n2. Статистические характеристики')
stats_samples = samples.describe().T
stats_samples['range'] = stats_samples['max'] - stats_samples['min']
stats_samples['IQR'] = stats_samples['75%'] - stats_samples['25%']
stats_samples = stats_samples[['count', 'min', 'max', 'mean', '50%', 'std', '25%', '75%', 'range', 'IQR']]
stats_samples = stats_samples.rename(columns={'50%': 'median', '25%': 'Q1', '75%': 'Q3'})
stats_samples.to_csv('results/samples_statistics.csv')
print('\nХарактеристики выборок A, B и C:')
print(stats_samples.round(3))

columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
stats_iris = df[columns].describe().T
stats_iris['range'] = stats_iris['max'] - stats_iris['min']
stats_iris['IQR'] = stats_iris['75%'] - stats_iris['25%']
stats_iris = stats_iris[['count', 'min', 'max', 'mean', '50%', 'std', '25%', '75%', 'range', 'IQR']]
stats_iris = stats_iris.rename(columns={'50%': 'median', '25%': 'Q1', '75%': 'Q3'})
stats_iris.to_csv('results/iris_statistics.csv')
print('\nХарактеристики Iris:')
print(stats_iris.round(3))

groups = df.groupby('species')['petal_length']
group_stats = groups.agg(['count', 'mean', 'median', 'std'])
group_stats['Q1'] = groups.quantile(0.25)
group_stats['Q3'] = groups.quantile(0.75)
group_stats['IQR'] = group_stats['Q3'] - group_stats['Q1']
group_stats.to_csv('results/petal_length_statistics.csv')
print('\nДлина лепестка по видам:')
print(group_stats.round(3))

A_sorted = np.sort(A)
print('Первые пять:', A_sorted[:5].round(3))
print('Последние пять:', A_sorted[-5:].round(3))
print('Наибольшее стандартное отклонение:', stats_samples['std'].idxmax())
print('Наибольший IQR:', stats_iris['IQR'].idxmax())

print('\n3. Графики')
left = samples.min().min()
right = samples.max().max()
bins = np.linspace(left, right, 21)

fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)

for ax, name in zip(axes, samples.columns):
    values = samples[name]
    ax.hist(values, bins=bins, color='steelblue', edgecolor='white')
    ax.axvline(values.mean(), color='red', label='Среднее')
    ax.axvline(values.median(), color='orange', linestyle='--', label='Медиана')
    ax.set_title('Выборка ' + name)
    ax.set_xlabel('Значение (усл. ед.)')
    ax.set_xlim(left, right)
    ax.legend()

axes[0].set_ylabel('Число наблюдений')
fig.suptitle('Распределения синтетических данных')
plt.tight_layout()
plt.savefig('results/01_histograms.png', dpi=150)
plt.close()

fig, axes = plt.subplots(1, 3, figsize=(13, 4))

for ax, number in zip(axes, [5, 15, 40]):
    ax.hist(C, bins=number, range=(left, right), color='steelblue', edgecolor='white')
    ax.set_title(str(number) + ' интервалов')
    ax.set_xlabel('Значение (усл. ед.)')
    ax.set_ylabel('Число наблюдений')
    ax.set_xlim(left, right)

fig.suptitle('Гистограмма выборки C')
plt.tight_layout()
plt.savefig('results/02_histogram_bins.png', dpi=150)
plt.close()

counts = df['species'].value_counts().sort_index()
shares = counts / len(df)
labels = []

for name in counts.index:
    labels.append(f'{counts[name]} ({shares[name]:.1%})')

plt.figure(figsize=(7, 4))
bars = plt.bar(counts.index, counts.values, color=['steelblue', 'seagreen', 'darkorange'])
plt.bar_label(bars, labels=labels, padding=3)
plt.ylim(0, 60)
plt.title('Количество ирисов каждого вида')
plt.xlabel('Вид ириса')
plt.ylabel('Число растений')
plt.tight_layout()
plt.savefig('results/03_species.png', dpi=150)
plt.close()

fig = go.Figure(go.Bar(x=counts.index, y=counts.values, text=labels,
                       textposition='outside', marker_color=['steelblue', 'seagreen', 'darkorange']))
fig.update_layout(title='Количество ирисов каждого вида',
                  xaxis_title='Вид ириса', yaxis_title='Число растений',
                  yaxis_range=[0, 60])
fig.write_html('results/03_species.html', include_plotlyjs=True)

species = counts.index.tolist()
colors = ['steelblue', 'seagreen', 'darkorange']
data = []

for name in species:
    data.append(df[df['species'] == name]['petal_length'])

plt.figure(figsize=(7, 4))
plt.boxplot(data, whis=1.5)
plt.xticks([1, 2, 3], species)
plt.title('Длина лепестка по видам ирисов')
plt.xlabel('Вид ириса')
plt.ylabel('Длина лепестка (см)')
plt.tight_layout()
plt.savefig('results/04_boxplot.png', dpi=150)
plt.close()

plt.figure(figsize=(7, 5))

for name, color in zip(species, colors):
    part = df[df['species'] == name]
    plt.scatter(part['petal_length'], part['petal_width'], label=name, color=color, alpha=0.8)

plt.title('Связь длины и ширины лепестка')
plt.xlabel('Длина лепестка (см)')
plt.ylabel('Ширина лепестка (см)')
plt.legend()
plt.tight_layout()
plt.savefig('results/05_scatter.png', dpi=150)
plt.close()

fig = go.Figure()

for name, color in zip(species, colors):
    part = df[df['species'] == name]
    fig.add_trace(go.Scatter(x=part['petal_length'], y=part['petal_width'],
                             mode='markers', name=name, marker_color=color))

fig.update_layout(title='Связь длины и ширины лепестка',
                  xaxis_title='Длина лепестка (см)', yaxis_title='Ширина лепестка (см)')
fig.write_html('results/05_scatter.html', include_plotlyjs=True)

corr = df[columns].corr(method='pearson')
corr.to_csv('results/correlation.csv')

fig = go.Figure(go.Heatmap(z=corr.values, x=columns, y=columns,
                           zmin=-1, zmax=1, colorscale='RdBu', reversescale=True,
                           text=corr.round(2).values, texttemplate='%{text:.2f}',
                           colorbar=dict(title='r')))
fig.update_layout(title='Корреляции Пирсона признаков Iris',
                  xaxis_title='Признак', yaxis_title='Признак',
                  yaxis_autorange='reversed')
fig.write_html('results/06_correlation.html', include_plotlyjs=True)

max_corr = 0
pair = []

for i in range(len(columns)):
    for j in range(i + 1, len(columns)):
        value = corr.iloc[i, j]
        if abs(value) > abs(max_corr):
            max_corr = value
            pair = [columns[i], columns[j]]

print('Пара признаков:', pair)
print('Корреляция:', round(max_corr, 3))

plt.figure(figsize=(8, 5))

for name, color in zip(samples.columns, colors):
    values = samples[name]
    x = np.sort(values)
    y = np.arange(1, len(x) + 1) / len(x)
    x = np.concatenate(([left - 0.2], x, [right + 0.2]))
    y = np.concatenate(([0], y, [1]))
    plt.step(x, y, where='post', label=name, color=color)
    plt.axvline(values.median(), color=color, linestyle='--', alpha=0.7)

plt.axhline(0.5, color='gray', linestyle=':', label='Доля 0.5')
plt.title('Эмпирические функции распределения A, B и C')
plt.xlabel('Значение (усл. ед.)')
plt.ylabel('Накопленная доля наблюдений')
plt.ylim(-0.02, 1.02)
plt.legend()
plt.tight_layout()
plt.savefig('results/08a_ecdf_samples.png', dpi=150)
plt.close()

plt.figure(figsize=(8, 5))

for name, color in zip(species, colors):
    values = df[df['species'] == name]['petal_length']
    x = np.sort(values)
    y = np.arange(1, len(x) + 1) / len(x)
    x = np.concatenate(([0.8], x, [7.1]))
    y = np.concatenate(([0], y, [1]))
    plt.step(x, y, where='post', label=name, color=color)
    plt.axvline(values.median(), color=color, linestyle='--', alpha=0.7)

plt.axhline(0.5, color='gray', linestyle=':', label='Доля 0.5')
plt.axvline(4, color='black', linestyle=':', label='4 см')
plt.title('Эмпирические функции распределения длины лепестка')
plt.xlabel('Длина лепестка (см)')
plt.ylabel('Накопленная доля наблюдений')
plt.ylim(-0.02, 1.02)
plt.legend()
plt.tight_layout()
plt.savefig('results/08b_ecdf_iris.png', dpi=150)
plt.close()

for name in species:
    values = df[df['species'] == name]['petal_length']
    number = (values <= 4).sum()
    print(name, ':', number, 'из', len(values), '=', number / len(values))

print('\n5. Устойчивость среднего и медианы')
values = df[df['species'] == 'versicolor']['petal_length'].to_numpy()
n = len(values)
original_mean = np.mean(values)
original_median = np.median(values)

print('Количество растений:', n)
print('Исходное среднее:', round(original_mean, 3))
print('Исходная медиана:', round(original_median, 3))

means = []
medians = []

for i in range(1000):
    boot_sample = rng.choice(values, size=n, replace=True)
    means.append(np.mean(boot_sample))
    medians.append(np.median(boot_sample))

bootstrap = pd.DataFrame({'mean': means, 'median': medians})
bootstrap.to_csv('results/bootstrap.csv', index=False)
print('\nПервые пять бутстреп-выборок:')
print(bootstrap.head())

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
bins = np.linspace(bootstrap.min().min(), bootstrap.max().max(), 21)

axes[0].hist(bootstrap['mean'], bins=bins, color='steelblue', edgecolor='white')
axes[0].axvline(original_mean, color='red', label='Исходное среднее')
axes[0].set_title('Бутстреп средних')
axes[0].set_xlabel('Среднее (см)')
axes[0].set_ylabel('Число выборок')
axes[0].legend()

axes[1].hist(bootstrap['median'], bins=bins, color='seagreen', edgecolor='white')
axes[1].axvline(original_median, color='red', label='Исходная медиана')
axes[1].set_title('Бутстреп медиан')
axes[1].set_xlabel('Медиана (см)')
axes[1].legend()

fig.suptitle('Распределения среднего и медианы: versicolor')
plt.tight_layout()
plt.savefig('results/09_bootstrap.png', dpi=150)
plt.close()

print('\nСтандартные отклонения бутстрепа:')
print(bootstrap.std().round(3))

print('Готово. Таблицы и графики находятся в папке results.')
