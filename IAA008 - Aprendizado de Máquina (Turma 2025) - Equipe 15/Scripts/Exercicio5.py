import warnings
warnings.filterwarnings("ignore")
warnings.simplefilter(action='ignore', category=FutureWarning)

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns

# Definir semente para reprodutibilidade
random_seed = 202557
np.random.seed(random_seed)

scaler = MinMaxScaler()

# Carregar e preprocessar o dataset
df = pd.read_csv('VeiculosDados.csv', sep=',')
df = df.drop('a', axis=1)  # Remover coluna 'a' conforme os dados anteriores
print('###################')
print('Conteúdo do arquivo - Veículos')
print(df.head())

# Separar features (assumindo que 'tipo' é o alvo e deve ser removido para clustering)
X = df.drop('tipo', axis=1)

# Escalonar os dados
columns = X.columns
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=columns)

# Aplicar K-means com 10 clusters
n_clusters = 10
kmeans = KMeans(n_clusters=n_clusters, random_state=random_seed)
clusters = kmeans.fit_predict(X_scaled)

# Adicionar os clusters ao dataframe original
df['cluster'] = clusters

# Exibir as 10 primeiras linhas com os clusters correspondentes em tabela
print("\n10 primeiras linhas do arquivo com o cluster correspondente:")
print(df[['Comp', 'Circ', 'DCirc', 'RadRa', 'PrAxisRa', 'MaxLRa', 'ScatRa', 'Elong', 'PrAxisRect', 'MaxLRect', 'ScVarMaxis', 'ScVarmaxis', 'RaGyr', 'SkewMaxis', 'Skewmaxis', 'Kurtmaxis', 'KurtMaxis', 'HollRa', 'tipo', 'cluster']].head(10).to_string())

# Calcular o silhouette score
silhouette_avg = silhouette_score(X_scaled, clusters)
print(f"\nSilhouette Score: {silhouette_avg:.4f}")

# Gerar gráfico de silhueta manual
sample_silhouette_values = silhouette_samples(X_scaled, clusters)

fig, ax1 = plt.subplots(1, 1)
fig.set_size_inches(10, 7)
y_lower = 10
for i in range(n_clusters):
    ith_cluster_silhouette_values = sample_silhouette_values[clusters == i]
    ith_cluster_silhouette_values.sort()
    size_cluster_i = ith_cluster_silhouette_values.shape[0]
    y_upper = y_lower + size_cluster_i
    color = cm.nipy_spectral(float(i) / n_clusters)
    ax1.fill_betweenx(np.arange(y_lower, y_upper), 0, ith_cluster_silhouette_values, facecolor=color, edgecolor=color, alpha=0.7)
    ax1.text(-0.05, y_lower + 0.5 * size_cluster_i, str(i))
    y_lower = y_upper + 10

ax1.set_title("Gráfico de Silhueta para K-means com 10 clusters")
ax1.set_xlabel("Coeficiente de Silhueta")
ax1.set_ylabel("Label do Cluster")
ax1.axvline(x=silhouette_avg, color="red", linestyle="--")
ax1.set_yticks([])
ax1.set_xticks([-0.1, 0, 0.2, 0.4, 0.6, 0.8, 1])
plt.show()

# Reduzir dimensionalidade para visualização melhor com PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Scatter plot com PCA para melhor visualização
plt.figure(figsize=(10, 6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters, cmap='viridis')
plt.xlabel('Componente Principal 1')
plt.ylabel('Componente Principal 2')
plt.title('Clusters de Veículos (K-means com 10 clusters - Visualização com PCA)')
plt.colorbar(label='Cluster')
plt.show()

# Lista de comandos emitidos (equivalente ao RStudio)
print("\nLista de comandos emitidos no RStudio para conseguir os resultados obtidos:")
commands = [
    "library(readr)",  # Para ler o CSV
    "df <- read.csv('VeiculosDados.csv', sep=',')",  # Carregar o dataset
    "df <- df[, -which(names(df) == 'a')]",  # Remover a coluna 'a'
    "X <- df[, -which(names(df) == 'tipo')]",  # Remover a coluna 'tipo' para clustering
    "X_scaled <- scale(X)",  # Escalonar os dados
    "set.seed(202557)",  # Definir semente
    "kmeans_result <- kmeans(X_scaled, centers=10)",  # Aplicar K-means com 10 clusters
    "df$cluster <- kmeans_result$cluster",  # Adicionar clusters ao dataframe
    "head(df[, c('Comp', 'Circ', 'DCirc', 'RadRa', 'PrAxisRa', 'MaxLRa', 'ScatRa', 'Elong', 'PrAxisRect', 'MaxLRect', 'ScVarMaxis', 'ScVarmaxis', 'RaGyr', 'SkewMaxis', 'Skewmaxis', 'Kurtmaxis', 'KurtMaxis', 'HollRa', 'tipo', 'cluster')], 10)",  # Exibir 10 primeiras linhas
    "plot(X_scaled[, 1], X_scaled[, 2], col=kmeans_result$cluster, main='Clusters de Veículos', xlab='Comp', ylab='Circ')"
]
for i, cmd in enumerate(commands, 1):
    print(f"{i}. {cmd}")