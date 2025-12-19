import warnings
warnings.filterwarnings("ignore")
warnings.simplefilter(action='ignore', category=FutureWarning)

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Definir semente para reprodutibilidade
random_seed = 202557
np.random.seed(random_seed)

scaler = MinMaxScaler()

# Carregar e preprocessar o dataset comum
df = pd.read_csv('AdmissaoDados.csv', sep=',')

print('###################')
print('Conteúdo do arquivo - Admissão')
print(df.head())
print("Colunas disponíveis no dataset:", df.columns.tolist())  # Para depuração

# Gráfico de correlação
target_column = 'ChanceOfAdmit '
corr = df.drop(target_column, axis=1).corr(method='pearson')
sns.heatmap(corr, cmap='seismic', annot=True, fmt=".3f")
plt.show()

# Separar features e alvo (comum para todos os modelos)
y = df[target_column]
X = df.drop(columns=[target_column, 'num'])  # Remover 'num' além do alvo

columns = list(X.columns)
X = scaler.fit_transform(X)
X = pd.DataFrame(X, columns=columns)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=13)

# Lista para armazenar resultados
results = []

# Função para treinar e avaliar um modelo
def train_evaluate_model(model, param_grid, model_name, cv_param=None):
    grid = GridSearchCV(model, param_grid, n_jobs=-1, cv=cv_param, scoring='r2')
    grid.fit(X_train, y_train)
    y_pred = grid.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    pearson_cor, _ = pearsonr(y_test, y_pred)
    syx = np.sqrt(np.sum((y_test - y_pred)**2) / (len(y_test) - 2))  # Standard error of estimate
    method = "CV" if cv_param else "Hold-out"
    results.append((model_name, method, grid.best_params_, r2, syx, pearson_cor, rmse, mae))
    print(f"\nEXPERIMENTO {model_name} - {method}")
    print("Melhores parâmetros:", grid.best_params_)
    print("R2:", r2)
    print("Syx:", syx)
    print("Pearson:", pearson_cor)
    print("RMSE:", rmse)
    print("MAE:", mae)

    # Predição com casos novos (comum, mas salva por técnica)
    dados_novos_path = "AdmissaoNovosCasosParaPython.csv"
    try:
        dados_novos = pd.read_csv(dados_novos_path)
        print(f"Colunas no arquivo de novos casos: {dados_novos.columns.tolist()}")  # Depuração
        dados_novos_scaled = scaler.transform(dados_novos)
        predicoes = grid.predict(dados_novos_scaled)
        dados_novos['predicao'] = predicoes
        output_path = f"AdmissaoNovosCasosPredicoesemPython{model_name}.csv"
        dados_novos.to_csv(output_path, index=False)
        print(f"Predições para novos casos usando {model_name} - {method} salvas em '{output_path}'")
        print(dados_novos[['predicao']])
    except FileNotFoundError:
        print(f"Erro: O arquivo {dados_novos_path} não foi encontrado. Certifique-se de que ele está no diretório correto.")
    except ValueError as e:
        print(f"Erro na transformação dos dados novos: {e}. Verifique se as colunas correspondem às do treinamento: {columns}")

    return grid.best_estimator_, y_pred

# KNN CV (sem Hold-out, conforme tabela do PDF)
param_grid_knn = {'n_neighbors': list(range(2, 20, 2)), 'weights': ['uniform', 'distance'], 'algorithm': ['auto', 'ball_tree', 'kd_tree', 'brute']}
best_knn_cv, y_pred_knn_cv = train_evaluate_model(KNeighborsRegressor(), param_grid_knn, "KNN", cv_param=5)

# RNA Hold-out e CV
param_grid_rna = {'hidden_layer_sizes': [(100,)], 'max_iter': [500], 'activation': ['tanh'], 'solver': ['sgd'], 'alpha': [0.0001], 'learning_rate': ['constant'], 'random_state': [3]}
best_rna_holdout, y_pred_rna_holdout = train_evaluate_model(MLPRegressor(), param_grid_rna, "RNA", cv_param=None)
best_rna_cv, y_pred_rna_cv = train_evaluate_model(MLPRegressor(), param_grid_rna, "RNA", cv_param=5)

# SVM Hold-out e CV
param_grid_svm = {'C': [0.1, 1], 'kernel': ['rbf'], 'gamma': ['auto']}
best_svm_holdout, y_pred_svm_holdout = train_evaluate_model(SVR(), param_grid_svm, "SVM", cv_param=None)
best_svm_cv, y_pred_svm_cv = train_evaluate_model(SVR(), param_grid_svm, "SVM", cv_param=5)

# RF Hold-out e CV
param_grid_rf = {'n_estimators': list(range(100, 120, 10)), 'max_depth': list(range(1, 20, 10)), 'min_samples_split': list(range(1, 3, 1)), 'min_samples_leaf': list(range(1, 3, 1))}
best_rf_holdout, y_pred_rf_holdout = train_evaluate_model(RandomForestRegressor(), param_grid_rf, "RF", cv_param=None)
best_rf_cv, y_pred_rf_cv = train_evaluate_model(RandomForestRegressor(), param_grid_rf, "RF", cv_param=5)

# Ordenar resultados por R2 descendente
results_sorted = sorted(results, key=lambda x: x[3], reverse=True)

# Exibir tabela
print("\nTabela de Resultados (ordenada por R2 descendente):")
print("Técnica\tParâmetro\tR2\tSyx\tPearson\tRMSE\tMAE")
for tech, method, params, r2, syx, pearson, rmse, mae in results_sorted:
    print(f"{tech} - {method}\t{params}\t{r2:.4f}\t{syx:.4f}\t{pearson:.4f}\t{rmse:.4f}\t{mae:.4f}")

# Predição com a técnica de maior R2
best_tech, best_method, best_params, best_r2, best_syx, best_pearson, best_rmse, best_mae = results_sorted[0]
if best_tech == "KNN" and best_method == "CV":
    best_model = best_knn_cv
    y_pred_best = y_pred_knn_cv
elif best_tech == "RNA" and best_method == "Hold-out":
    best_model = best_rna_holdout
    y_pred_best = y_pred_rna_holdout
elif best_tech == "RNA" and best_method == "CV":
    best_model = best_rna_cv
    y_pred_best = y_pred_rna_cv
elif best_tech == "SVM" and best_method == "Hold-out":
    best_model = best_svm_holdout
    y_pred_best = y_pred_svm_holdout
elif best_tech == "SVM" and best_method == "CV":
    best_model = best_svm_cv
    y_pred_best = y_pred_svm_cv
elif best_tech == "RF" and best_method == "Hold-out":
    best_model = best_rf_holdout
    y_pred_best = y_pred_rf_holdout
elif best_tech == "RF" and best_method == "CV":
    best_model = best_rf_cv
    y_pred_best = y_pred_rf_cv

# Carregar novos casos (usando o arquivo comum)
dados_novos_path = "AdmissaoNovosCasosParaPython.csv"
try:
    dados_novos = pd.read_csv(dados_novos_path)
    print(f"Colunas no arquivo de novos casos: {dados_novos.columns.tolist()}")  # Depuração
    dados_novos_scaled = scaler.transform(dados_novos)
    predicoes = best_model.predict(dados_novos_scaled)
    dados_novos['predicao'] = predicoes
    output_path = "AdmissaoNovosCasosPredicoesemPythonMelhorTecnica.csv"
    dados_novos.to_csv(output_path, index=False)
    print(f"\nPredições para novos casos usando {best_tech} - {best_method} salvas em '{output_path}'")
    print(dados_novos[['predicao']])
except FileNotFoundError:
    print(f"Erro: O arquivo {dados_novos_path} não foi encontrado. Certifique-se de que ele está no diretório correto.")
except ValueError as e:
    print(f"Erro na transformação dos dados novos: {e}. Verifique se as colunas correspondem às do treinamento: {columns}")

# Gráfico de Resíduos para a técnica de maior R2
residuals = y_test - y_pred_best
plt.scatter(y_pred_best, residuals)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Valores Previstos')
plt.ylabel('Resíduos')
plt.title(f'Gráfico de Resíduos - {best_tech} {best_method}')
plt.show()

# Lista de comandos emitidos
print("\nLista de comandos emitidos no Python (equivalente ao RStudio):")
commands = [
    "import warnings; warnings.filterwarnings('ignore')",
    "import numpy as np",
    "import pandas as pd",
    "from sklearn.preprocessing import MinMaxScaler",
    "from sklearn.model_selection import train_test_split, GridSearchCV",
    "from sklearn.neighbors import KNeighborsRegressor",
    "from sklearn.neural_network import MLPRegressor",
    "from sklearn.svm import SVR",
    "from sklearn.ensemble import RandomForestRegressor",
    "from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error",
    "from scipy.stats import pearsonr",
    "import matplotlib.pyplot as plt",
    "import seaborn as sns",
    "import joblib",
    "np.random.seed(202557)",
    "df = pd.read_csv('AdmissaoDados.csv', sep=',')",
    "corr = df.drop('ChanceOfAdmit ', axis=1).corr(method='pearson')",
    "sns.heatmap(corr, cmap='seismic', annot=True, fmt='.3f')",
    "plt.show()",
    "y = df['ChanceOfAdmit ']",
    "X = df.drop(columns=['ChanceOfAdmit ', 'num'])",
    "scaler = MinMaxScaler()",
    "X = scaler.fit_transform(X)",
    "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=13)",
    "# Definição de param_grid_knn, param_grid_rna, param_grid_svm, param_grid_rf",
    "# Chamadas para train_evaluate_model para KNN, RNA, SVM, RF com Hold-out e CV=5",
    "# results_sorted = sorted(results, key=lambda x: x[3], reverse=True)",
    "# Exibição da tabela de resultados",
    "dados_novos = pd.read_csv('AdmissaoNovosCasosParaPython.csv')",
    "dados_novos_scaled = scaler.transform(dados_novos)",
    "predicoes = best_model.predict(dados_novos_scaled)",
    "dados_novos['predicao'] = predicoes",
    "dados_novos.to_csv('AdmissaoNovosCasosPredicoesemPythonMelhorTecnica.csv', index=False)",
    "residuals = y_test - y_pred_best",
    "plt.scatter(y_pred_best, residuals)",
    "plt.axhline(y=0, color='r', linestyle='--')",
    "plt.xlabel('Valores Previstos')",
    "plt.ylabel('Resíduos')",
    "plt.title(f'Gráfico de Resíduos - {best_tech} {best_method}')",
    "plt.show()"
]
for i, cmd in enumerate(commands, 1):
    print(f"{i}. {cmd}")