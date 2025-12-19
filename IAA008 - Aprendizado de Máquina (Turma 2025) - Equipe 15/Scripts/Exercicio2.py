import warnings
warnings.filterwarnings("ignore")
warnings.simplefilter(action='ignore', category=FutureWarning)

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Definir semente para reprodutibilidade
random_seed = 202557
np.random.seed(random_seed)

scaler = MinMaxScaler()
le = LabelEncoder()

# Carregar e preprocessar o dataset comum
df = pd.read_csv('DiabetesDados.csv', sep=',')

print('###################')
print('Conteúdo do arquivo - Diabetes')
print(df.head())

# Gráfico de correlação
corr = df.drop('diabetes', axis=1).corr(method='pearson')
sns.heatmap(corr, cmap='seismic', annot=True, fmt=".3f")
plt.show()

# Separar features e alvo (comum para todos os modelos)
y = df['diabetes']
X = df.drop(columns=['diabetes', 'num'])  # Remover 'num' além de 'diabetes'

columns = list(X.columns)
X = scaler.fit_transform(X)
X = pd.DataFrame(X, columns=columns)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=13)

# Lista para armazenar resultados
results = []

# Função para treinar e avaliar um modelo
def train_evaluate_model(model, param_grid, model_name, cv_param=None):
    grid = GridSearchCV(model, param_grid, n_jobs=-1, cv=cv_param)
    grid.fit(X_train, y_train)
    y_pred = grid.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    method = "CV" if cv_param else "Hold-out"
    results.append((model_name, method, grid.best_params_, acc, conf_matrix))

    print(f"\nEXPERIMENTO {model_name} - {method}")
    print("Melhores parâmetros:", grid.best_params_)
    print("Acurácia:", acc)
    print(f"Matriz de Confusão - {model_name} {method}:\n", conf_matrix)
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.xlabel('Previsto')
    plt.ylabel('Corretos')
    plt.title(f'Matriz de Confusão - {model_name} {method}')
    class_names = np.unique(y_test)
    plt.xticks(np.arange(len(class_names)), class_names, rotation=45)
    plt.yticks(np.arange(len(class_names)), class_names)
    plt.show()

    # Predição com casos novos
    dados_novos_path = "DiabetesNovosCasosPython.csv"
    try:
        dados_novos = pd.read_csv(dados_novos_path)
        dados_novos_scaled = scaler.transform(dados_novos)
        predicoes = grid.predict(dados_novos_scaled)
        dados_novos['predicao'] = predicoes
        output_path = f"DiabetesNovosCasosPredicoesemPython{model_name}.csv"
        dados_novos.to_csv(output_path, index=False)
        print(f"Predições para novos casos usando {model_name} - {method} salvas em '{output_path}'")
        print(dados_novos[['predicao']])
    except FileNotFoundError:
        print(f"Erro: O arquivo {dados_novos_path} não foi encontrado. Certifique-se de que ele está no diretório correto.")
    except ValueError as e:
        print(f"Erro na transformação dos dados novos: {e}. Verifique se as colunas correspondem às do treinamento.")

    return grid.best_estimator_

# KNN CV (sem Hold-out, conforme tabela do PDF)
param_grid_knn = {'n_neighbors': list(range(2, 20, 2)), 'weights': ['uniform', 'distance'], 'algorithm': ['auto', 'ball_tree', 'kd_tree', 'brute']}
best_knn_cv = train_evaluate_model(KNeighborsClassifier(), param_grid_knn, "KNN", cv_param=5)

# RNA Hold-out e CV
param_grid_rna = {'hidden_layer_sizes': [(100,)], 'max_iter': [500], 'activation': ['tanh'], 'solver': ['sgd'], 'alpha': [0.0001], 'learning_rate': ['constant'], 'random_state': [3]}
best_rna_holdout = train_evaluate_model(MLPClassifier(), param_grid_rna, "RNA", cv_param=None)
best_rna_cv = train_evaluate_model(MLPClassifier(), param_grid_rna, "RNA", cv_param=5)

# SVM Hold-out e CV
param_grid_svm = {'C': [0.1, 1], 'kernel': ['rbf'], 'gamma': ['auto']}
best_svm_holdout = train_evaluate_model(SVC(), param_grid_svm, "SVM", cv_param=None)
best_svm_cv = train_evaluate_model(SVC(), param_grid_svm, "SVM", cv_param=5)

# RF Hold-out e CV
param_grid_rf = {'n_estimators': list(range(100, 120, 10)), 'max_depth': list(range(1, 20, 10)), 'min_samples_split': list(range(1, 3, 1)), 'min_samples_leaf': list(range(1, 3, 1))}
best_rf_holdout = train_evaluate_model(RandomForestClassifier(), param_grid_rf, "RF", cv_param=None)
best_rf_cv = train_evaluate_model(RandomForestClassifier(), param_grid_rf, "RF", cv_param=5)

# Ordenar resultados por acurácia descendente
results_sorted = sorted(results, key=lambda x: x[3], reverse=True)

# Exibir tabela
print("\nTabela de Resultados (ordenada por acurácia descendente):")
print("Técnica\tParâmetro\tAcurácia\tMatriz de Confusão")
for tech, method, params, acc, matrix in results_sorted:
    print(f"{tech} - {method}\t{params}\t{acc:.4f}\t{matrix}")

# Predição com a técnica de maior acurácia
best_tech, best_method, best_params, best_acc, best_matrix = results_sorted[0]
if best_tech == "KNN" and best_method == "CV":
    best_model = best_knn_cv
elif best_tech == "RNA" and best_method == "Hold-out":
    best_model = best_rna_holdout
elif best_tech == "RNA" and best_method == "CV":
    best_model = best_rna_cv
elif best_tech == "SVM" and best_method == "Hold-out":
    best_model = best_svm_holdout
elif best_tech == "SVM" and best_method == "CV":
    best_model = best_svm_cv
elif best_tech == "RF" and best_method == "Hold-out":
    best_model = best_rf_holdout
elif best_tech == "RF" and best_method == "CV":
    best_model = best_rf_cv

# Carregar novos casos (usando o arquivo comum)
dados_novos_path = "DiabetesNovosCasosPython.csv"
try:
    dados_novos = pd.read_csv(dados_novos_path)
    dados_novos_scaled = scaler.transform(dados_novos)
    predicoes = best_model.predict(dados_novos_scaled)
    dados_novos['predicao'] = predicoes
    output_path = "DiabetesNovosCasosPredicoesemPythonMelhorTecnica.csv"
    dados_novos.to_csv(output_path, index=False)
    print(f"\nPredições para novos casos usando {best_tech} - {best_method} salvas em '{output_path}'")
    print(dados_novos[['predicao']])
except FileNotFoundError:
    print(f"Erro: O arquivo {dados_novos_path} não foi encontrado. Certifique-se de que ele está no diretório correto.")
except ValueError as e:
    print(f"Erro na transformação dos dados novos: {e}. Verifique se as colunas correspondem às do treinamento.")

# Lista de comandos emitidos
print("\nLista de comandos emitidos no Python (equivalente ao RStudio):")
commands = [
    "import warnings; warnings.filterwarnings('ignore')",
    "import numpy as np",
    "import pandas as pd",
    "from sklearn.preprocessing import MinMaxScaler, LabelEncoder",
    "from sklearn.model_selection import train_test_split, GridSearchCV",
    "from sklearn.neighbors import KNeighborsClassifier",
    "from sklearn.neural_network import MLPClassifier",
    "from sklearn.svm import SVC",
    "from sklearn.ensemble import RandomForestClassifier",
    "from sklearn.metrics import accuracy_score, confusion_matrix",
    "import matplotlib.pyplot as plt",
    "import seaborn as sns",
    "import joblib",
    "np.random.seed(202557)",
    "df = pd.read_csv('DiabetesDados.csv', sep=',')",
    "corr = df.drop('diabetes', axis=1).corr(method='pearson')",
    "sns.heatmap(corr, cmap='seismic', annot=True, fmt='.3f')",
    "plt.show()",
    "y = df['diabetes']",
    "X = df.drop(columns=['diabetes', 'num'])",
    "scaler = MinMaxScaler()",
    "X = scaler.fit_transform(X)",
    "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=13)",
    "# Definição de param_grid_knn, param_grid_rna, param_grid_svm, param_grid_rf",
    "# Chamadas para train_evaluate_model para KNN, RNA, SVM, RF com Hold-out e CV=5",
    "# results_sorted = sorted(results, key=lambda x: x[3], reverse=True)",
    "# Exibição da tabela de resultados",
    "dados_novos = pd.read_csv('DiabetesNovosCasosPython.csv')",
    "dados_novos_scaled = scaler.transform(dados_novos)",
    "predicoes = best_model.predict(dados_novos_scaled)",
    "dados_novos['predicao'] = predicoes",
    "dados_novos.to_csv('DiabetesNovosCasosPredicoesemPythonMelhorTecnica.csv', index=False)"
]
for i, cmd in enumerate(commands, 1):
    print(f"{i}. {cmd}")