import itertools
import matplotlib.pyplot as plt
import pandas as pd

# Dados do CSV hardcoded
data_str = '''LegPress;Gemeos;Afundo;Crucifixo
LegPress;Gemeos;Agachamento
Gemeos;LegPress;Afundo;Agachamento
Adutor;Agachamento;LegPress;Adutor
LegPress;Gemeos;Afundo;Bicicleta
LegPress;Gemeos;Agachamento
Gemeos;LegPress;Afundo;Bicicleta
Adutor;Agachamento;LegPress;Adutor
Extensor;AgachamentoSmith;Bicicleta;Esteira;Gemeos
Extensor;AgachamentoSmith;Bicicleta;Esteira;LegPress
Extensor;AgachamentoSmith;Bicicleta;Gemeos;LegPress
Extensor;Flexor;Bicicleta;Esteira;LegPress
Extensor;AgachamentoSmith;Gemeos;Esteira;LegPress
Extensor;AgachamentoSmith;Bicicleta;Esteira;LegPress
Extensor;Gemeos;Bicicleta;Esteira
LegPress;Gemeos;Afundo;Crucifixo
LegPress;Gemeos;Agachamento
Gemeos;LegPress;Afundo;Agachamento
Adutor;Agachamento;LegPress;Adutor
Extensor;AgachamentoSmith;Bicicleta;Esteira;Gemeos
Extensor;AgachamentoSmith;Bicicleta;Esteira;LegPress
Extensor;AgachamentoSmith;Bicicleta;Gemeos;Afundo
Extensor;Flexor;Bicicleta;Esteira;LegPress
Afundo;AgachamentoSmith;Gemeos;Esteira;LegPress
Extensor;AgachamentoSmith;Bicicleta;Esteira;LegPress
Extensor;Gemeos;Bicicleta;Esteira;Afundo'''

# Processar transações
transactions = [line.split(';') for line in data_str.split('\n') if line.strip()]
transactions = [frozenset(set(t)) for t in transactions]
n = len(transactions)

# Itens únicos
all_items = sorted(set(item for trans in transactions for item in trans))

# Função para calcular suporte
def get_support(itemset):
    return sum(1 for t in transactions if itemset <= t) / n

# Configuração
min_support = 0.1
min_confidence = 0.8  # Aumentado para 0.8

# Encontrar itemsets frequentes
frequent_itemsets = {}
for length in range(1, len(all_items) + 1):
    for combo in itertools.combinations(all_items, length):
        itemset = frozenset(combo)
        sup = get_support(itemset)
        if sup >= min_support:
            frequent_itemsets[itemset] = sup

# Gerar regras de associação
rules = []
for itemset, sup in frequent_itemsets.items():
    if len(itemset) < 2:
        continue
    for r in range(1, len(itemset)):
        for ante in itertools.combinations(itemset, r):
            antecedent = frozenset(ante)
            consequent = itemset - antecedent
            conf = sup / get_support(antecedent)
            if conf >= min_confidence:
                rules.append((antecedent, consequent, sup, conf))

# Salvar Itemsets Frequentes em CSV
itemsets_df = pd.DataFrame({
    'Itemset': [', '.join(sorted(itemset)) for itemset in frequent_itemsets.keys()],
    'Suporte': [f'{sup:.2f}' for sup in frequent_itemsets.values()]
})
itemsets_df.to_csv('itemsets_frequentes.csv', index=False)

# Salvar apenas as 10 principais regras de associação em CSV
top_rules = sorted(rules, key=lambda x: x[3], reverse=True)[:10]
rules_df = pd.DataFrame({
    'Antecedente': [', '.join(sorted(ante)) for ante, cons, sup, conf in top_rules],
    'Consequente': [', '.join(sorted(cons)) for ante, cons, sup, conf in top_rules],
    'Suporte': [f'{sup:.2f}' for ante, cons, sup, conf in top_rules],
    'Confiança': [f'{conf:.2f}' for ante, cons, sup, conf in top_rules]
})
rules_df.to_csv('regras_associacao.csv', index=False)

# Gerar gráfico das 5 regras com maior confiança
top_5_rules = sorted(rules, key=lambda x: x[3], reverse=True)[:5]
antecedents = [', '.join(sorted(a)) for a, c, s, conf in top_5_rules]
consequents = [', '.join(sorted(c)) for a, c, s, conf in top_5_rules]
rules_full = [f"{a} => {c}" for a, c in zip(antecedents, consequents)]
confidences = [conf for a, c, s, conf in top_5_rules]

plt.figure(figsize=(10, 6))
bars = plt.bar(rules_full, confidences, color='skyblue')
plt.xlabel('Regras (Antecedente => Consequente)')
plt.ylabel('Confiança')
plt.title('Top 5 Regras de Associação por Confiança')
plt.xticks(rotation=45, ha='right')
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.2f}',
             ha='center', va='bottom')
plt.tight_layout()
plt.savefig('top_5_rules.png')
plt.show()  # Descomente para visualizar no Python