import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import PCA
from sentence_transformers import SentenceTransformer
import seaborn as sns
from matplotlib.patches import FancyBboxPatch
import warnings
warnings.filterwarnings('ignore')

# Configuração para melhor visualização
plt.rcParams['figure.figsize'] = (14, 10)
plt.rcParams['font.size'] = 10
sns.set_style("whitegrid")

class VectorRepresentationComparison:
    def __init__(self):
        """
        Classe para comparar diferentes representações vetoriais de texto
        """
        # Texto de exemplo: frases sobre tecnologia e carros 
        self.sentences = [
            "O carro elétrico é o futuro da mobilidade sustentável",
            "Veículos elétricos representam o futuro do transporte",
            "A inteligência artificial está revolucionando a indústria automotiva",
            "Sistemas de IA transformam completamente os automóveis modernos",
            "A segurança no trânsito é prioridade máxima para fabricantes",
            "Fabricantes de veículos priorizam a segurança dos motoristas",
            "A tecnologia de direção autônoma usa sensores avançados",
            "Carros autônomos dependem de múltiplos sensores inteligentes"
        ]
        
        # Labels para identificação
        self.labels = [
            "Elétrico 1",
            "Elétrico 2", 
            "IA 1",
            "IA 2",
            "Segurança 1",
            "Segurança 2",
            "Autônomo 1",
            "Autônomo 2"
        ]
        
        # Cores para cada par de sentenças similares
        self.colors = [
            '#FF6B6B', '#FF6B6B',  # Vermelho para "elétrico"
            '#4ECDC4', '#4ECDC4',  # Azul-verde para "IA"
            '#FFE66D', '#FFE66D',  # Amarelo para "segurança"
            '#95E1D3', '#95E1D3'   # Verde-água para "autônomo"
        ]
        
        print("=" * 80)
        print("COMPARAÇÃO DE MODELOS VETORIAIS")
        print("=" * 80)
        print(f"\nNúmero de sentenças: {len(self.sentences)}")
        print("\nSentenças analisadas:")
        for i, (label, sentence) in enumerate(zip(self.labels, self.sentences)):
            print(f"{i+1}. [{label}]: {sentence}")
        print("\n" + "=" * 80)
    
    def vectorize_tfidf(self):
        """
        Modelo 1: TF-IDF (Term Frequency-Inverse Document Frequency)
        - Baseado em frequência de termos
        - Não captura semântica profunda
        - Vetores esparsos
        """
        print("\n🔹 MODELO 1: TF-IDF")
        print("-" * 80)
        
        vectorizer = TfidfVectorizer(
            max_features=100,
            ngram_range=(1, 2),  # unigrams e bigrams
            min_df=1
        )
        
        vectors = vectorizer.fit_transform(self.sentences).toarray()
        
        print(f"Dimensão dos vetores: {vectors.shape}")
        print(f"Número de features (termos): {len(vectorizer.get_feature_names_out())}")
        print(f"Esparsidade média: {(vectors == 0).sum() / vectors.size * 100:.2f}%")
        print(f"\nPrimeiros 10 termos do vocabulário:")
        print(vectorizer.get_feature_names_out()[:10])
        
        return vectors, "TF-IDF (Frequência de Termos)"
    
    def vectorize_bow(self):
        """
        Modelo alternativo 1: Bag of Words
        - Contagem simples de palavras
        - Mais simples que TF-IDF
        """
        print("\n🔹 MODELO ALTERNATIVO: Bag of Words")
        print("-" * 80)
        
        vectorizer = CountVectorizer(
            max_features=100,
            ngram_range=(1, 2)
        )
        
        vectors = vectorizer.fit_transform(self.sentences).toarray()
        
        print(f"Dimensão dos vetores: {vectors.shape}")
        print(f"Número de features: {len(vectorizer.get_feature_names_out())}")
        
        return vectors, "Bag of Words (Contagem)"
    
    def vectorize_sentence_transformer(self):
        """
        Modelo 2: Sentence Transformers (BERT-based)
        - Baseado em deep learning
        - Captura semântica profunda
        - Vetores densos
        """
        print("\n🔹 MODELO 2: Sentence Transformers (BERT)")
        print("-" * 80)
        
        # Usa modelo pré-treinado multilíngue
        model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        
        vectors = model.encode(self.sentences)
        
        print(f"Dimensão dos vetores: {vectors.shape}")
        print(f"Vetores densos (não-esparsos)")
        print(f"Modelo pré-treinado: paraphrase-multilingual-MiniLM-L12-v2")
        
        return vectors, "Sentence Transformers (Embeddings Semânticos)"
    
    def apply_pca(self, vectors, n_components=2):
        """
        Aplica PCA para reduzir dimensionalidade para 2D
        """
        pca = PCA(n_components=n_components)
        vectors_2d = pca.fit_transform(vectors)
        
        explained_variance = pca.explained_variance_ratio_
        
        print(f"\nVariância explicada pela componente 1: {explained_variance[0]*100:.2f}%")
        print(f"Variância explicada pela componente 2: {explained_variance[1]*100:.2f}%")
        print(f"Variância total explicada: {sum(explained_variance)*100:.2f}%")
        
        return vectors_2d, explained_variance
    
    def calculate_similarities(self, vectors):
        """
        Calcula similaridade de cosseno entre vetores
        """
        from sklearn.metrics.pairwise import cosine_similarity
        
        similarities = cosine_similarity(vectors)
        
        return similarities
    
    def plot_vectors_2d(self, vectors_2d, title, filename, explained_variance):
        """
        Plota os vetores em 2D após PCA
        """
        fig, ax = plt.subplots(figsize=(14, 10))
        
        # Plota os pontos
        for i, (x, y) in enumerate(vectors_2d):
            ax.scatter(x, y, c=self.colors[i], s=500, alpha=0.7, 
                      edgecolors='black', linewidth=2, zorder=3)
            
            # Adiciona labels
            ax.annotate(self.labels[i], 
                       (x, y), 
                       fontsize=11, 
                       fontweight='bold',
                       ha='center', 
                       va='center',
                       zorder=4)
        
        # Adiciona vetores do origem
        for i, (x, y) in enumerate(vectors_2d):
            ax.arrow(0, 0, x*0.95, y*0.95, 
                    head_width=0.15, 
                    head_length=0.1, 
                    fc=self.colors[i], 
                    ec=self.colors[i], 
                    alpha=0.3, 
                    linewidth=2,
                    zorder=1)
        
        # Adiciona linhas conectando pares similares
        similar_pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]
        for idx1, idx2 in similar_pairs:
            x_values = [vectors_2d[idx1][0], vectors_2d[idx2][0]]
            y_values = [vectors_2d[idx1][1], vectors_2d[idx2][1]]
            ax.plot(x_values, y_values, 'k--', alpha=0.3, linewidth=1.5, zorder=2)
        
        # Adiciona origem
        ax.scatter(0, 0, c='black', s=200, marker='x', linewidth=3, zorder=5, label='Origem')
        
        # Configurações do plot
        ax.set_xlabel(f'Componente Principal 1 ({explained_variance[0]*100:.1f}% var.)', 
                     fontsize=13, fontweight='bold')
        ax.set_ylabel(f'Componente Principal 2 ({explained_variance[1]*100:.1f}% var.)', 
                     fontsize=13, fontweight='bold')
        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.axhline(y=0, color='k', linewidth=0.8, alpha=0.5)
        ax.axvline(x=0, color='k', linewidth=0.8, alpha=0.5)
        
        # Legenda de cores
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#FF6B6B', label='Carros Elétricos'),
            Patch(facecolor='#4ECDC4', label='Inteligência Artificial'),
            Patch(facecolor='#FFE66D', label='Segurança'),
            Patch(facecolor='#95E1D3', label='Direção Autônoma')
        ]
        ax.legend(handles=legend_elements, loc='best', fontsize=11, framealpha=0.9)
        
        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"\n Imagem salva: {filename}")
        plt.show()
    
    def plot_similarity_matrix(self, similarities, title, filename):
        """
        Plota matriz de similaridade como heatmap
        """
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Cria heatmap
        im = ax.imshow(similarities, cmap='RdYlGn', vmin=0, vmax=1, aspect='auto')
        
        # Adiciona colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Similaridade de Cosseno', rotation=270, labelpad=25, fontsize=12, fontweight='bold')
        
        # Configura ticks
        ax.set_xticks(np.arange(len(self.labels)))
        ax.set_yticks(np.arange(len(self.labels)))
        ax.set_xticklabels(self.labels, rotation=45, ha='right')
        ax.set_yticklabels(self.labels)
        
        # Adiciona valores nas células
        for i in range(len(self.labels)):
            for j in range(len(self.labels)):
                text = ax.text(j, i, f'{similarities[i, j]:.2f}',
                             ha="center", va="center", 
                             color="black" if similarities[i, j] < 0.7 else "white",
                             fontsize=10, fontweight='bold')
        
        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f" Imagem salva: {filename}")
        plt.show()
    
    def plot_comparison(self, vectors1_2d, vectors2_2d, title1, title2, filename, exp_var1, exp_var2):
        """
        Plota comparação lado a lado dos dois modelos
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 9))
        
        # Plot 1: Primeiro modelo
        for i, (x, y) in enumerate(vectors1_2d):
            ax1.scatter(x, y, c=self.colors[i], s=500, alpha=0.7, 
                       edgecolors='black', linewidth=2, zorder=3)
            ax1.annotate(self.labels[i], (x, y), fontsize=10, fontweight='bold',
                        ha='center', va='center', zorder=4)
            ax1.arrow(0, 0, x*0.95, y*0.95, head_width=0.15, head_length=0.1,
                     fc=self.colors[i], ec=self.colors[i], alpha=0.3, linewidth=2, zorder=1)
        
        similar_pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]
        for idx1, idx2 in similar_pairs:
            ax1.plot([vectors1_2d[idx1][0], vectors1_2d[idx2][0]], 
                    [vectors1_2d[idx1][1], vectors1_2d[idx2][1]], 
                    'k--', alpha=0.3, linewidth=1.5, zorder=2)
        
        ax1.scatter(0, 0, c='black', s=200, marker='x', linewidth=3, zorder=5)
        ax1.set_xlabel(f'PC1 ({exp_var1[0]*100:.1f}%)', fontsize=12, fontweight='bold')
        ax1.set_ylabel(f'PC2 ({exp_var1[1]*100:.1f}%)', fontsize=12, fontweight='bold')
        ax1.set_title(title1, fontsize=14, fontweight='bold', pad=15)
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.axhline(y=0, color='k', linewidth=0.8, alpha=0.5)
        ax1.axvline(x=0, color='k', linewidth=0.8, alpha=0.5)
        
        # Plot 2: Segundo modelo
        for i, (x, y) in enumerate(vectors2_2d):
            ax2.scatter(x, y, c=self.colors[i], s=500, alpha=0.7, 
                       edgecolors='black', linewidth=2, zorder=3)
            ax2.annotate(self.labels[i], (x, y), fontsize=10, fontweight='bold',
                        ha='center', va='center', zorder=4)
            ax2.arrow(0, 0, x*0.95, y*0.95, head_width=0.01, head_length=0.008,
                     fc=self.colors[i], ec=self.colors[i], alpha=0.3, linewidth=2, zorder=1)
        
        for idx1, idx2 in similar_pairs:
            ax2.plot([vectors2_2d[idx1][0], vectors2_2d[idx2][0]], 
                    [vectors2_2d[idx1][1], vectors2_2d[idx2][1]], 
                    'k--', alpha=0.3, linewidth=1.5, zorder=2)
        
        ax2.scatter(0, 0, c='black', s=200, marker='x', linewidth=3, zorder=5)
        ax2.set_xlabel(f'PC1 ({exp_var2[0]*100:.1f}%)', fontsize=12, fontweight='bold')
        ax2.set_ylabel(f'PC2 ({exp_var2[1]*100:.1f}%)', fontsize=12, fontweight='bold')
        ax2.set_title(title2, fontsize=14, fontweight='bold', pad=15)
        ax2.grid(True, alpha=0.3, linestyle='--')
        ax2.axhline(y=0, color='k', linewidth=0.8, alpha=0.5)
        ax2.axvline(x=0, color='k', linewidth=0.8, alpha=0.5)
        
        # Legenda compartilhada
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#FF6B6B', label='Carros Elétricos'),
            Patch(facecolor='#4ECDC4', label='Inteligência Artificial'),
            Patch(facecolor='#FFE66D', label='Segurança'),
            Patch(facecolor='#95E1D3', label='Direção Autônoma')
        ]
        fig.legend(handles=legend_elements, loc='upper center', 
                  ncol=4, fontsize=12, framealpha=0.9, bbox_to_anchor=(0.5, 0.98))
        
        plt.suptitle('COMPARAÇÃO DE MODELOS VETORIAIS', 
                    fontsize=18, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f" Imagem salva: {filename}")
        plt.show()
    
    def run_comparison(self):
        """
        Executa a comparação completa entre os modelos
        """
        # MODELO 1: TF-IDF
        vectors_tfidf, name_tfidf = self.vectorize_tfidf()
        vectors_tfidf_2d, exp_var_tfidf = self.apply_pca(vectors_tfidf)
        similarities_tfidf = self.calculate_similarities(vectors_tfidf)
        
        # MODELO 2: Sentence Transformers
        vectors_bert, name_bert = self.vectorize_sentence_transformer()
        vectors_bert_2d, exp_var_bert = self.apply_pca(vectors_bert)
        similarities_bert = self.calculate_similarities(vectors_bert)
        
        print("\n" + "=" * 80)
        print("GERANDO VISUALIZAÇÕES")
        print("=" * 80)
        
        # Plota modelo 1 individual
        self.plot_vectors_2d(
            vectors_tfidf_2d, 
            f'Representação Vetorial: {name_tfidf}',
            'modelo1_tfidf.png',
            exp_var_tfidf
        )
        
        # Plota modelo 2 individual
        self.plot_vectors_2d(
            vectors_bert_2d, 
            f'Representação Vetorial: {name_bert}',
            'modelo2_bert.png',
            exp_var_bert
        )
        
        # Plota comparação lado a lado
        self.plot_comparison(
            vectors_tfidf_2d,
            vectors_bert_2d,
            name_tfidf,
            name_bert,
            'comparacao_modelos.png',
            exp_var_tfidf,
            exp_var_bert
        )
        
        # Plota matrizes de similaridade
        self.plot_similarity_matrix(
            similarities_tfidf,
            f'Matriz de Similaridade: {name_tfidf}',
            'similaridade_tfidf.png'
        )
        
        self.plot_similarity_matrix(
            similarities_bert,
            f'Matriz de Similaridade: {name_bert}',
            'similaridade_bert.png'
        )
        
        # Análise comparativa
        print("\n" + "=" * 80)
        print("ANÁLISE COMPARATIVA")
        print("=" * 80)
        
        print(f"\n MODELO 1: {name_tfidf}")
        print(f"   - Variância explicada (2D): {sum(exp_var_tfidf)*100:.2f}%")
        print(f"   - Similaridade média entre pares relacionados:")
        avg_sim_tfidf = np.mean([similarities_tfidf[0,1], similarities_tfidf[2,3], 
                                 similarities_tfidf[4,5], similarities_tfidf[6,7]])
        print(f"     {avg_sim_tfidf:.4f}")
        
        print(f"\n MODELO 2: {name_bert}")
        print(f"   - Variância explicada (2D): {sum(exp_var_bert)*100:.2f}%")
        print(f"   - Similaridade média entre pares relacionados:")
        avg_sim_bert = np.mean([similarities_bert[0,1], similarities_bert[2,3], 
                               similarities_bert[4,5], similarities_bert[6,7]])
        print(f"     {avg_sim_bert:.4f}")
        
        print("\n" + "=" * 80)
        print(" COMPARAÇÃO CONCLUÍDA!")
        print("=" * 80)
        print("\nArquivos gerados:")
        print("  1. modelo1_tfidf.png - Visualização TF-IDF")
        print("  2. modelo2_bert.png - Visualização BERT")
        print("  3. comparacao_modelos.png - Comparação lado a lado")
        print("  4. similaridade_tfidf.png - Matriz de similaridade TF-IDF")
        print("  5. similaridade_bert.png - Matriz de similaridade BERT")


# EXECUÇÃO
if __name__ == "__main__":
    comparison = VectorRepresentationComparison()
    comparison.run_comparison()
