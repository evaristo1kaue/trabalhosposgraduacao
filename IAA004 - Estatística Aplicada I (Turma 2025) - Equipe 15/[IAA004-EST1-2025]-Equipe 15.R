# ================================================
# TRABALHO DE EST1 - QUESTOES 1, 2 e 3 INTEGRADOS
# ================================================

# Carregar pacotes necessários
library(ggplot2)

# Carregar os dados
temp_file <- "salarios.RData"
load(temp_file)

# Verificar os nomes das variáveis disponíveis
names(salarios)

# --------------------------------------
# ETAPA DE LIMPEZA E PRE-PROCESSAMENTO
# --------------------------------------

# Definindo variáveis binárias explicitamente como fatores
binarias <- c("husunion", "husblck", "hushisp", "black", "hispanic", "union", "inlf", "kidlt6", "kidge6")
salarios[binarias] <- lapply(salarios[binarias], factor)

# Verificando NAs por variável
colSums(is.na(salarios))

# Remover registros com NA em variáveis críticas
salarios_limpo <- salarios[complete.cases(salarios[c("hrwage", "lwage", "union")]), ]

# Resumo da base limpa
summary(salarios_limpo)
dim(salarios_limpo)

# -------------------------------
# 1a) GRÁFICOS BOX PLOT E HISTOGRAMA
# -------------------------------
par(mfrow=c(2,2))
boxplot(salarios_limpo$age, main="Boxplot Idade da Esposa (limpo)", ylab="Idade")
boxplot(salarios_limpo$husage, main="Boxplot Idade do Marido (limpo)", ylab="Idade")
hist(salarios_limpo$age, main="Histograma Idade da Esposa (limpo)", xlab="Idade", col="lightblue", breaks=10)
hist(salarios_limpo$husage, main="Histograma Idade do Marido (limpo)", xlab="Idade", col="lightgreen", breaks=10)
par(mfrow=c(1,1))

# -------------------------------
# 1b) TABELAS DE FREQUENCIA
# -------------------------------
freq_age <- table(salarios_limpo$age)
freq_husage <- table(salarios_limpo$husage)
print("Tabela de Frequência - Idade da Esposa (limpo)")
print(freq_age)
print("Tabela de Frequência - Idade do Marido (limpo)")
print(freq_husage)

# -------------------------------
# 2a) MEDIDAS DE POSIÇÃO
# -------------------------------
media_age <- mean(salarios_limpo$age, na.rm=TRUE)
media_husage <- mean(salarios_limpo$husage, na.rm=TRUE)
mediana_age <- median(salarios_limpo$age, na.rm=TRUE)
mediana_husage <- median(salarios_limpo$husage, na.rm=TRUE)

# Função moda
moda <- function(x) {
  ux <- unique(x)
  ux[which.max(tabulate(match(x, ux)))]
}
moda_age <- moda(salarios_limpo$age)
moda_husage <- moda(salarios_limpo$husage)

cat("\nMédia Idade Esposa:", media_age)
cat("\nMédia Idade Marido:", media_husage)
cat("\nMediana Idade Esposa:", mediana_age)
cat("\nMediana Idade Marido:", mediana_husage)
cat("\nModa Idade Esposa:", moda_age)
cat("\nModa Idade Marido:", moda_husage)

# -------------------------------
# 2b) MEDIDAS DE DISPERSAO
# -------------------------------
variancia_age <- var(salarios_limpo$age, na.rm=TRUE)
variancia_husage <- var(salarios_limpo$husage, na.rm=TRUE)
desvio_age <- sd(salarios_limpo$age, na.rm=TRUE)
desvio_husage <- sd(salarios_limpo$husage, na.rm=TRUE)
coef_var_age <- desvio_age / media_age * 100
coef_var_husage <- desvio_husage / media_husage * 100

cat("\nVariância Idade Esposa:", variancia_age)
cat("\nVariância Idade Marido:", variancia_husage)
cat("\nDesvio Padrão Idade Esposa:", desvio_age)
cat("\nDesvio Padrão Idade Marido:", desvio_husage)
cat("\nCoeficiente de Variação Idade Esposa:", coef_var_age, "%")
cat("\nCoeficiente de Variação Idade Marido:", coef_var_husage, "%")

# -------------------------------
# 3) TESTES PARAMETRICOS OU NÃO PARAMETRICOS
# -------------------------------

# Teste de normalidade - Shapiro-Wilk
shapiro_age <- shapiro.test(salarios_limpo$age)
shapiro_husage <- shapiro.test(salarios_limpo$husage)

cat("\nShapiro-Wilk Idade Esposa: p =", shapiro_age$p.value)
cat("\nShapiro-Wilk Idade Marido: p =", shapiro_husage$p.value)

# Verificação da normalidade
if (shapiro_age$p.value > 0.05 & shapiro_husage$p.value > 0.05) {
  cat("\nAmbas distribuições são normais: usar t-teste pareado.\n")
  resultado_t <- t.test(salarios_limpo$age, salarios_limpo$husage, paired=TRUE)
  print(resultado_t)
} else {
  cat("\nPelo menos uma distribuição não é normal: usar teste de Wilcoxon pareado.\n")
  resultado_wilcoxon <- wilcox.test(salarios_limpo$age, salarios_limpo$husage, paired=TRUE, conf.int=TRUE)
  print(resultado_wilcoxon)
}

# -------------------------------
# GRÁFICOS EXTRAS PARA INSPEÇÃO VISUAL
# -------------------------------
ggplot(salarios_limpo, aes(x = age)) + 
  geom_histogram(bins = 30, fill = "skyblue") +
  geom_density(aes(y = ..count..), color = "red", size = 1) +
  ggtitle("Distribuição da Idade da Esposa (limpo)")

ggplot(salarios_limpo, aes(x = husage)) + 
  geom_histogram(bins = 30, fill = "orange") +
  geom_density(aes(y = ..count..), color = "blue", size = 1) +
  ggtitle("Distribuição da Idade do Marido (limpo)")

qqnorm(salarios_limpo$age); qqline(salarios_limpo$age, col = "red")
qqnorm(salarios_limpo$husage); qqline(salarios_limpo$husage, col = "blue")

# Boxplot comparativo
boxplot(salarios_limpo$age, salarios_limpo$husage,
        names = c("Esposa", "Marido"),
        main = "Boxplot das Idades (limpo)",
        col = c("pink", "lightblue"))

