# Previsão de Churn em Telecom com Redes Neurais e Outros Classificadores

Projeto da disciplina de Redes Neurais (CIn/UFPE, Prof. Germano C. Vasconcelos).
Classificação binária: prever se o cliente abandona a operadora (base *Telco Customer
Churn*, 7.043 clientes, 19 variáveis independentes).

**Grupo:** [Integrante 1] · [Integrante 2] · [Integrante 3] · [Integrante 4]

## Para quem vai ler o código

O código são 18 arquivos; o resto do repositório são saídas (resultados, figuras, logs).
Ordem sugerida de leitura:

| Arquivo | O que faz |
|---|---|
| `src/data.py` | limpeza, partição 50/25/25 por classe, oversampling, codificação |
| `src/metricas.py` | todas as métricas (KS, MSE, AUROC, F1…), limiar por KS, gráficos |
| `src/metrics.py` | adaptador para o `metricas.py` + bootstrap e DeLong |
| `src/models.py` | MLP (Keras), KAN, TabKAN, GB, XGBoost e o treino com parada antecipada |
| `src/stab_model.py` | STab (código dos autores, com 4 correções) |
| `src/exp_utils.py` | monta as matrizes de uma partição |
| `experiments/e0_eda.py` … `e8_metricas_comuns.py` | um script por experimento (ver "Como reproduzir") |
| `notebooks/exemplo_metricas.ipynb` | exemplo de como avaliar um modelo com `metricas.py` |

Resultados que importam: `results/final_summary.csv` (tabela final) e `results/e5_analysis.json`
(testes estatísticos). Escores salvos só da partição 0 (`results/preds_<modelo>_seed0.npz`);
as métricas de todas as partições estão em `results/e4_final_<modelo>.json`. Logs: só os da
avaliação final (`logs/e4_*.log`); o histórico das buscas está em `results/optuna.db`.

## Como reproduzir

```bash
pip install -r requirements.txt
pip install "autogluon.tabular[mitra]"            # só para o Mitra, em ambiente separado (troca a versão do torch)
python experiments/e1_preprocessing_evolution.py      # E1: evolução por etapa de pré-processamento
python experiments/e2_mlp_ofat.py 0                    # E2: MLP, um fator por vez
python experiments/e3_optuna.py <modelo> <n_trials> 2  # E3: Optuna (mlp, gb, xgb, stab, kan, tabkan)
python experiments/e3b_reselect.py <modelo> 5 3        # E3b: reseleção robusta (top-5 + referência, 3 re-partições)
python experiments/e4_final.py <modelo> 10             # E4: avaliação final em 10 partições (inclui mlp_base)
python experiments/e4_foundation_models.py tabpfn 10   # E4b: TabPFN v2 / Mitra (pesos do huggingface.co; usa GPU se houver; Mitra ≥ 16 GB RAM)
python experiments/e7_loss_comparison.py               # E7: entropia cruzada x MSE (pareado)
python experiments/e5_analysis.py                      # testes estatísticos + figuras finais
python experiments/e6_study_figures.py                 # figuras dos estudos E1–E3
python experiments/e8_metricas_comuns.py               # E8: formato comum do grupo (metricas.py), sem treinar nada
```

Para avaliar um modelo novo no mesmo split, veja `notebooks/exemplo_metricas.ipynb`.

Todos os resultados ficam em `results/` (JSON + estudos Optuna em `results/optuna.db`,
que funciona como backup automático e permite retomar buscas interrompidas) e as figuras
em `figures/`. Sementes fixas em todos os passos.

## Estrutura

```
data/        Telco-Customer-Churn.csv (mesmos dados do Kaggle "customers-churned-in-telecom-services")
src/
  data.py        limpeza, particionamento 50/25/25 por classe, oversampling, codificação
  metricas.py    módulo comum de métricas do grupo (KS, MSE, CE, AUROC, AUPR, P/R/F1, matriz de
                 confusão, limiar por KS, gráficos, formato comum de resultados); autoverificação:
                 python src/metricas.py --verificar
  metrics.py     adaptador: experimentos chamam metricas.py com os nomes de chave antigos;
                 + bootstrap e DeLong
  models.py      MLP (Keras), treinador PyTorch com early stopping, KAN (pykan), TabKAN (tabkan)
  stab_model.py  STab (código oficial dos autores, com correções documentadas)
  exp_utils.py   utilitários dos experimentos
experiments/   e1 … e8 (ver acima)
notebooks/     exemplo_metricas.ipynb: como avaliar qualquer modelo com metricas.py no split oficial
results/       saídas numéricas; results/metricas_comuns/ = formato comum (um .json/.npz por modelo,
               comparacao_teste.csv, roc_comparacao.png, ks_comparacao.png)
figures/       gráficos; painel_<modelo>.png = KS + ROC + matriz de confusão (metricas.painel);
               confusion_matrices_lim_val.png = matrizes com o limiar escolhido na validação
logs/          saída de cada execução (tempos e KS por partição)
```

## Metodologia (resumo)

**Dados.** `customerID` removido (identificador). `TotalCharges` tem 11 valores em branco,
todos com `tenure = 0` (cliente ainda não faturado) → imputado 0 (ausência estrutural, regra
determinística, sem vazamento). 22 linhas duplicadas removidas para impedir que a mesma linha
caia em treino e teste. Nenhuma inconsistência lógica (ex.: `PhoneService=No` com
`MultipleLines≠"No phone service"`) e nenhum outlier pelo critério IQR em `tenure`,
`MonthlyCharges` e `TotalCharges`. Base final: 7.021 linhas, 26,45% de churn.

**Particionamento (slides 31–33).** Para cada classe separadamente: 50% treino, 25% validação,
25% teste (estratificado, disjunto — verificado por asserção). A classe minoritária (churn) é
replicada por repetição até equilibrar treino e validação; o teste mantém a distribuição
natural. Escalonamento e categorias são ajustados **somente no treino**.

**Protocolo de treino das redes.** Máximo de 10.000 épocas; parada antecipada com *patience*
(20 para MLP/KAN/TabKAN, 10 para STab) monitorando a perda na validação, restaurando os pesos
da melhor época. Perda de treino: entropia cruzada ou MSE (hiperparâmetro).

**Seleção.** Optuna (TPE) maximizando o KS na validação da partição 0. Como o KS de validação
tem erro-padrão ≈ 0,02, o melhor de dezenas de trials é otimista ("maldição do vencedor").
Por isso há uma reseleção robusta (E3b): os 5 melhores trials e uma configuração de referência
são reavaliados em 3 re-partições do bloco de desenvolvimento (treino + validação da partição 0),
e vence a maior média. O teste nunca é consultado na seleção. A rede base do enunciado
(1 camada, 10 neurônios, tanh, Adam) também entra na comparação final como `mlp_base`.

**Avaliação.** Cada modelo, com seus melhores hiperparâmetros, é retreinado em 10 partições
independentes (sementes 0–9). Métrica principal: KS. Também: AUROC, AUPRC, MSE (Brier), CE,
precisão, recall, F1 e matriz de confusão. Todas as métricas por conjunto são calculadas pelo
módulo comum `src/metricas.py` (o mesmo dos notebooks individuais); convenção: churn previsto se
escore > limiar.

**Limiar.** KS, AUROC, MSE e CE não dependem do limiar. Para precisão/recall/F1/acurácia/matriz
de confusão o pipeline reporta dois limiares: 0,5 e o limiar que maximiza o KS **na validação**
(`metricas.limiar_por_ks`), aplicado depois no teste (colunas `testvt_*` do E4; o teste nunca é
usado para escolher o limiar). Nos modelos treinados com oversampling os dois limiares dão F1
praticamente igual (partição 0: `results/e8_limiar_validacao.csv`); para TabPFN/Mitra, cujo
contexto não tem oversampling, o limiar da validação é o que torna a comparação justa.

**Estatística.** Friedman + Nemenyi; t pareado corrigido de Nadeau & Bengio (2003) para
reamostragens repetidas (as partições compartilham exemplos, e o t ingênuo subestima a
variância), com correção de Holm; Wilcoxon; na partição 0, IC 95% por bootstrap estratificado
e teste de DeLong para AUROC.

**KS.** `KS = sup_t |F₁(t) − F₀(t)|` entre as distribuições acumuladas dos escores de cada
classe. A implementação (`src/metricas.py`, chamada por `src/metrics.py`) foi verificada contra `scipy.stats.ks_2samp` e
contra `max|TPR − FPR|` da curva ROC em 500 casos aleatórios com empates e em todas as
predições finais.

## Onde cada parte foi executada

| Etapa | Ambiente |
|---|---|
| E0–E3b, E7 | máquina local (CPU) |
| E4: 7 modelos treinados pelo grupo | Google Colab (CPU) |
| E4b: TabPFN v2 | Google Colab |
| E4b: Mitra | Kaggle, GPU T4 (~2 min por partição; no Colab gratuito falta RAM) |
| E5, E8 | máquina local (sem GPU, < 1 min) |

## Correções no código oficial do STab

1. `LWTA(U)` nos blocos FeedForward/GlobalResnet passava `U` como o argumento posicional
   `inplace`; o hiperparâmetro `U` era ignorado (sempre 2). Corrigido para `LWTA(U=U)`.
2. `x_categ += offset` alterava o tensor de entrada in-place → soma não destrutiva.
3. O KL das unidades LWTA era somado num `WeakSet` global da classe (incluiria camadas de
   modelos anteriores ainda vivos); agora soma apenas as camadas do próprio modelo.
4. `torch.autograd.set_detect_anomaly(True)` (ativo no import original, muito lento) removido.

## Resultados principais (teste, média de 10 partições)

Os 7 modelos treinados por gradiente/árvores foram rodados de novo no Google Colab (versões de bibliotecas diferentes
das da primeira rodada mudam o KS em ~0,005). TabPFN v2 e Mitra: contexto sem oversampling,
configuração padrão (TabPFN v2 no Colab, Mitra no Kaggle com GPU T4; na T4 o Mitra reduz sozinho
o contexto para 2.048 exemplos de treino por falta de memória).

| Modelo | Partições | KS (média ± IC 95%) | AUROC | AUPRC | MSE | F1* | Recall* | Precisão* |
|---|---|---|---|---|---|---|---|---|
| Mitra | 10 | 0,544 ± 0,026 | 0,846 | 0,652 | 0,135 | 0,630 | 0,798 | 0,522 |
| TabPFN v2 | 10 | 0,541 ± 0,020 | 0,846 | 0,660 | 0,135 | 0,623 (partição 0) | 0,723 | 0,547 |
| MLP base 1×10 | 10 | 0,541 ± 0,020 | 0,844 | 0,655 | 0,166 | 0,626 | 0,805 | 0,513 |
| KAN | 10 | 0,540 ± 0,025 | 0,845 | 0,657 | 0,165 | 0,622 | 0,813 | 0,504 |
| XGBoost | 10 | 0,540 ± 0,029 | 0,845 | 0,657 | 0,160 | 0,626 | 0,804 | 0,513 |
| Gradient Boosting | 10 | 0,540 ± 0,028 | 0,844 | 0,654 | 0,171 | 0,625 | 0,800 | 0,514 |
| STab | 10 | 0,538 ± 0,030 | 0,843 | 0,650 | 0,166 | 0,626 | 0,795 | 0,518 |
| MLP (Optuna) | 10 | 0,537 ± 0,036 | 0,841 | 0,651 | 0,167 | 0,625 | 0,788 | 0,519 |
| TabKAN | 10 | 0,532 ± 0,033 | 0,837 | 0,636 | 0,170 | 0,623 | 0,796 | 0,512 |

\* F1, recall e precisão com o **limiar escolhido na validação** (`metricas.limiar_por_ks`). Para
TabPFN v2 só há escores salvos da partição 0, então essas três colunas dele são da partição 0.
No limiar 0,5 os dois modelos de fundação têm recall ~0,50–0,53: as probabilidades deles ficam na
escala da prevalência real (~26%), por isso o limiar fixo não é comparável com os demais.

* **Empate estatístico.** Friedman (9 modelos × 10 partições) χ² = 9,60, p = 0,29; diferença
  crítica de Nemenyi = 3,80, todos dentro da faixa do melhor. t pareado corrigido (Nadeau–Bengio)
  contra o Mitra (maior média): p ≥ 0,27 para todos (Holm: 1,00).
* **Mitra:** precisa de ~12,8 GB de RAM (não cabe no Colab gratuito) e, na CPU, levaria mais de 30 min
  por partição; rodado no Kaggle com GPU T4 (~2 min por partição).
* **Calibração:** TabPFN v2 e Mitra têm MSE (Brier) bem menor (~0,135 contra ~0,16–0,17) porque não
  foram treinados com dados balanceados; o KS e a AUROC, que não dependem da escala, são iguais.
* Oversampling: KS inalterado (E1), recall no limiar 0,5 de ~0,54 para ~0,79.
* Entropia cruzada × MSE como perda (E7, pareado): ΔKS = 0,001, p = 0,89.
* MLP, um fator por vez (E2): nenhuma variação muda o KS de validação em mais de 0,008 frente
  à rede base 1×10.
* `results/metricas_comuns/` e `e8_limiar_validacao.csv` são de **uma** partição (a 0); a comparação
  oficial é a média das 10 partições acima.

Hiperparâmetros finais de cada modelo: `results/e4_final_<modelo>.json` (campo `params`).
Todos os números da apresentação vêm de `results/e5_analysis.json`, `results/e6_studies.json`
e `results/e7_loss_comparison.json`.
