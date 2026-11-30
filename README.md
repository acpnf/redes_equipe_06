# Previsão de Churn em Telecom

Projeto da disciplina **IF702 – Redes Neurais** (CIn-UFPE), Prof. Germano C. Vasconcelos.

**Grupo:** [Integrante 1] · [Integrante 2] · [Integrante 3] · [Integrante 4]

O objetivo é prever se um cliente de uma operadora de telecomunicações vai cancelar o serviço
(*churn*). Comparamos 9 classificadores (redes neurais, KANs, transformer, modelos de fundação
tabulares e gradient boosting) usando o **KS** como métrica principal, em 10 partições
independentes dos dados.

**Para uma leitura rápida, abra `notebooks/projeto_churn.ipynb`:** ele percorre todos os
experimentos na ordem da apresentação, com as tabelas e os gráficos.

---

## 1. Estrutura das pastas

```
redes/
├── dados/          base de dados
├── codigo/         código compartilhado (dados, modelos, métricas)
├── experimentos/   um script por experimento (E0 a E8)
├── notebooks/      notebook com todo o projeto e exemplo de uso das métricas
├── resultados/     saídas numéricas dos experimentos
├── figuras/        gráficos (gerados ao rodar o notebook ou os scripts)
└── requirements.txt
```

### `dados/`
| Arquivo | Conteúdo |
|---|---|
| `Telco-Customer-Churn.csv` | base original do Kaggle: 7.043 clientes, 19 variáveis independentes e o alvo `Churn` |

### `codigo/`
Funções usadas por todos os experimentos.

| Arquivo | Para que serve |
|---|---|
| `dados.py` | limpa a base, divide em treino/validação/teste por classe, faz o oversampling e a codificação |
| `utilitarios.py` | monta as matrizes de uma partição e salva/lê os resultados |
| `modelos.py` | MLP (Keras), KAN, TabKAN e o treino com parada antecipada |
| `modelo_stab.py` | transformer STab, adaptado do código oficial dos autores (com 4 correções, ver seção 4) |
| `metricas.py` | todas as métricas (KS, AUROC, MSE, entropia cruzada, precisão, recall, F1, matriz de confusão), escolha do limiar e gráficos |
| `avaliacao.py` | liga os experimentos ao `metricas.py` e acrescenta bootstrap e teste de DeLong |

### `experimentos/`
Um script por etapa do projeto, numerados na ordem de execução.

| Script | O que faz |
|---|---|
| `e0_analise_exploratoria.py` | taxa de churn por variável e associação com o alvo (V de Cramér) |
| `e1_pre_processamento.py` | mede o desempenho a cada etapa do pré-processamento |
| `e2_mlp_um_fator.py` | MLP mudando um parâmetro por vez a partir da rede base 1×10 |
| `e3_optuna.py` | busca de hiperparâmetros com Optuna para cada modelo |
| `e3b_reselecao.py` | reavalia os 5 melhores do Optuna em 3 novas partições |
| `e4_avaliacao_final.py` | avaliação final de cada modelo em 10 partições |
| `e4b_modelos_fundacao.py` | o mesmo para TabPFN v2 e Mitra |
| `e5_analise_estatistica.py` | tabela final, testes estatísticos e figuras de resultado |
| `e6_figuras_estudos.py` | figuras dos experimentos E1, E2 e E3 |
| `e7_comparacao_perda.py` | compara entropia cruzada e MSE como perda de treino |
| `e8_metricas_comuns.py` | gera os resultados no formato do `metricas.py` (sem treinar) |

### `notebooks/`
| Arquivo | Conteúdo |
|---|---|
| `projeto_churn.ipynb` | todos os experimentos em sequência, com explicação, comando, tabela e gráfico |
| `exemplo_metricas.ipynb` | exemplo de como avaliar qualquer modelo com o `metricas.py` no mesmo split do projeto |

### `resultados/`
| Arquivo | Conteúdo |
|---|---|
| `resumo_final.csv` | **tabela final**: média e IC 95% de cada métrica por modelo |
| `e5_analise_estatistica.json` | testes estatísticos (Friedman, Nemenyi, t corrigido, bootstrap, DeLong) |
| `e4_final_<modelo>.json` | resultado de cada uma das 10 partições e os hiperparâmetros usados |
| `previsoes_<modelo>_particao0.npz` | probabilidades previstas na partição 0 (usadas nos gráficos) |
| `historico_<modelo>_particao0.json` | erro de treino e validação por época |
| `e0_…`, `e1_…`, `e2_…`, `e6_…`, `e7_…json` | resultados de cada experimento |
| `e3_optuna_<modelo>_L2.json`, `e3b_reselecao_<modelo>.json` | busca e reseleção de hiperparâmetros |
| `e8_limiar_validacao.csv` | métricas com limiar 0,5 e com o limiar escolhido na validação |
| `optuna.db` | banco com todas as tentativas do Optuna |
| `metricas_comuns/` | um resultado por modelo no formato do `metricas.py` e a comparação entre eles |

### `figuras/`
Não fica no repositório: é criada ao rodar o `projeto_churn.ipynb` (~40 s) ou os scripts E0, E5, E6 e E8,
a partir dos resultados salvos.

| Arquivo | Conteúdo |
|---|---|
| `eda_categoricas.png`, `eda_numericas.png` | análise exploratória |
| `e1_pre_processamento.png` | desempenho por etapa do pré-processamento |
| `e2_um_fator.png`, `e2_curvas_ce_vs_mse.png` | estudo da MLP e curvas de erro |
| `e3_historico_optuna.png` | histórico da busca do Optuna |
| `ks_10_particoes.png` | KS de cada modelo nas 10 partições |
| `diferenca_critica.png` | teste de Nemenyi (diferença crítica) |
| `roc_pr.png` | curvas ROC e Precision-Recall |
| `matrizes_confusao_limiar_validacao.png` | matrizes de confusão com o limiar da validação |
| `ks_<modelo>.png`, `painel_<modelo>.png` | curva do KS e painel (KS, ROC, matriz) de cada modelo |

---|---|
| `e4_<modelo>.log` | saída da avaliação final: KS, limiar e tempo de cada partição |

---

## 2. Como rodar

Não é preciso treinar nada para ver os resultados: eles já estão em `resultados/`. O notebook gera as figuras a partir deles.

### Pelo notebook (recomendado)
Abra `notebooks/projeto_churn.ipynb` (Jupyter ou Google Colab) e execute tudo.
* Com `RODAR = False` (padrão), ele lê os resultados salvos, refaz as análises leves e gera as figuras (~40 s).
* Com `RODAR = True`, também executa os experimentos pesados (várias horas no total).
* No Colab, clone o repositório (`!git clone <link>`) e abra o notebook de dentro da pasta clonada.

### Pelos scripts
```bash
pip install -r requirements.txt

python experimentos/e0_analise_exploratoria.py           # segundos
python experimentos/e1_pre_processamento.py              # dezenas de minutos
python experimentos/e2_mlp_um_fator.py 0                 # ~1 h
python experimentos/e3_optuna.py <modelo> <tentativas> 2  # várias horas no total
python experimentos/e3b_reselecao.py <modelo> 5 3
python experimentos/e4_avaliacao_final.py <modelo> 10    # ~1 h para os 7 modelos
python experimentos/e4b_modelos_fundacao.py tabpfn 10    # ~5 min com GPU
python experimentos/e7_comparacao_perda.py
python experimentos/e5_analise_estatistica.py            # ~30 s
python experimentos/e6_figuras_estudos.py                # segundos
python experimentos/e8_metricas_comuns.py                # segundos
```
`<modelo>` ∈ `mlp`, `gb`, `xgb`, `stab`, `kan`, `tabkan` (no E4 também `mlp_base`).
Tentativas usadas no E3: mlp 60, gb 60, xgb 80, stab 18, kan 30, tabkan 40.

### Mitra
O Mitra precisa de ~13 GB de RAM e não roda no Colab gratuito. Foi executado no **Kaggle com
GPU T4** (~2 min por partição):
```bash
pip install "autogluon.tabular[mitra]"        # depois reinicie a sessão
python experimentos/e4b_modelos_fundacao.py mitra 10
```
O script usa a GPU sozinho quando ela existe.

### Onde cada parte foi executada
| Etapa | Ambiente |
|---|---|
| E0–E3b, E7 | máquina local (CPU) |
| E4 (7 modelos) e TabPFN v2 | Google Colab |
| Mitra | Kaggle, GPU T4 |
| E5, E6, E8 | máquina local (< 1 min) |

---

## 3. Resumo dos resultados

### Dados e preparação
* 7.021 clientes após remover 22 duplicatas; **26,4% de churn**.
* `TotalCharges` em branco (11 clientes, todos com `tenure = 0`) vira 0; `customerID` removido.
* Divisão **por classe**: 50% treino, 25% validação, 25% teste. A classe churn é repetida até
  equilibrar treino e validação; o teste mantém a proporção real. Codificação e padronização
  ajustadas só no treino.
* Variável mais associada ao churn: **tipo de contrato** (43% de churn no mensal, 3% no bienal).

### Resultado final (teste, média de 10 partições)

| Modelo | KS (± IC 95%) | AUROC | MSE | F1* | Recall* | Precisão* |
|---|---|---|---|---|---|---|
| Mitra | **0,544** ± 0,026 | 0,846 | 0,135 | 0,630 | 0,798 | 0,522 |
| TabPFN v2 | 0,541 ± 0,020 | 0,846 | 0,135 | 0,623† | 0,723† | 0,547† |
| MLP base 1×10 | 0,541 ± 0,020 | 0,844 | 0,166 | 0,626 | 0,805 | 0,513 |
| KAN | 0,540 ± 0,025 | 0,845 | 0,165 | 0,622 | 0,813 | 0,504 |
| XGBoost | 0,540 ± 0,029 | 0,845 | 0,160 | 0,626 | 0,804 | 0,513 |
| Gradient Boosting | 0,540 ± 0,028 | 0,844 | 0,171 | 0,625 | 0,800 | 0,514 |
| STab | 0,538 ± 0,030 | 0,843 | 0,166 | 0,626 | 0,795 | 0,518 |
| MLP (Optuna) | 0,537 ± 0,036 | 0,841 | 0,167 | 0,625 | 0,788 | 0,519 |
| TabKAN | 0,532 ± 0,033 | 0,837 | 0,170 | 0,623 | 0,796 | 0,512 |

\* Com o limiar escolhido na validação. † Só a partição 0 tem as probabilidades salvas.

### Principais conclusões
* **Os 9 modelos empatam.** O teste de Friedman não encontra diferença entre eles
  (p = 0,29), e nenhum modelo difere do Mitra no t pareado corrigido (p ≥ 0,27).
  Todos chegam ao mesmo patamar de **KS ≈ 0,54**, o que indica que o limite está nos dados.
* **A rede pequena basta.** A MLP 1×10 empata com transformer, KANs e modelos de fundação.
  No estudo de um parâmetro por vez (E2), nenhuma mudança alterou o KS em mais de 0,008, e a
  MLP escolhida pelo Optuna ficou abaixo da rede base.
* **Entropia cruzada × MSE:** sem diferença (ΔKS = 0,001, p = 0,89).
* **Oversampling** não muda o KS, mas sobe o recall (limiar 0,5) de ~0,54 para ~0,79.
* **A partição pesa mais que o modelo:** o KS de um mesmo modelo varia de ~0,50 a ~0,57 entre
  partições, por isso avaliamos em 10.
* **Limiar:** TabPFN e Mitra não usam oversampling, então suas probabilidades ficam na escala
  real (~26%). No limiar 0,5 o recall deles cai para ~0,50; com o limiar escolhido na validação
  fica igual ao dos outros modelos.
* **Mitra:** precisou do Kaggle com GPU; na T4 ele reduz sozinho o contexto de 8.192 para
  2.048 exemplos de treino por falta de memória.

---

## 4. Observações técnicas

**Métrica KS.** `KS = máx_t |F₀(t) − F₁(t)|`, a maior distância entre as distribuições
acumuladas dos escores de cada classe. A implementação (`codigo/metricas.py`) foi conferida
contra `scipy.stats.ks_2samp` e contra `máx(TPR − FPR)` da curva ROC
(`python codigo/metricas.py --verificar`).

**Treino das redes.** Até 10.000 épocas, com parada antecipada (patience 20; 10 no STab) pela
perda de validação, restaurando os pesos da melhor época.

**Seleção sem vazamento.** Hiperparâmetros e limiar são escolhidos só na validação; o teste
nunca é usado para escolher nada.

**Correções no código oficial do STab** (`codigo/modelo_stab.py`):
1. `LWTA(U)` ignorava o hiperparâmetro `U`; corrigido para `LWTA(U=U)`.
2. `x_categ += offset` alterava o tensor de entrada; trocado por uma soma que não o modifica.
3. O termo KL somava camadas de modelos anteriores ainda na memória; agora soma só as do modelo atual.
4. `set_detect_anomaly(True)`, que deixava o treino muito lento, foi removido.
