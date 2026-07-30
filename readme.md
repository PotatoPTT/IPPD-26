## Trabalho Final de IPPD - Noturno

- Antony Muller Pereira
- Arnaldo Martins de Godoy
- Caio Henrique Sido do Santos
- Gustavo Gomes da Cruz
- Lucas Abdala Martins

## 1. O projeto

O código contido neste repositório realiza o algoritmo de Karatsuba, que reduz a complexidade assintótica da multiplicação de inteiros de grande porte de `{O}(n^2)` para `{O}(n^{\log_2 3})` ~ `{O}(n^{1.585})`. O código sequencial base foi tirado do repositório https://github.com/hpc-fci-mackenzie/mpp/tree/master/15.

O algoritmo de Karatsuba é basicamente uma árvore. No topo dela, tem números muito grandes, então a paralelização traz um bom ganho de desempenho. Nas folhas da árvore recursiva, onde temos números menores, os processos de criar, agendar e sincronizar tasks OpenMP demora mais do que a própria multiplicação. Para minimizar isso, usamos (_cutoff_) de tasks:

```c
#define TASK_CUTOFF 128
```

## 2. Estratégia para paralelizar

Antes de criar as threads, alocamos os vetores temporários dinamicamente para evitar condições de corrida entre as _tasks_ concorrentes:

```c
int *t1 = (int*) malloc(3 * d * sizeof(int));
int *t2 = (int*) malloc(3 * d * sizeof(int));
int *t3 = (int*) malloc(3 * d * sizeof(int));

#pragma omp task
karatsuba(ar, br, t1, d/2);
#pragma omp task
karatsuba(al, bl, t2, d/2);
#pragma omp task
karatsuba(asum, bsum, t3, d/2);
#pragma omp taskwait
```

Fazemos a desalocação da memória (`free(t1); free(t2); free(t3);`) somente depois que a barreira de sincronização local for atingida.

No (`main`), o bloco `#pragma omp parallel` envolve o loop de medição para alocar o conjunto de threads antes de iniciarmos os testes, eliminando o custo de criação/destruição repetida de threads no sistema. Além disso, garantimos a exclusividade da Região Crítica usando (`#pragma omp single`). Uma única thread fica no laço de repetições e conta o tempo decorrido usando a função `omp_get_wtime()`.

## 3. Condições de teste

|                     | Configuração do Sistema                                 |
| :------------------ | :------------------------------------------------------ |
| CPU                 | AMD Ryzen 5 3500 (6 Cores / 6 Threads)                  |
| Arquitetura         | x86_64 (Little Endian)                                  |
| Compilador          | GCC 15.2.0 (`-O2 -fopenmp`)                             |
| Parâmetros de Corte | `KARAT_CUTOFF = 4` \| `TASK_CUTOFF = 128`               |
| Amostragem          | Média estatística de 3 rodadas consecutivas por cenário |

## 4. Resultado dos testes

### Com 5 Dígitos

| Algoritmo  | N de Threads | Tempo Médio/opr. | Repetições/s |
| :--------- | :----------: | :--------------: | :----------: |
| Sequencial |      1       |     0.0006ms     |  1.620.466   |
| Paralelo   |      1       |     0.0001ms     |  9.213.076   |
| Paralelo   |      2       |     0.0001ms     |  9.613.565   |
| Paralelo   |      4       |     0.0001ms     |  9.291.236   |
| Paralelo   |      6       |     0.0001ms     |  9.162.863   |

### Com 256 Dígitos

| Algoritmo  | N de Threads | Tempo Médio/opr | Repetições/s | Speedup |
| :--------- | :----------: | :-------------: | :----------: | :-----: |
| Sequencial |      1       |    0.0183ms     |    54.747    |  1.00x  |
| Paralelo   |      1       |    0.0191ms     |    52.576    |  0.96x  |
| Paralelo   |      2       |    0.0151ms     |    67.330    |  1.23x  |
| Paralelo   |      4       |    0.0143ms     |    70.491    |  1.29x  |
| Paralelo   |      6       |    0.0149ms     |    67.359    |  1.23x  |
| Paralelo   |      8       |    0.0700ms     |    14.298    |  0.26x  |

### Com 400 Dígitos

| Algoritmo  | N de Threads | Tempo Médio/opr | Repetições/s | Speedup |
| :--------- | :----------: | :-------------: | :----------: | :-----: |
| Sequencial |      1       |    0.0528ms     |    18.972    |  1.00x  |
| Paralelo   |      1       |    0.0555ms     |    18.026    |  0.95x  |
| Paralelo   |      2       |    0.0359ms     |    27.894    |  1.47x  |
| Paralelo   |      4       |    0.0307ms     |    32.554    |  1.72x  |
| Paralelo   |      6       |    0.0317ms     |    31.515    |  1.66x  |
| Paralelo   |      8       |    0.1195ms     |    8.368     |  0.44x  |

### Com 512 Dígitos

| Algoritmo  | N de Threads | TempoMédio/opr | Repetições/s | Speedup |
| :--------- | :----------: | :------------: | :----------: | :-----: |
| Sequencial |      1       |    0.1561ms    |    6.418     |  1.00x  |
| Paralelo   |      1       |    0.1590ms    |    6.289     |  0.98x  |
| Paralelo   |      2       |    0.1027ms    |    9.772     |  1.52x  |
| Paralelo   |      4       |    0.0881ms    |    11.553    |  1.77x  |
| Paralelo   |      6       |    0.0824ms    |    12.186    |  1.89x  |
| Paralelo   |      8       |    0.2832ms    |    3.534     |  0.55x  |

## 5. Conclusão e Pontos Notáveis

- **Estratégia de `TASK_CUTOFF = 128`:**A limitação das tarefas OpenMP nos primeiros níveis da árvore impediu a criação de muitas tarefas pequenas, e isso manteve o overhead baixo nos permitindo que tivéssemos ganho de velocidade conforme o tamanho dos números aumentava.

- **Crescimento do Speedup com a Carga de Trabalho:**
- **256 dígitos:** Pico de `1.29x`
- **400 dígitos:** Pico de `1.72x`
- **512 dígitos:** Pico de `1.89x`

- **Efeito do (*Oversubscription*):**Quando testamos com 8 threads em um processador de 6 núcleos tivemos piora no desempenho. Isso acabou nos fazendo chegar a conclusão que o número limite de threads ativas, pelo menos nesse caso, deve ser igual ou menor ao total de núcleos físicos do sistema.

- **Capacidade Máxima:** Foi definida por `#define MAX_DIGITS 1024`. Nossa implementação atual suporta números com no máximo 512 dígitos no algoritmo de Karatsuba. Vale ressaltar que esse limite vem do codigo original, apenas paralelizamos ele, sem modificações em sua lógica.
