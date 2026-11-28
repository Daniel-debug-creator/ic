"""GRASP multiobjetivo para corte unidimensional com sobras aproveitáveis.

Baseado nos Algoritmos 1 e 3 a 8 de Ravelo, Meneses e Santos (2020).
Classes comuns, sem dataclasses. Usa apenas a biblioteca padrão do Python.
"""

import math
import random
from collections import Counter


class Instancia:
    """
Representa os dados de um problema de corte unidimensional.

Armazena:
- comprimentos: tamanhos das barras disponíveis;
- estoque: quantidade disponível de cada tipo de barra;
- padrao: indica se cada barra é padrão ou retalho antigo;
- tamanhos: comprimentos das peças que precisam ser cortadas;
- demandas: quantidade necessária de cada tipo de peça;
- delta: tamanho mínimo para uma sobra ser reaproveitável;
- limites_pequenos: limite de sobra pequena para cada barra;
- divisor: MDC dos tamanhos das peças, usado para acelerar a mochila;
- tamanhos_mochila: tamanhos reduzidos pelo divisor;
- ordem_objetos: índices das barras ordenados por comprimento.

Também possui métodos para calcular recursos restantes,
validar soluções e avaliar seus resultados.
"""

    def __init__(self, objetos, itens, beta=0.005, teta=0.05, delta=None):
        # objetos: (comprimento, quantidade, eh_barra_padrao)
        # itens: (comprimento, demanda)
        if not objetos or not itens:
            raise ValueError("Informe os objetos e os itens.")
        if not 0 < beta < 1 or not 0 < teta < 1:
            raise ValueError("Beta e teta devem estar entre zero e um.")

        self.comprimentos = []
        self.estoque = []
        self.padrao = []
        for comprimento, quantidade, eh_padrao in objetos:
            if comprimento <= 0 or quantidade < 0 or int(comprimento) != comprimento or int(quantidade) != quantidade:
                raise ValueError("Objeto com comprimento ou quantidade inválida.")
            self.comprimentos.append(int(comprimento))
            self.estoque.append(int(quantidade))
            self.padrao.append(bool(eh_padrao))

        self.tamanhos = []
        self.demandas = []
        for comprimento, demanda in itens:
            if comprimento <= 0 or demanda < 0 or int(comprimento) != comprimento or int(demanda) != demanda:
                raise ValueError("Peça com comprimento ou demanda inválida.")
            self.tamanhos.append(int(comprimento))
            self.demandas.append(int(demanda))

        # Se todas as peças têm um divisor comum, a mochila trabalha em
        # unidades menores sem alterar o resultado ótimo.
        self.divisor = math.gcd(*self.tamanhos)
        self.tamanhos_mochila = [t // self.divisor for t in self.tamanhos]

        self.delta = min(self.tamanhos) if delta is None else delta
        if self.delta <= 0:
            raise ValueError("Delta deve ser positivo.")

        self.limites_pequenos = []
        for k, comprimento in enumerate(self.comprimentos):
            fracao = beta if self.padrao[k] else teta
            self.limites_pequenos.append(fracao * comprimento)

        self.ordem_objetos = sorted(range(len(self.estoque)), key=self.comprimentos.__getitem__)

    def restantes(self, solucao):
        '''
        Calcula a demanda e o estoque restantes após os cortes de uma solução.

        Cria cópias das demandas e do estoque original para não modificar
        os dados da instância.

        Para cada padrão de corte:
        - Desconta uma barra do tipo utilizado.
        - Desconta as peças produzidas de suas respectivas demandas.

        Retorna duas listas: demanda restante e estoque restante.
        '''
        demanda = self.demandas.copy()
        estoque = self.estoque.copy()
        for corte in solucao:
            estoque[corte.objeto] -= 1
            for i, quantidade in enumerate(corte.pecas):
                demanda[i] -= quantidade
        return demanda, estoque

    def validar(self, solucao):
        '''
        Verifica se uma solução de corte é válida.

        Confere se:
        - Os objetos utilizados existem.
        - Cada padrão possui a quantidade correta de tipos de peças.
        - Nenhum padrão está vazio ou ultrapassa o comprimento da barra.
        - As quantidades de peças são inteiras e não negativas.
        - A quantidade de barras utilizadas não ultrapassa o estoque.
        - A produção atende exatamente à demanda, sem faltar ou exceder peças.

        Retorna True se todas as condições forem atendidas.
        Caso contrário, retorna False.
        '''
        demanda = self.demandas.copy()
        estoque = self.estoque.copy()
        for corte in solucao:
            k = corte.objeto
            if not 0 <= k < len(estoque) or len(corte.pecas) != len(demanda):
                return False
            if corte.resto < 0 or not any(corte.pecas):
                return False
            estoque[k] -= 1
            if estoque[k] < 0:
                return False
            for i, quantidade in enumerate(corte.pecas):
                if type(quantidade) is not int or quantidade < 0:
                    return False
                demanda[i] -= quantidade
                if demanda[i] < 0:
                    return False
        return not any(demanda)

    def avaliar(self, solucao):
        '''
        Avalia uma solução completa de corte, calculando suas métricas.

        Para cada padrão, contabiliza:
        - A perda de material, quando a sobra não é aproveitável.
        - Os novos retalhos gerados pelos cortes.
        - A quantidade de sobras pequenas e intermediárias.

        Também contabiliza os retalhos antigos que permaneceram no estoque.

        Retorna um dicionário contendo:
        - perda: comprimento total desperdiçado.
        - retalhos: quantidade final de retalhos.
        - retalhos_gerados: quantidade de novos retalhos.
        - pequenos: número de cortes com sobra pequena.
        - intermediarios: número de cortes com sobra intermediária.
        - cortes: número total de padrões de corte utilizados.

        As principais métricas de otimização do GRASP são a perda total
        e a quantidade final de retalhos.
        '''
        usados = [0] * len(self.estoque)
        resultado = {"perda": 0, "retalhos": 0, "retalhos_gerados": 0,
                     "pequenos": 0, "intermediarios": 0, "cortes": len(solucao)}
        for corte in solucao:
            usados[corte.objeto] += 1
            if corte.tipo == "retalho":
                resultado["retalhos"] += 1
                resultado["retalhos_gerados"] += 1
            else:
                resultado["perda"] += corte.resto
                if corte.tipo == "pequena":
                    resultado["pequenos"] += 1
                elif corte.tipo == "intermediaria":
                    resultado["intermediarios"] += 1

        for k in range(len(self.estoque)):
            if not self.padrao[k]:
                resultado["retalhos"] += self.estoque[k] - usados[k]
        return resultado


class Padrao:
    """
    Representa um padrão de corte realizado em uma barra.

    Armazena:
    - objeto: índice do tipo de barra utilizado.
    - pecas: quantidade produzida de cada tipo de peça.
    - resto: comprimento que sobra após o corte.
    - tipo: classificação da sobra.
    - prioridade: preferência do padrão na heurística.

    As quantidades são armazenadas em uma tupla para evitar
    modificações acidentais.

    A sobra, sua classificação e sua prioridade são calculadas
    uma única vez na criação do objeto, evitando cálculos
    repetidos durante a execução do GRASP.

    Quanto menor a prioridade, mais interessante é o padrão:
    0 = corte exato
    1 = sobra pequena
    2 = retalho aproveitável
    3 = sobra intermediária
    4 = corte inválido

    __slots__ reduz o consumo de memória dos objetos Padrao.
    """

    # Muitos padrões são criados na busca; slots economiza memória por padrão.
    __slots__ = ("objeto", "pecas", "resto", "tipo", "prioridade")

    def __init__(self, instancia, objeto, pecas):
        self.objeto = objeto
        self.pecas = tuple(pecas)
        usado = sum(q * t for q, t in zip(self.pecas, instancia.tamanhos))
        self.resto = instancia.comprimentos[objeto] - usado

        if self.resto < 0:
            self.tipo = "invalido"
            self.prioridade = 4
        elif self.resto == 0:
            self.tipo = "zero"
            self.prioridade = 0
        elif self.resto >= instancia.delta:
            self.tipo = "retalho"
            self.prioridade = 2
        elif self.resto <= instancia.limites_pequenos[objeto]:
            self.tipo = "pequena"
            self.prioridade = 1
        else:
            self.tipo = "intermediaria"
            self.prioridade = 3


class GRASP:
    """Constrói e melhora soluções, mantendo uma aproximação da fronteira de Pareto."""

    def __init__(self, instancia, max_iteracoes=100, max_sem_melhora=10,
                 max_busca_local=100, max_local_sem_melhora=10, tamanho_pool=10,
                 semente=1, fracao_retalhos=0.5, fracao_pequenos=0.5,
                 explorar_misturas=True):
        if min(max_iteracoes, max_busca_local, tamanho_pool) < 1:
            raise ValueError("Iterações e tamanho do pool devem ser positivos.")
        self.inst = instancia
        self.max_iteracoes = max_iteracoes
        self.max_sem_melhora = max_sem_melhora
        self.max_busca_local = max_busca_local
        self.max_local_sem_melhora = max_local_sem_melhora
        self.tamanho_pool = tamanho_pool
        self.fracao_retalhos = fracao_retalhos
        self.fracao_pequenos = fracao_pequenos
        self.explorar_misturas = explorar_misturas
        self.aleatorio = random.Random(semente)

    @staticmethod
    def adicionar(solucao, demanda, estoque, corte):
        '''
        Tenta adicionar um padrão de corte à solução.

        Verifica se:
        - Existe estoque disponível do tipo de barra escolhido.
        - O padrão produz pelo menos uma peça.
        - As quantidades não ultrapassam a demanda restante.

        Se o padrão for aceito:
        - Adiciona o corte à solução.
        - Desconta uma barra do estoque.
        - Desconta as peças produzidas da demanda.

        Retorna True se adicionou o corte ou False caso contrário.

        Altera diretamente as listas solucao, demanda e estoque.
        '''
        k = corte.objeto
        if estoque[k] <= 0 or not any(corte.pecas):
            return False
        if any(q > d for q, d in zip(corte.pecas, demanda)):
            return False
        solucao.append(corte)
        estoque[k] -= 1
        for i, q in enumerate(corte.pecas):
            demanda[i] -= q
        return True

    def first_fit(self, k, demanda, ordem, pecas=None, ignorar=-1):
        
        inst = self.inst
        pecas = [0] * len(demanda) if pecas is None else list(pecas)
        capacidade = inst.comprimentos[k]
        capacidade -= sum(q * t for q, t in zip(pecas, inst.tamanhos))
        for i in ordem:
            if i != ignorar:
                qtd = min(demanda[i] - pecas[i], capacidade // inst.tamanhos[i])
                if qtd > 0:
                    pecas[i] += qtd
                    capacidade -= qtd * inst.tamanhos[i]
        return Padrao(inst, k, pecas)

    def misturar_padrao(self, corte, demanda, ordem):
        inst = self.inst
        for i in ordem:
            if corte.pecas[i] < 2:
                continue
            pecas = list(corte.pecas)
            pecas[i] -= 2
            novo = self.first_fit(corte.objeto, demanda, ordem, pecas, ignorar=i)
            if (novo.tipo == "pequena" and
                    any(novo.pecas[j] > corte.pecas[j] for j in range(len(pecas)) if j != i)):
                return novo
        return None

    def construtiva(self, demanda, estoque, ordem, misturas=0):
        """Algoritmo 1: First Fit e tentativas de recombinar os itens."""
        inst = self.inst
        demanda, estoque = demanda.copy(), estoque.copy()
        solucao = []
        while any(demanda):
            candidatos = []
            encontrou_exato = False
            for k in inst.ordem_objetos:
                if estoque[k] <= 0:
                    continue
                corte = self.first_fit(k, demanda, ordem)
                if not any(corte.pecas):
                    continue
                if corte.resto == 0:
                    if misturas:
                        misto = self.misturar_padrao(corte, demanda, ordem)
                        if misto is not None:
                            corte = misto
                            misturas -= 1
                    self.adicionar(solucao, demanda, estoque, corte)
                    encontrou_exato = True
                else:
                    candidatos.append(corte)

            if encontrou_exato:
                continue
            if not candidatos:
                return None

            alternativas = candidatos.copy()
            exato = None
            for corte in candidatos:
                pecas = list(corte.pecas)
                for i in ordem:
                    while pecas[i] > 0:
                        pecas[i] -= 1
                        novo = self.first_fit(corte.objeto, demanda, ordem, pecas, ignorar=i)
                        if any(novo.pecas):
                            alternativas.append(novo)
                            if novo.resto == 0:
                                exato = novo
                                break
                    if exato is not None:
                        break
                if exato is not None:
                    break
            escolhido = exato if exato is not None else min(
                alternativas, key=lambda p: (p.prioridade, p.resto))
            if misturas and escolhido.resto == 0:
                misto = self.misturar_padrao(escolhido, demanda, ordem)
                if misto is not None:
                    escolhido = misto
                    misturas -= 1
            self.adicionar(solucao, demanda, estoque, escolhido)
        return solucao

    def mochila(self, demanda, capacidade):
        """Mochila limitada exata usando programação dinâmica com bits."""
        tamanhos = self.inst.tamanhos_mochila
        capacidade //= self.inst.divisor
        if sum(q * t for q, t in zip(demanda, tamanhos)) <= capacidade:
            return demanda.copy()
        if all(q == 0 or t > capacidade for q, t in zip(demanda, tamanhos)):
            return [0] * len(demanda)

        mascara = (1 << (capacidade + 1)) - 1
        estados = [1]
        blocos = []
        for i, tamanho in enumerate(tamanhos):
            quantidade = min(demanda[i], capacidade // tamanho)
            bloco = 1
            while quantidade > 0:
                qtd = min(bloco, quantidade)
                peso = qtd * tamanho
                anterior = estados[-1]
                estados.append(anterior | ((anterior << peso) & mascara))
                blocos.append((i, qtd, peso))
                quantidade -= qtd
                bloco *= 2
                if (estados[-1] >> capacidade) & 1:
                    break
            if (estados[-1] >> capacidade) & 1:
                break

        resto = estados[-1].bit_length() - 1
        pecas = [0] * len(demanda)
        for j in range(len(blocos) - 1, -1, -1):
            if not (estados[j] >> resto) & 1:
                i, qtd, peso = blocos[j]
                pecas[i] += qtd
                resto -= peso
        return pecas

    def reconstruir_com_mochila(self, mantidos, ordem, gerar_retalho=False):
        """Algoritmos 6 e 7: reconstroem os cortes com mochila limitada."""
        inst = self.inst
        solucao = mantidos.copy()
        demanda, estoque = inst.restantes(solucao)
        tem_zero_ou_retalho = any(p.tipo in ("zero", "retalho") for p in solucao)
        while any(demanda):
            melhor = None
            calculados = {}
            for k, quantidade in enumerate(estoque):
                if quantidade <= 0:
                    continue
                tamanho = inst.comprimentos[k]
                if tamanho not in calculados:
                    calculados[tamanho] = self.mochila(demanda, tamanho)
                pecas = calculados[tamanho]
                if not any(pecas):
                    continue
                corte = Padrao(inst, k, pecas)
                if melhor is None or corte.resto < melhor.resto:
                    melhor = corte
            if melhor is None:
                return None

            if (gerar_retalho and not tem_zero_ou_retalho and
                    sum(melhor.pecas) > 1 and melhor.tipo != "retalho"):
                pecas = list(melhor.pecas)
                i = next(i for i in ordem if pecas[i])
                pecas[i] -= 1
                melhor = Padrao(inst, melhor.objeto, pecas)
            if not self.adicionar(solucao, demanda, estoque, melhor):
                return None
            if melhor.tipo in ("zero", "retalho"):
                tem_zero_ou_retalho = True
        return solucao

    def melhorar_padroes(self, atual, ordem):
        '''
            Tenta melhorar uma solução substituindo os padrões
            que possuem sobras intermediárias.

            atual: solução que queremos melhorar.
            ordem: ordem dos tipos de peças usada para retirar
                   peças quando a combinação não cabe na barra.

            Retorna a solução reconstruída ou None se falhar.
            '''
        inst = self.inst

        # Preserva os cortes bons e devolve os intermediários à reconstrução.
        solucao = [p for p in atual if p.tipo != "intermediaria"]
        demanda, estoque = inst.restantes(solucao)

        while any(demanda):

            # Identifica as barras disponíveis e a maior capacidade.
            disponiveis = [k for k, qtd in enumerate(estoque) if qtd > 0]
            if not disponiveis:
                return None
            capacidade = max(inst.comprimentos[k] for k in disponiveis)
            pecas = demanda.copy()

            # Começa tentando produzir toda a demanda restante em uma barra.
            total = sum(q * t for q, t in zip(pecas, inst.tamanhos))
            pos = 0

            # Retira peças seguindo a ordem até a combinação caber na maior barra.
            while total > capacidade:
                i = ordem[pos % len(ordem)]
                if pecas[i]:
                    pecas[i] -= 1
                    total -= inst.tamanhos[i]
                pos += 1
            if not any(pecas):
                return None

            # Encontra os tipos de barras capazes de receber essa combinação.
            viaveis = [k for k in disponiveis if inst.comprimentos[k] >= total]
            if (sum(pecas) > 1 and
                    all(Padrao(inst, k, pecas).tipo == "intermediaria" for k in viaveis)):
                menor = min((i for i, q in enumerate(pecas) if q), key=inst.tamanhos.__getitem__)
                pecas[menor] -= 1
                total -= inst.tamanhos[menor]
                viaveis = [k for k in disponiveis if inst.comprimentos[k] >= total]
            preferidos = [k for k in viaveis if Padrao(inst, k, pecas).tipo != "intermediaria"]
            k = min(preferidos or viaveis, key=inst.comprimentos.__getitem__)
            self.adicionar(solucao, demanda, estoque, Padrao(inst, k, pecas))
        return solucao

    def vizinho(self, atual, ultimo, ordem):
        """Algoritmo 4: escolhe entre os movimentos 5, 6, 7 e 8."""
        categorias = Counter(p.tipo for p in atual)
        pequenos, retalhos = categorias["pequena"], categorias["retalho"]
        if categorias["intermediaria"] and ultimo != "melhorar":
            return self.melhorar_padroes(atual, ordem), "melhorar"

        mantidos = [p for p in atual if p.resto == 0]
        if retalhos > self.fracao_retalhos * pequenos and ultimo != "retalhos":
            return self.reconstruir_com_mochila(mantidos, ordem), "retalhos"
        if pequenos > self.fracao_pequenos * retalhos and ultimo != "pequenos":
            return self.reconstruir_com_mochila(mantidos, ordem, True), "pequenos"

        nova_ordem = ordem.copy()
        self.aleatorio.shuffle(nova_ordem)
        demanda, estoque = self.inst.restantes(mantidos)
        complemento = self.construtiva(demanda, estoque, nova_ordem)
        if complemento is None:
            return None, "diversificar"
        return mantidos + complemento, "diversificar"

    @staticmethod
    def domina(a, b):
        return a[0] <= b[0] and a[1] <= b[1] and a != b

    @staticmethod
    def classe_solucao(m):
        poucos = math.ceil(0.10 * m["cortes"])
        muito_poucos = math.ceil(0.03 * m["cortes"])
        if m["intermediarios"] == 0 and m["pequenos"] <= poucos and m["retalhos_gerados"] <= muito_poucos:
            return 0
        if m["intermediarios"] <= poucos and m["retalhos_gerados"] <= poucos:
            return 1
        return 2

    def entrada(self, solucao):
        m = self.inst.avaliar(solucao)
        chave = tuple(sorted((p.objeto, p.pecas) for p in solucao))
        return {"solucao": solucao, "chave": chave,
                "valor": (m["perda"], m["retalhos"]), "classe": self.classe_solucao(m)}

    def melhor_que(self, a, b, pool):
        domina = self.domina
        if domina(a["valor"], b["valor"]):
            return True
        if domina(b["valor"], a["valor"]):
            return False
        dominam_a = sum(domina(p["valor"], a["valor"]) for p in pool)
        dominam_b = sum(domina(p["valor"], b["valor"]) for p in pool)
        if dominam_a != dominam_b:
            return dominam_a < dominam_b
        if a["classe"] != b["classe"]:
            return a["classe"] < b["classe"]
        vence_a = sum(domina(a["valor"], p["valor"]) for p in pool)
        vence_b = sum(domina(b["valor"], p["valor"]) for p in pool)
        return vence_a > vence_b

    def atualizar_pool(self, pool, candidata):
        if candidata is None or not self.inst.validar(candidata):
            return False
        nova = self.entrada(candidata)
        if any(p["chave"] == nova["chave"] for p in pool):
            return False
        if len(pool) < self.tamanho_pool:
            pool.append(nova)
            return True

        def nota_ruim(p):
            dominam = sum(self.domina(q["valor"], p["valor"]) for q in pool)
            dominados = sum(self.domina(p["valor"], q["valor"]) for q in pool)
            return dominam, p["classe"], -dominados, p["valor"][0], p["valor"][1]

        pior = max(range(len(pool)), key=lambda i: nota_ruim(pool[i]))
        if self.melhor_que(nova, pool[pior], pool):
            pool[pior] = nova
            return True
        return False

    def resolver(self):
        """Algoritmo 3: devolve soluções não dominadas (aproximação de Pareto)."""
        inst = self.inst
        pool = []
        sem_melhora = 0
        for tentativa in range(self.max_iteracoes):
            ordem = list(range(len(inst.tamanhos)))
            self.aleatorio.shuffle(ordem)
            misturas = 5 * (tentativa % 7) if self.explorar_misturas else 0
            atual = self.construtiva(inst.demandas, inst.estoque, ordem, misturas)
            if atual is None:
                sem_melhora += 1
                if sem_melhora >= self.max_sem_melhora:
                    break
                continue

            atualizou = False
            sem_melhora_local = 0
            ultimo_movimento = None
            for _ in range(self.max_busca_local):
                if self.atualizar_pool(pool, atual):
                    atualizou = True
                    sem_melhora_local = 0
                else:
                    sem_melhora_local += 1
                if sem_melhora_local >= self.max_local_sem_melhora:
                    break
                proxima, ultimo_movimento = self.vizinho(atual, ultimo_movimento, ordem)
                if proxima is None or not inst.validar(proxima):
                    break
                atual = proxima

            sem_melhora = 0 if atualizou else sem_melhora + 1
            if sem_melhora >= self.max_sem_melhora:
                break

        if not pool:
            raise ValueError("Não foi possível satisfazer a demanda com o estoque informado.")

        pareto = []
        vistos = set()
        for p in pool:
            if any(self.domina(q["valor"], p["valor"]) for q in pool):
                continue
            if p["valor"] not in vistos:
                vistos.add(p["valor"])
                pareto.append(p)
        pareto.sort(key=lambda p: p["valor"])
        return [p["solucao"] for p in pareto]


def mostrar_resultados(instancia, solucoes):
    for numero, solucao in enumerate(solucoes, 1):
        m = instancia.avaliar(solucao)
        print(f"\nSolução {numero}: perda {m['perda']}, retalhos {m['retalhos']}, cortes {m['cortes']}")
        repeticoes = Counter((p.objeto, p.pecas, p.resto, p.tipo) for p in solucao)
        for (k, pecas, resto, tipo), qtd in sorted(repeticoes.items()):
            descricao = ", ".join(f"{n}x{instancia.tamanhos[i]}" for i, n in enumerate(pecas) if n)
            print(f"  {qtd}x barra {instancia.comprimentos[k]} -> {descricao} | sobra {resto} ({tipo})")


if __name__ == "__main__":
    instancia = Instancia(
        objetos=[(1000, 200, True)],
        itens=[(99, 67), (100, 903), (300, 9)],
        beta=0.005, delta=99,
    )
    solucoes = GRASP(instancia, max_iteracoes=30, max_busca_local=20, semente=1).resolver()
    mostrar_resultados(instancia, solucoes)

