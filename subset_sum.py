"""Compara três heurísticas nas dez instâncias do trabalho."""

from math import exp
from random import Random
from statistics import median
from time import perf_counter_ns


# Cada instância contém o alvo e os valores na ordem do enunciado.
INSTANCIAS = (
    (10, (2, 4, 6, 8)),
    (26, (3, 7, 8, 12, 15, 18)),
    (55, (5, 10, 15, 20, 25, 30, 35, 40)),
    (123, (12, 19, 24, 33, 41, 50, 58, 62, 70, 85)),
    (250, (22, 38, 45, 51, 60, 67, 72, 80, 89, 95, 105, 112)),
    (415, (14, 28, 35, 42, 56, 63, 78, 85, 91, 104, 118, 127, 135, 142, 150)),
    (780, (23, 31, 45, 52, 68, 75, 84, 96, 103, 115, 124, 136, 148, 152,
           165, 172, 186, 194, 205, 218)),
    (1500, (18, 25, 34, 41, 49, 58, 62, 75, 83, 91, 105, 114, 122, 136, 143,
            157, 165, 178, 185, 192, 206, 215, 228, 235, 244, 256, 263, 275, 281, 294)),
    (3200, (42, 55, 68, 74, 85, 96, 102, 115, 128, 134, 147, 156, 168, 175, 189,
            196, 208, 215, 227, 239, 245, 258, 266, 278, 287, 295, 308, 316, 325,
            338, 345, 357, 368, 375, 388, 396, 405, 418, 427, 436)),
    (5000, (51, 63, 75, 88, 94, 106, 118, 125, 137, 149, 158, 166, 179, 185, 197,
            208, 214, 226, 238, 247, 255, 269, 276, 288, 295, 307, 319, 328, 341,
            352, 364, 375, 386, 398, 405, 417, 429, 436, 448, 455, 467, 478, 489,
            496, 508, 515, 527, 538, 546, 559)),
)
SEMENTES = range(31)
PERFIS = ((15, 0.5, 0.98), (40, 0.1, 0.99), (100, 0.05, 0.995))


def first_fit(valores, alvo):
    escolhidos, soma = [], 0
    for valor in valores:
        if soma + valor <= alvo:
            escolhidos.append(valor)
            soma += valor
    return escolhidos, soma


def estado_inicial(valores, alvo, rng):
    ordem = list(range(len(valores)))
    rng.shuffle(ordem)
    escolhidos, soma = set(), 0
    for indice in ordem:
        if soma + valores[indice] <= alvo and rng.randrange(2):
            escolhidos.add(indice)
            soma += valores[indice]
    return escolhidos, soma


def vizinhos(valores, alvo, escolhidos, soma):
    """Gera (variação da soma, índice a remover, índice a adicionar)."""
    fora = [i for i in range(len(valores)) if i not in escolhidos]
    folga = alvo - soma
    for entrada in fora:
        if valores[entrada] <= folga:
            yield valores[entrada], None, entrada
    for saida in sorted(escolhidos):
        yield -valores[saida], saida, None
        for entrada in fora:
            delta = valores[entrada] - valores[saida]
            if delta <= folga:
                yield delta, saida, entrada


def aplicar(escolhidos, saida, entrada):
    if saida is not None:
        escolhidos.remove(saida)
    if entrada is not None:
        escolhidos.add(entrada)


def subida_encosta(valores, alvo, rng):
    escolhidos, soma = estado_inicial(valores, alvo, rng)
    while soma < alvo:
        delta, saida, entrada = max(
            vizinhos(valores, alvo, escolhidos, soma),
            key=lambda movimento: movimento[0],
            default=(0, None, None),
        )
        if delta <= 0:
            break
        aplicar(escolhidos, saida, entrada)
        soma += delta
    return [valores[i] for i in sorted(escolhidos)], soma


def tempera_simulada(valores, alvo, rng, temperatura, final, taxa):
    escolhidos, soma = estado_inicial(valores, alvo, rng)
    melhores, melhor_soma = escolhidos.copy(), soma
    opcoes = None
    while temperatura > final and melhor_soma < alvo:
        # A vizinhança só muda quando um movimento é aceito.
        if opcoes is None:
            opcoes = list(vizinhos(valores, alvo, escolhidos, soma))
        if not opcoes:
            break
        delta, saida, entrada = rng.choice(opcoes)
        if delta >= 0 or rng.random() < exp(delta / temperatura):
            aplicar(escolhidos, saida, entrada)
            soma += delta
            opcoes = None
            if soma > melhor_soma:
                melhores, melhor_soma = escolhidos.copy(), soma
        temperatura *= taxa
    return [valores[i] for i in sorted(melhores)], melhor_soma


def otimo_exato(valores, alvo):
    # O bit s indica que existe um subconjunto com soma s.
    somas = 1
    mascara = (1 << (alvo + 1)) - 1
    for valor in valores:
        if valor <= alvo:
            somas = (somas | (somas << valor)) & mascara
    return somas.bit_length() - 1


def medir(funcao, *argumentos):
    inicio = perf_counter_ns()
    _, soma = funcao(*argumentos)
    return soma, perf_counter_ns() - inicio


def resumir(medicoes, otimo):
    somas, tempos = zip(*medicoes)
    return {
        "soma": median(somas),
        "tempo_us": median(tempos) / 1_000,
        "tempo_total_ms": sum(tempos) / 1_000_000,
        "acertos": somas.count(otimo),
    }


def experimentar():
    linhas = []
    for numero, (alvo, valores) in enumerate(INSTANCIAS, 1):
        otimo = otimo_exato(valores, alvo)
        linhas.append({
            "instancia": numero,
            "n": len(valores),
            "alvo": alvo,
            "otimo": otimo,
            "first_fit": resumir(
                [medir(first_fit, valores, alvo) for _ in SEMENTES], otimo
            ),
            "decrescente": first_fit(sorted(valores, reverse=True), alvo)[1],
            "subida": resumir(
                [medir(subida_encosta, valores, alvo, Random(s)) for s in SEMENTES], otimo
            ),
            "tempera": {
                perfil: resumir(
                    [medir(tempera_simulada, valores, alvo, Random(s), *perfil) for s in SEMENTES],
                    otimo,
                )
                for perfil in PERFIS
            },
        })

    perfis = {
        perfil: {
            chave: sum(linha["tempera"][perfil][chave] for linha in linhas)
            for chave in ("acertos", "tempo_total_ms")
        }
        for perfil in PERFIS
    }
    melhor = max(dados["acertos"] for dados in perfis.values())
    total = len(linhas) * len(SEMENTES)
    # Seleciona o perfil mais rápido a até 1 ponto percentual do melhor.
    escolhido = min(
        (perfil for perfil, dados in perfis.items() if 100 * (melhor - dados["acertos"]) <= total),
        key=lambda perfil: perfis[perfil]["tempo_total_ms"],
    )
    return linhas, perfis, escolhido


def exibir():
    linhas, perfis, escolhido = experimentar()
    print("Medianas (soma / diferença para o alvo / tempo em µs)")
    print("Inst. | N | Alvo | Ótimo | First Fit | Subida | Têmpera | FF decrescente")
    for linha in linhas:
        alvo = linha["alvo"]
        resultados = (linha["first_fit"], linha["subida"], linha["tempera"][escolhido])
        celulas = [
            f"{dados['soma']} / {alvo - dados['soma']} / {dados['tempo_us']:.1f}"
            for dados in resultados
        ]
        print(linha["instancia"], linha["n"], alvo, linha["otimo"], *celulas,
              linha["decrescente"], sep=" | ")

    print("\nTêmpera  (temperatura inicial, final, taxa) | acertos | tempo total em ms")
    for perfil, dados in perfis.items():
        print(f"{perfil} | {dados['acertos']} | {dados['tempo_total_ms']:.1f}")
    print(f"Perfil escolhido {escolhido}")
    print("Acertos da subida por instância", [linha["subida"]["acertos"] for linha in linhas])


if __name__ == "__main__":
    exibir()
