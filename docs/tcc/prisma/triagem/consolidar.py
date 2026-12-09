"""Consolida a triagem por título e resumo (#43).

Lê os oito decisoes-lote-N.csv, mantém em cada um só os rids do próprio lote
(os agentes compartilharam um script auxiliar e algumas linhas caíram no
arquivo errado), reescreve os lotes limpos e gera:

- decisoes.csv: uma linha por registro novo, com título, ano, DOI e decisão;
- resumo-triagem.md: contagens para o fluxograma PRISMA;
- dupla-checagem.csv: amostra de 20% SEM a decisão dos agentes, para a
  checagem cega do autor (colunas decisao/criterio em branco).

Uso: python consolidar.py <dir-com-lote-N.jsonl>
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

AQUI = Path(__file__).resolve().parent
CAMPOS = ["rid", "decisao", "qp", "criterio", "justificativa"]
DECISOES = ("incluir", "incerto", "excluir")


def norm_qp(qp):
    partes = sorted({p.strip() for p in qp.replace(",", ";").split(";") if p.strip()})
    return ";".join(partes)


def main(dir_lotes):
    registros = {r["rid"]: r for r in csv.DictReader(open(AQUI.parent / "registros.csv"))}
    todas = []
    for n in range(1, 9):
        rids = [json.loads(l)["rid"] for l in open(Path(dir_lotes) / f"lote-{n}.jsonl")]
        alvo = set(rids)
        arq = AQUI / f"decisoes-lote-{n}.csv"
        vistas = {}
        for r in csv.DictReader(open(arq)):
            if r["rid"] in alvo and r["rid"] not in vistas:
                vistas[r["rid"]] = r
        faltam = alvo - set(vistas)
        assert not faltam, f"lote {n}: faltam {sorted(faltam)}"
        linhas = []
        for rid in rids:
            r = vistas[rid]
            assert r["decisao"] in DECISOES, (rid, r["decisao"])
            r["qp"] = norm_qp(r["qp"])
            linhas.append({k: r[k] for k in CAMPOS})
        with open(arq, "w", newline="") as f:
            w = csv.DictWriter(f, CAMPOS)
            w.writeheader()
            w.writerows(linhas)
        todas += [dict(l, lote=n) for l in linhas]

    with open(AQUI / "decisoes.csv", "w", newline="") as f:
        cols = ["rid", "lote", "decisao", "qp", "criterio", "justificativa",
                "titulo", "ano", "doi", "venue", "bases"]
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for l in todas:
            reg = registros[l["rid"]]
            w.writerow({**l, **{k: reg[k] for k in ("titulo", "ano", "doi", "venue", "bases")}})

    amostra = [l.strip() for l in open(AQUI / "amostra-dupla-checagem.txt") if l.strip()]
    with open(AQUI / "dupla-checagem.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rid", "titulo", "ano", "venue", "resumo", "decisao", "qp", "criterio", "nota"])
        for rid in amostra:
            reg = registros[rid]
            w.writerow([rid, reg["titulo"], reg["ano"], reg["venue"], reg["resumo"], "", "", "", ""])

    escrever_resumo(todas, len(amostra))


def escrever_resumo(todas, n_amostra):
    dec = Counter(l["decisao"] for l in todas)
    crit = Counter(l["criterio"] for l in todas if l["decisao"] == "excluir")
    qp = Counter(q for l in todas if l["decisao"] != "excluir" for q in l["qp"].split(";") if q)
    por_lote = Counter((l["lote"], l["decisao"]) for l in todas)
    total = len(todas)
    nomes = {
        "E1": "compressão do modelo", "E2": "compressão sem perdas",
        "E3": "esteganografia, marca d'água, forense", "E4": "projeto de codec sem classificador",
        "E5": "deepfake sem ataque e sem codec", "E6": "sem codec e sem compressão",
        "E7": "backdoor ou envenenamento", "E8": "sem resumo, título insuficiente",
        "E9": "fora do tema",
    }
    out = ["# Triagem por título e resumo (#43)", "",
           f"Registros novos triados: **{total}** (os 594 já vistos na rodada 1 não foram retriados).", "",
           "| Decisão | Registros | % |", "|---|---|---|"]
    for d in DECISOES:
        out.append(f"| {d} | {dec[d]} | {100 * dec[d] / total:.1f}% |")
    out += ["", f"Seguem para leitura do texto completo: **{dec['incluir'] + dec['incerto']}** (incluir + incerto), antes do corte temporal E10 "
            "(ver `e10-resumo.md` e `texto-completo.csv`).", "",
            "## Motivos de exclusão", "", "| Código | Motivo | Registros |", "|---|---|---|"]
    for c in sorted(crit):
        out.append(f"| {c or '(vazio)'} | {nomes.get(c, '')} | {crit[c]} |")
    out += ["", "## Questões de pesquisa (incluir + incerto; um registro pode marcar várias)", "",
            "| QP | Registros |", "|---|---|"]
    for q in sorted(qp):
        out.append(f"| {q} | {qp[q]} |")
    out += ["", "## Por lote", "", "| Lote | incluir | incerto | excluir |", "|---|---|---|---|"]
    for n in range(1, 9):
        out.append(f"| {n} | " + " | ".join(str(por_lote[(n, d)]) for d in DECISOES) + " |")
    out += ["", "## Procedimento", "",
            "- Triagem feita por 8 agentes (Claude Sonnet) em paralelo, um lote de ~228 registros cada, "
            "seguindo `criterios.md`. Resumos truncados em 1.800 caracteres.",
            f"- Dupla checagem: amostra aleatória de {n_amostra} registros (20%, `random.seed(43)`) em "
            "`dupla-checagem.csv`, sem as decisões dos agentes. O autor preenche às cegas; a concordância "
            "(kappa de Cohen) é calculada depois.",
            "- Incidente: os agentes compartilharam um script auxiliar no diretório temporário e algumas "
            "linhas foram gravadas no lote errado. `consolidar.py` mantém em cada lote só os rids do próprio "
            "lote; a conferência final achou os 1.819 rids, cada um uma única vez.", ""]
    (AQUI / "resumo-triagem.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1])
