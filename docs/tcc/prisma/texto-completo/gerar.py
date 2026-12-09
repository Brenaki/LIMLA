"""Gera leitura.html: a página de leitura do texto completo (#43).

Junta os 353 registros de ../triagem/texto-completo.csv com o resumo
(registros.csv), a decisão da triagem (decisoes.csv), o motivo de terem
passado no E10 (e10-citacoes.csv) e os dados do .bib da rodada 1, e embute
tudo em leitura.html junto com as contagens das etapas anteriores do fluxo
PRISMA. O preenchimento fica no navegador (localStorage) e sai pelos botões
de exportação.

Uso: python gerar.py
"""
import csv
import json
import re
import sys
from datetime import date
from pathlib import Path

AQUI = Path(__file__).resolve().parent
PRISMA = AQUI.parent
sys.path.insert(0, str(PRISMA))
from merge import campo_bib, norm_doi, norm_title  # noqa: E402


def ler_bib():
    texto = open(PRISMA.parent / "revisao-estruturada.bib").read()
    out = {}
    for entry in re.split(r"\n(?=@\w+\{)", texto):
        if not entry.strip().startswith("@"):
            continue
        chave = re.match(r"@\w+\{([^,]+),", entry.strip()).group(1)
        limpa = lambda s: re.sub(r"[{}]|\\[\"'`^~]", "", s or "").strip()  # noqa: E731
        out[chave] = dict(
            titulo=limpa(campo_bib(entry, "title")),
            autores=limpa(campo_bib(entry, "author")).replace(" and ", "; "),
            venue=limpa(campo_bib(entry, "booktitle") or campo_bib(entry, "journal")
                        or campo_bib(entry, "howpublished")),
            doi=norm_doi(campo_bib(entry, "doi")),
            arxiv=campo_bib(entry, "eprint"),
            nota=limpa(campo_bib(entry, "note")),
        )
    return out


def contar_fluxo(regs, e10):
    base = {}
    for linha in open(PRISMA / "contagens.md"):
        if linha.startswith("## Novos"):
            break  # a segunda tabela é de exclusivos por base, não de lidos
        m = re.match(r"\| (\w+) \| (\d+) \|", linha)
        if m and m.group(1) != "Base":
            base[m.group(1)] = int(m.group(2))
    texto = open(PRISMA / "contagens.md").read()
    num = lambda rot: int(re.search(rot + r"[^:]*: \**(\d+)", texto).group(1))  # noqa: E731
    vistos_r1 = [r for r in regs.values() if r["rodada1"] == "sim"]
    inc_r1_vistos = sum(1 for r in vistos_r1 if r["incluido_r1"] == "sim")
    dec = [r for r in csv.DictReader(open(PRISMA / "triagem" / "decisoes.csv"))]
    return dict(
        bases={k: v for k, v in base.items() if k in
               ("acm", "arxiv", "ieee", "openalex", "scopus", "semanticscholar")},
        fora_periodo=num("Removidos por ano"),
        duplicatas=num("Duplicatas removidas"),
        unicos=num("Registros únicos"),
        triados_r1=len(vistos_r1),
        excl_triagem_r1=len(vistos_r1) - inc_r1_vistos,
        triados_r2=len(dec),
        excl_triagem_r2=sum(1 for d in dec if d["decisao"] == "excluir"),
        e10_bases=e10["bases"],
        e10_outros=e10["outros"],
    )


def main():
    regs = {r["rid"]: r for r in csv.DictReader(open(PRISMA / "registros.csv"))}
    por_doi = {r["doi"]: r for r in regs.values() if r["doi"]}
    por_tit = {norm_title(r["titulo"]): r for r in regs.values()}
    dec = {r["rid"]: r for r in csv.DictReader(open(PRISMA / "triagem" / "decisoes.csv"))}
    e10 = {r["id"]: r for r in csv.DictReader(open(PRISMA / "triagem" / "e10-citacoes.csv"))}
    bib = ler_bib()

    def fonte_de(id_):
        if id_ in regs:
            return "bases", regs[id_]
        b = bib[id_]
        r = por_doi.get(b["doi"]) or por_tit.get(norm_title(b["titulo"]))
        return ("bases" if r else "outros"), r

    lista = []
    for t in csv.DictReader(open(PRISMA / "triagem" / "texto-completo.csv")):
        id_ = t["id"]
        fonte, reg = fonte_de(id_)
        item = dict(id=id_, origem=t["origem"], fonte=fonte, ano=int(t["ano"] or 0),
                    titulo=t["titulo"], doi=t["doi"], autores="", venue="", arxiv="",
                    resumo=(reg or {}).get("resumo", ""), triagem=None, nota_r1="", e10="")
        if reg:
            item["venue"] = reg["venue"]
            item["doi"] = item["doi"] or reg["doi"]
        if id_ in dec:
            d = dec[id_]
            item["triagem"] = dict(decisao=d["decisao"], qp=d["qp"], justificativa=d["justificativa"])
        if id_ in bib:
            b = bib[id_]
            item.update(autores=b["autores"], venue=b["venue"] or item["venue"], arxiv=b["arxiv"],
                        nota_r1=b["nota"])
        if id_ in e10 and e10[id_]["decisao_e10"] == "mantido":
            e = e10[id_]
            item["e10"] = f"anterior a 2021, mantido: citado por {e['citado_por_corpus']} do corpus; {e['justificativa']}"
        if item["doi"].startswith("10.48550/arxiv.") and not item["arxiv"]:
            item["arxiv"] = item["doi"].split("arxiv.", 1)[1]
        lista.append(item)

    e10_cont = {"bases": 0, "outros": 0}
    for id_, e in e10.items():
        if e["decisao_e10"] == "excluido":
            e10_cont[fonte_de(id_)[0]] += 1
    outros_total = sum(1 for k in bib if k in {i for i in e10} | {x["id"] for x in lista}
                       and fonte_de(k)[0] == "outros")
    fluxo = contar_fluxo(regs, e10_cont)
    fluxo["outros_metodos"] = outros_total

    dados = dict(gerado=date.today().isoformat(), fluxo=fluxo, registros=lista)
    modelo = (AQUI / "leitura.template.html").read_text()
    js = json.dumps(dados, ensure_ascii=False).replace("</", "<\\/")
    (AQUI / "leitura.html").write_text(modelo.replace("/*__DADOS__*/null", js))
    print(f"{len(lista)} registros; fluxo: {json.dumps(fluxo)}")


if __name__ == "__main__":
    main()
