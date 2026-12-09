#!/usr/bin/env python3
"""Junta e deduplica os registros das buscas da revisão PRISMA (issue #43).

Fontes:
  exports/rodada1/*.json  -> OpenAlex (OA), arXiv (AX), Semantic Scholar (S2), top <=40 salvos por busca
  exports/ieee/*.csv      -> IEEE Xplore (filtro 2016-2026 aplicado aqui, na coluna "Publication Year")
  exports/scopus/*.csv    -> Scopus (filtro de ano já na string)
  exports/acm/*.bib       -> ACM DL (filtro de ano já na busca)

Deduplicação: DOI normalizado; na falta de DOI, título normalizado
(minúsculas, só alfanuméricos, primeiros 60 caracteres), o mesmo critério da rodada 1.

Saídas:
  registros.csv  -> um registro único por linha, com as buscas em que apareceu e as marcas
                    "rodada1" (já visto na revisão anterior) e "incluido_r1" (está no .bib dos 61)
  contagens.md   -> números para o fluxograma PRISMA

Uso: python3 merge.py   (rodar dentro de docs/tcc/prisma)
"""
import csv
import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict

csv.field_size_limit(sys.maxsize)
ANO_MIN, ANO_MAX = 2016, 2026


def norm_doi(doi):
    if not doi:
        return ""
    doi = doi.strip().lower()
    doi = re.sub(r"^https?://(dx\.)?doi(-org\.[^/]+|\.org)/", "", doi)
    return doi if doi.startswith("10.") else ""


def norm_title(t):
    t = re.sub(r"<[^>]+>|&lt;.*?&gt;", "", t or "")
    return re.sub(r"[^a-z0-9]", "", t.lower())[:60]


def ano(v):
    m = re.search(r"\d{4}", str(v or ""))
    return int(m.group()) if m else None


def ler_rodada1():
    for f in sorted(glob.glob("exports/rodada1/[QR]*.json")):
        d = json.load(open(f))
        base = {"openalex": "openalex", "arxiv": "arxiv", "s2": "semanticscholar"}[d["db"]]
        for r in d["results"]:
            yield dict(base=base, busca=d["qid"].split("-")[0], titulo=r.get("title") or "",
                       ano=ano(r.get("year")), doi=norm_doi(r.get("doi") or ""),
                       venue=r.get("venue") or "", resumo=r.get("abstract") or "", rodada=1)


def ler_ieee():
    for f in sorted(glob.glob("exports/ieee/*.csv")):
        busca = os.path.basename(f)[:-4]
        for r in csv.DictReader(open(f, encoding="utf-8-sig")):
            yield dict(base="ieee", busca=busca, titulo=r["Document Title"], ano=ano(r["Publication Year"]),
                       doi=norm_doi(r.get("DOI")), venue=r.get("Publication Title", ""),
                       resumo=r.get("Abstract", ""), rodada=2)


def ler_scopus():
    for f in sorted(glob.glob("exports/scopus/*.csv")):
        busca = os.path.basename(f)[:-4]
        for r in csv.DictReader(open(f, encoding="utf-8-sig")):
            yield dict(base="scopus", busca=busca, titulo=r["title"], ano=ano(r["year"]), doi="",
                       venue=r.get("source", ""), resumo=r.get("abstract", ""), rodada=2)


def campo_bib(entry, nome):
    m = re.search(r"^\s*" + nome + r"\s*=\s*\{(.*?)\},?\s*$", entry, re.M | re.S | re.I)
    return re.sub(r"\s+", " ", m.group(1)).strip() if m else ""


def ler_acm():
    for f in sorted(glob.glob("exports/acm/*.bib")):
        busca = os.path.basename(f)[:-4]
        for entry in re.split(r"\n(?=@\w+\{)", open(f).read()):
            if not entry.strip().startswith("@"):
                continue
            yield dict(base="acm", busca=busca, titulo=campo_bib(entry, "title"),
                       ano=ano(campo_bib(entry, "year")), doi=norm_doi(campo_bib(entry, "doi")),
                       venue=campo_bib(entry, "journal") or campo_bib(entry, "booktitle"),
                       resumo=campo_bib(entry, "abstract"), rodada=2)


def incluidos_r1():
    texto = open("../revisao-estruturada.bib").read()
    dois, titulos = set(), set()
    for entry in re.split(r"\n(?=@\w+\{)", texto):
        if not entry.strip().startswith("@"):
            continue
        if re.search(r"CONTEXTO|EXCLU", campo_bib(entry, "note"), re.I):
            continue
        dois.add(norm_doi(campo_bib(entry, "doi")))
        titulos.add(norm_title(campo_bib(entry, "title").replace("{", "").replace("}", "")))
    dois.discard("")
    return dois, titulos


def main():
    brutos = list(ler_rodada1()) + list(ler_ieee()) + list(ler_scopus()) + list(ler_acm())
    por_base = Counter(r["base"] for r in brutos)

    fora_do_ano = [r for r in brutos if r["ano"] and not (ANO_MIN <= r["ano"] <= ANO_MAX)]
    validos = [r for r in brutos if not (r["ano"] and not (ANO_MIN <= r["ano"] <= ANO_MAX))]

    # Agrupa: DOI primeiro; título normalizado liga registros sem DOI (ex.: Scopus) aos com DOI.
    grupos, chave_doi, chave_tit = [], {}, {}
    for r in validos:
        d, t = r["doi"], norm_title(r["titulo"])
        g = chave_doi.get(d) if d else None
        if g is None and t:
            g = chave_tit.get(t)
        if g is None:
            g = len(grupos)
            grupos.append([])
        grupos[g].append(r)
        if d:
            chave_doi.setdefault(d, g)
        if t:
            chave_tit.setdefault(t, g)

    inc_dois, inc_tits = incluidos_r1()
    linhas = []
    for i, g in enumerate(grupos, 1):
        melhor = max(g, key=lambda r: (bool(r["doi"]), len(r["resumo"] or "")))
        doi = next((r["doi"] for r in g if r["doi"]), "")
        bases = sorted({r["base"] for r in g})
        buscas = sorted({f'{r["base"]}:{r["busca"]}' for r in g})
        tit = norm_title(melhor["titulo"])
        linhas.append(dict(
            rid=f"R{i:04d}", titulo=melhor["titulo"], ano=melhor["ano"] or "", doi=doi,
            venue=melhor["venue"], bases=";".join(bases), buscas=";".join(buscas),
            rodada1="sim" if any(r["rodada"] == 1 for r in g) else "nao",
            incluido_r1="sim" if (doi and doi in inc_dois) or tit in inc_tits else "nao",
            resumo=melhor["resumo"],
        ))

    with open("registros.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
        w.writeheader()
        w.writerows(linhas)

    novos = [l for l in linhas if l["rodada1"] == "nao"]
    sem_resumo = sum(1 for l in novos if not l["resumo"].strip())
    inc_achados = sum(1 for l in linhas if l["incluido_r1"] == "sim")
    so_por_base = Counter(l["bases"] for l in novos if ";" not in l["bases"])

    out = [
        "# Contagens da junção (gerado por merge.py)", "",
        "## Registros lidos por base", "",
        "| Base | Registros |", "|---|---|",
        *[f"| {b} | {n} |" for b, n in sorted(por_base.items())],
        f"| **Total** | **{len(brutos)}** |", "",
        f"- Removidos por ano fora de {ANO_MIN}–{ANO_MAX} (filtro aplicado após exportação): {len(fora_do_ano)}",
        f"- Duplicatas removidas (DOI ou título normalizado): {len(validos) - len(linhas)}",
        f"- **Registros únicos: {len(linhas)}**",
        f"- Já vistos na rodada 1 (OpenAlex/arXiv/S2, top-40 triados): {len(linhas) - len(novos)}",
        f"- **Novos para triagem (só apareceram nas bases da rodada 2): {len(novos)}** (sem resumo: {sem_resumo})",
        f"- Incluídos da rodada 1 (.bib) reencontrados por alguma busca: {inc_achados}", "",
        "## Novos que aparecem em uma única base", "",
        "| Base | Novos exclusivos |", "|---|---|",
        *[f"| {b} | {n} |" for b, n in sorted(so_por_base.items())], "",
    ]
    open("contagens.md", "w").write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
