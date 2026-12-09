"""Critério E10 (corte temporal) sobre os registros incluir/incerto (#43).

Regra (decisão do autor, 2026-12-09):
- Registros publicados antes de 2021 são excluídos (E10).
- Exceção: o registro anterior a 2021 é mantido se for citado por MAIS DE DOIS
  (>= 3) artigos do próprio corpus publicados de 2021 em diante E tiver
  significância para o TCC (juízo registrado em e10-citacoes.csv).

Corpus citante: registros incluir/incerto da triagem (ano >= 2021) mais os
incluídos da rodada 1 (ano >= 2021). As listas de referências vêm do Crossref
(DOIs de editoras; registros sem DOI são resolvidos por busca de título) e do
Semantic Scholar (preprints arXiv e o que o Crossref não tiver). Uma referência
casa com um registro antigo pelo DOI ou pelo título normalizado.

Uso: python e10.py <dir-cache>
"""
import csv
import hashlib
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))
from merge import campo_bib, norm_doi, norm_title  # noqa: E402

CORTE = 2021

# Juízo de significância para o TCC, só para quem passa no limiar de citação.
# (nível, justificativa). "baixa" => excluído por E10 mesmo passando no limiar.
SIGNIFICANCIA = {
    "hendrycks2019imagenetc": ("alta", "benchmark de corrupções (inclui JPEG) usado para comparar arquiteturas; QP4/QP5"),
    "athalye2018obfuscated": ("alta", "ataques adaptativos (BPDA) que derrubam defesas por JPEG; QP3"),
    "carlini2018audio": ("alta", "ataque alvo a ASR, base da fase de áudio; QP1"),
    "athalye2018synthesizing": ("alta", "EOT, ataque robusto a transformações como compressão; QP3"),
    "dodge2016quality": ("alta", "efeito da qualidade (inclui JPEG) em DNNs, precursor direto do LIMLA; QP5"),
    "dziugaite2016jpg": ("alta", "JPEG contra exemplos adversariais, origem da linha; QP3"),
    "guo2018countering": ("alta", "transformações de entrada (inclui JPEG) como defesa; QP3"),
    "R0709": ("media", "paradigma video coding for machines, contexto para a fase de vídeo; QP2"),
    "das2017keeping": ("alta", "JPEG como defesa e vacinação; QP3"),
    "shin2017jpegresistant": ("alta", "ataque que sobrevive ao JPEG; QP3"),
    "jia2019comdefend": ("media", "compressão aprendida como defesa; QP3"),
    "R0957": ("alta", "JPEG e JPEG 2000 em CNNs, comparação de codecs; QP5"),
    "das2018shield": ("alta", "JPEG estocástico como defesa; QP3"),
    "tramer2020adaptive": ("alta", "metodologia de avaliação de defesas com ataques adaptativos; QP3"),
    "R1713": ("alta", "treino com JPEG e descasamento treino/teste; QP5"),
    "R1714": ("baixa", "propõe codec orientado à tarefa; o TCC usa codecs padronizados"),
    "R1769": ("media", "treino com vários níveis de degradação; QP5"),
    "aydemir2018jpeg2000": ("alta", "JPEG e JPEG 2000 contra ataques adversariais; QP3"),
    "liu2019featuredistillation": ("alta", "JPEG adaptado a DNN como defesa; QP3"),
}
MIN_CITANTES = 3  # "mais de dois"
DUPLICADOS_R1 = []  # rids da triagem que já eram incluídos da rodada 1

# Exceções decididas pelo autor fora do limiar de citação: id -> justificativa.
EXCECOES_AUTOR = {
    "andronic2020mp3": "exceção do autor (2026-12-09): 2 citações no corpus (contagem é piso), "
                       "MP3 contra ruído adversarial em ASR, central para a fase de áudio; QP1/QP5",
}
UA = {"User-Agent": "prisma-review-script"}


class Http:
    def __init__(self, cache_dir):
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)

    def json(self, url, corpo=None, espera=0.1, tentativas=6):
        chave = re.sub(r"[^A-Za-z0-9]", "_", url + (json.dumps(corpo) if corpo else ""))
        arq = self.cache / (chave[:150] + hashlib.md5(chave.encode()).hexdigest()[:10] + ".json")
        if arq.exists():
            return json.loads(arq.read_text())
        dados = None
        for t in range(tentativas):
            try:
                req = urllib.request.Request(
                    url, data=json.dumps(corpo).encode() if corpo else None,
                    headers={**UA, "Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    dados = json.load(r)
                break
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    dados = {}
                    break
                time.sleep(min(60, 3 * 2 ** t))
            except Exception:
                time.sleep(min(60, 3 * 2 ** t))
        if dados is None:
            return None
        arq.write_text(json.dumps(dados))
        time.sleep(espera)
        return dados


def crossref_refs(http, doi):
    m = (http.json("https://api.crossref.org/works/" + urllib.parse.quote(doi)) or {}).get("message")
    if not m:
        return None
    return [(norm_doi(r.get("DOI", "")), r.get("article-title") or r.get("unstructured") or "")
            for r in m.get("reference", [])]


def crossref_doi_por_titulo(http, titulo):
    q = urllib.parse.urlencode({"query.bibliographic": titulo, "rows": 3})
    res = http.json("https://api.crossref.org/works?" + q) or {}
    for it in res.get("message", {}).get("items", []):
        if norm_title((it.get("title") or [""])[0]) == norm_title(titulo):
            return norm_doi(it.get("DOI", ""))
    return ""


def s2_batch(http, ids):
    """ids no formato do S2 (DOI:..., ARXIV:...). Devolve {id: [(doi, titulo)] ou None}."""
    out = {}
    campos = "title,references.title,references.externalIds"
    for i in range(0, len(ids), 100):
        lote = ids[i:i + 100]
        res = http.json(f"https://api.semanticscholar.org/graph/v1/paper/batch?fields={campos}",
                        {"ids": lote}, espera=3, tentativas=8)
        for pid, p in zip(lote, res or [None] * len(lote)):
            if p and p.get("references") is not None:
                out[pid] = [(norm_doi((r.get("externalIds") or {}).get("DOI") or ""), r.get("title") or "")
                            for r in p["references"]]
    return out


def corpus():
    regs = []
    triagem = []
    for r in csv.DictReader(open(AQUI / "decisoes.csv")):
        if r["decisao"] != "excluir":
            triagem.append(dict(id=r["rid"], titulo=r["titulo"], ano=int(r["ano"] or 0),
                                doi=norm_doi(r["doi"]), origem=f"triagem:{r['decisao']}"))
    texto = open(AQUI.parent.parent / "revisao-estruturada.bib").read()
    for entry in re.split(r"\n(?=@\w+\{)", texto):
        if not entry.strip().startswith("@") or re.search(r"CONTEXTO|EXCLU", campo_bib(entry, "note"), re.I):
            continue
        chave = re.match(r"@\w+\{([^,]+),", entry.strip()).group(1)
        titulo = campo_bib(entry, "title").replace("{", "").replace("}", "")
        ano = re.search(r"\d{4}", campo_bib(entry, "year") or "")
        eprint = campo_bib(entry, "eprint")
        doi = norm_doi(campo_bib(entry, "doi")) or (f"10.48550/arxiv.{eprint}" if eprint else "")
        regs.append(dict(id=chave, titulo=titulo, ano=int(ano.group()) if ano else 0,
                         doi=doi, origem="rodada1:incluido"))
    # Registros da triagem que já são incluídos da rodada 1 ficam só com a chave da rodada 1.
    dois_r1 = {r["doi"] for r in regs if r["doi"]}
    tits_r1 = {norm_title(r["titulo"]) for r in regs}
    dup = [t for t in triagem if (t["doi"] and t["doi"] in dois_r1) or norm_title(t["titulo"]) in tits_r1]
    DUPLICADOS_R1.extend(t["id"] for t in dup)
    return [t for t in triagem if t not in dup] + regs


def casa(ref, velho):
    doi, tit = ref
    if doi and doi in velho["dois"]:
        return True
    t = norm_title(tit)
    return len(t) >= 20 and (t == velho["nt"] or (len(velho["nt"]) >= 30 and velho["nt"][:45] in re.sub(r"[^a-z0-9]", "", tit.lower())))


def main(cache_dir):
    http = Http(cache_dir)
    regs = corpus()
    novos = [r for r in regs if r["ano"] >= CORTE]
    velhos = [r for r in regs if r["ano"] < CORTE]

    for r in novos:
        if not r["doi"]:
            r["doi"] = crossref_doi_por_titulo(http, r["titulo"])
        r["refs"] = None
        if r["doi"] and "arxiv" not in r["doi"]:
            r["refs"] = crossref_refs(http, r["doi"]) or None
    faltam = [r for r in novos if not r["refs"]]
    s2ids = {}
    for r in faltam:
        if r["doi"].startswith("10.48550/arxiv."):
            s2ids[r["id"]] = "ARXIV:" + r["doi"].split("arxiv.", 1)[1]
        elif r["doi"]:
            s2ids[r["id"]] = "DOI:" + r["doi"]
    s2 = s2_batch(http, sorted(set(s2ids.values())))
    for r in faltam:
        r["refs"] = s2.get(s2ids.get(r["id"], ""))
        r["fonte"] = "s2" if r["refs"] else "nenhuma"
    for r in novos:
        r.setdefault("fonte", "crossref")

    for v in velhos:
        v["nt"] = norm_title(v["titulo"])
        v["dois"] = {v["doi"]} - {""}
    linhas = []
    for v in velhos:
        citantes = sorted(n["id"] for n in novos if n["refs"] and any(casa(ref, v) for ref in n["refs"]))
        linhas.append(dict(id=v["id"], origem=v["origem"], ano=v["ano"], titulo=v["titulo"],
                           citado_por_corpus=len(citantes),
                           passa_citacao="sim" if len(citantes) >= MIN_CITANTES else "nao",
                           significancia="", justificativa="", decisao_e10="",
                           citantes=";".join(citantes)))
        l = linhas[-1]
        if l["passa_citacao"] == "sim":
            l["significancia"], l["justificativa"] = SIGNIFICANCIA[v["id"]]
        if v["id"] in EXCECOES_AUTOR:
            l["significancia"], l["justificativa"] = "alta", EXCECOES_AUTOR[v["id"]]
            l["decisao_e10"] = "mantido"
        else:
            l["decisao_e10"] = "mantido" if l["passa_citacao"] == "sim" and l["significancia"] != "baixa" else "excluido"
    linhas.sort(key=lambda l: (-l["citado_por_corpus"], l["id"]))
    with open(AQUI / "e10-citacoes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)

    excl = {l["id"] for l in linhas if l["decisao_e10"] == "excluido"}
    with open(AQUI / "texto-completo.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "origem", "ano", "doi", "titulo"])
        for r in sorted(regs, key=lambda r: (r["origem"], r["id"])):
            if r["id"] not in excl:
                w.writerow([r["id"], r["origem"], r["ano"], r["doi"], r["titulo"]])
    resumo_e10(regs, linhas, novos)

    cob = {}
    for n in novos:
        cob[n["fonte"]] = cob.get(n["fonte"], 0) + 1
    print(f"citantes (>= {CORTE}): {len(novos)} | fonte das referências: {cob}")
    print(f"anteriores a {CORTE}: {len(velhos)} | passam no limiar (>= {MIN_CITANTES}): "
          f"{sum(l['passa_citacao'] == 'sim' for l in linhas)}")
    for l in linhas:
        print(l["citado_por_corpus"], l["id"], l["ano"], l["origem"], l["titulo"][:85])
    print("sem referências:", [n["id"] for n in novos if n["fonte"] == "nenhuma"])


def resumo_e10(regs, linhas, novos):
    from collections import Counter
    total = Counter(r["origem"] for r in regs)
    exc = Counter(l["origem"] for l in linhas if l["decisao_e10"] == "excluido")
    sem = sum(1 for n in novos if n.get("fonte") == "nenhuma")
    out = ["# Critério E10: corte temporal (2021)", "",
           "Regra: registros anteriores a 2021 são excluídos, salvo se citados por mais de dois (>= 3) "
           "artigos do corpus publicados de 2021 em diante **e** significativos para o TCC.", "",
           "| Origem | Antes do E10 | Excluídos por E10 | Seguem para texto completo |", "|---|---|---|---|"]
    for o in sorted(total):
        out.append(f"| {o} | {total[o]} | {exc[o]} | {total[o] - exc[o]} |")
    out.append(f"| **Total** | **{sum(total.values())}** | **{sum(exc.values())}** | "
               f"**{sum(total.values()) - sum(exc.values())}** |")
    out += ["", "## Anteriores a 2021 mantidos pela exceção", "",
            "| id | ano | citado por (corpus >= 2021) | significância | justificativa |", "|---|---|---|---|---|"]
    for l in linhas:
        if l["passa_citacao"] == "sim" or l["id"] in EXCECOES_AUTOR:
            out.append(f"| {l['id']} | {l['ano']} | {l['citado_por_corpus']} | {l['significancia']} | "
                       f"{l['justificativa']}{' — **excluído**' if l['decisao_e10'] == 'excluido' else ''} |")
    quase = [l for l in linhas if l["citado_por_corpus"] == MIN_CITANTES - 1 and l["id"] not in EXCECOES_AUTOR]
    out += ["", "## Limiar por pouco (2 citações, excluídos)", ""]
    out += [f"- {l['id']} ({l['ano']}): {l['titulo']}" for l in quase]
    out += ["", "## Procedimento e limitações", "",
            f"- Corpus citante: {len(novos)} registros de 2021 em diante (incluir/incerto da triagem + "
            "incluídos da rodada 1). Referências do Crossref; preprints e lacunas pelo Semantic Scholar.",
            f"- {sem} citantes ficaram sem lista de referências (sem DOI resolvido ou sem dados abertos), "
            "então a contagem é um piso: um registro com 2 citações pode ter 3.",
            f"- Registros da triagem que já eram incluídos da rodada 1 ({', '.join(DUPLICADOS_R1)}) "
            "contam uma vez só, pela chave da rodada 1.",
            "- O OpenAlex não foi usado porque a cota diária gratuita estava esgotada.",
            "- Os excluídos por E10 continuam citáveis no texto do TCC como fundamentação; o critério "
            "vale para o corpus da revisão sistemática.", ""]
    (AQUI / "e10-resumo.md").write_text("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1])
