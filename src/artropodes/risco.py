"""Etapa 4: risco e tratamento por classe, a partir de uma tabela de consulta.

O risco não é aprendido pelo modelo: vem de configs/risco.yaml, que resume o Guia de Animais
Peçonhentos do Brasil (Ministério da Saúde, 2024) e o Manual de diagnóstico e tratamento de
acidentes por animais peçonhentos (FUNASA, 2001), com as páginas de cada informação. A resposta
é exibida junto com a confiança da predição e o aviso de que o sistema não substitui avaliação
médica.

    python -m artropodes.risco tityus          # mostra a resposta para uma classe
    python -m artropodes.risco --tabela        # exporta resultados/risco/tabela_risco.csv
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import yaml

TABELA = Path("configs/risco.yaml")
NAO_IDENTIFICADO = "nao_identificado"
CAMPOS = ("importancia_saude", "risco", "primeiros_socorros", "tratamento", "fontes")


@lru_cache(maxsize=None)
def carregar(caminho: str | Path = TABELA) -> dict:
    return yaml.safe_load(Path(caminho).read_text(encoding="utf-8"))


def resposta(classe: str, confianca: float | None = None, tabela: dict | None = None) -> dict:
    """O que o sistema exibe para a classe prevista (ou "não identificado")."""
    t = tabela or carregar()
    base = {"classe": classe, "confianca": confianca, "aviso": t["aviso"],
            "primeiros_socorros_gerais": list(t["primeiros_socorros_gerais"])}
    if classe == NAO_IDENTIFICADO:
        return {**base, "nome": "Não identificado", "peconhento": None,
                **{c: None for c in CAMPOS if c not in ("primeiros_socorros", "fontes")},
                "primeiros_socorros": [], "fontes": ["guia, p. 163-164"]}
    c = t["classes"][classe]
    return {**base, "nome": c["nome"], "peconhento": c["peconhento"], **{k: c[k] for k in CAMPOS}}


def texto(r: dict) -> str:
    linhas = [r["nome"] + (f" (confiança {r['confianca']:.0%})" if r["confianca"] is not None else "")]
    if r["peconhento"] is not None:
        linhas.append("Peçonhento." if r["peconhento"] else "Não peçonhento.")
    for campo, titulo in (("importancia_saude", "Importância em saúde"), ("risco", "Risco"),
                          ("tratamento", "Tratamento no serviço de saúde")):
        if r[campo]:
            linhas.append(f"{titulo}: {r[campo]}")
    linhas.append("Primeiros socorros:")
    linhas += [f"  - {p}" for p in r["primeiros_socorros"] + r["primeiros_socorros_gerais"]]
    if r["fontes"]:
        linhas.append("Fontes: " + "; ".join(r["fontes"]))
    linhas.append(r["aviso"])
    return "\n".join(linhas)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("classe", nargs="?", default=NAO_IDENTIFICADO)
    p.add_argument("--tabela", action="store_true")
    args = p.parse_args(argv)
    if args.tabela:
        import pandas as pd

        t = carregar()
        df = pd.DataFrame([{"classe": k, "nome": v["nome"], "peconhento": v["peconhento"],
                            **{c: "; ".join(v[c]) if isinstance(v[c], list) else v[c] for c in CAMPOS}}
                           for k, v in t["classes"].items()])
        destino = Path("resultados/risco")
        destino.mkdir(parents=True, exist_ok=True)
        df.to_csv(destino / "tabela_risco.csv", index=False)
        print(df[["classe", "peconhento", "fontes"]].to_string(index=False))
        return
    print(texto(resposta(args.classe)))


if __name__ == "__main__":
    main()
