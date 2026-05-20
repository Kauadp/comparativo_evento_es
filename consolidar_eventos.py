"""
consolidar_eventos.py
---------------------
Consolida os CSVs de eventos (maio_25, maio_26, outubro_25, ...) num único
DataFrame padronizado, pronto para análise de desempenho.

Uso:
    python consolidar_eventos.py                  # lê todos os CSVs da pasta atual
    python consolidar_eventos.py pasta/dos/csvs   # lê de uma pasta específica
    python consolidar_eventos.py a.csv b.csv      # lê arquivos individuais
"""

import os
import sys
import unicodedata
import io
import pandas as pd
import numpy as np


# ─── Mapeamento de sinônimos de colunas ────────────────────────────────────────
MAPA_COLUNAS = {
    "area_m2": "area_m2", "area": "area_m2",
    "expositor/_n.fantasia": "expositor", "expositor": "expositor",
    "receita_realizada": "receita_realizada", "receita_prevista": "receita_prevista",
    "categoria": "categoria", "cidade": "cidade",
    "regiao_sebrae": "cidade", "regiao": "cidade",
    "target_realizado": "target_realizado",
    "pre_venda": "target_realizado_alt",
    "target_previsto": "target_previsto",
    "pct_comissao": "pct_comissao", "percentual_comissao": "pct_comissao",
    "recorrente": "recorrente", "fez_onboarding?": "onboarding",
    "obs_do_pagamento": "obs_pagamento",
    "contrato_assinado?": "contrato", "contrato_assinado": "contrato",
    "contrato_link": "contrato_link",
    "status": "status", "vendido": "status",
    "vendedor": "vendedor", "stand": "stand",
}

SEGMENTOS = [
    (r"calcado|calcados",                                           "Calçados"),
    (r"fitness|praia|esport|bicicleta",                            "Esporte e Lazer"),
    (r"acessorio|joia|joias|otica|oculos",                         "Acessórios e Joias"),
    (r"cama|mesa|banho|sofa|tapete|moveis|movel|colchao|decoracao|utilidad|utensilio",
                                                                    "Casa e Decoração"),
    (r"perfume|cosmetico|maquiagem|suplemento|tattoo",             "Beleza e Saúde"),
    (r"moda|multimarca|pijama|puericultura|sexy|contry|camisaria|streetwear",
                                                                    "Moda e Vestuário"),
]

CORRECOES_CIDADE = {
    "BH": "BELO HORIZONTE",
    "NOVA FRIBURGO RJ": "NOVA FRIBURGO",
    "VILA CAPIXABA": "CARIACICA",
}


# ─── Funções auxiliares ────────────────────────────────────────────────────────

def _norm_col(col: str) -> str:
    col = str(col).strip().lower().replace(" ", "_").replace("%", "pct").replace("²", "2")
    return unicodedata.normalize("NFKD", col).encode("ASCII", "ignore").decode("utf-8")


def _limpar_moeda(s: pd.Series) -> pd.Series:
    return pd.to_numeric(
        s.fillna("").astype(str)
         .str.replace(r"R\$", "", regex=True)
         .str.replace(r"\.(?=\d{3})", "", regex=True)
         .str.replace(",", ".", regex=False)
         .str.strip(),
        errors="coerce",
    )


def _norm_texto(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.upper().str.strip().apply(
        lambda x: unicodedata.normalize("NFD", x).encode("ASCII", "ignore").decode("utf-8")
    )


def _ler_csv(arquivo: str) -> pd.DataFrame:
    """
    Lê o CSV corrigindo o caso onde os dados têm uma coluna a mais que o header.

    Por que isso acontece: alguns CSVs têm uma coluna extra sem nome no final
    (ex: link de contrato no outubro_25). Quando isso ocorre, o pandas usa a
    primeira coluna como índice e desloca todas as outras — corrompendo os dados.

    Solução: detectar o descompasso e adicionar o nome da coluna faltante no
    final do header antes de parsear.
    """
    with open(arquivo, encoding="utf-8-sig") as f:
        header_line = f.readline()
        resto = f.read()

    cols_header = header_line.strip().split(";")
    primeira_linha = resto.split("\n")[0]
    cols_dados = primeira_linha.strip().split(";")

    if len(cols_dados) == len(cols_header) + 1:
        # Coluna extra sem nome no final → link do contrato
        header_line = header_line.rstrip("\n") + ";CONTRATO LINK\n"

    return pd.read_csv(io.StringIO(header_line + resto), sep=";", decimal=',', dtype=str)


# ─── Função principal ──────────────────────────────────────────────────────────

def processar_csv(arquivo: str) -> pd.DataFrame:
    nome = os.path.basename(arquivo)
    print(f"⏳ Processando {nome}...")

    df = _ler_csv(arquivo)

    # 1. Remover colunas lixo (Unnamed, espaço em branco, \xa0)
    cols_validas = [
        c for c in df.columns
        if not str(c).startswith("Unnamed")
        and str(c).strip() not in ("", "\xa0")
    ]
    df = df[cols_validas]
    df.dropna(how="all", inplace=True)

    # 2. Normalizar nomes de colunas
    df.columns = [_norm_col(c) for c in df.columns]

    # 3. Renomear via mapa (sem criar duplicatas)
    novo_nome, destinos_usados = {}, set()
    for col in df.columns:
        if col in MAPA_COLUNAS:
            destino = MAPA_COLUNAS[col]
            if destino not in destinos_usados:
                novo_nome[col] = destino
                destinos_usados.add(destino)
    df = df.rename(columns=novo_nome)

    # 4. Resolver target_realizado (pode vir como pre_venda no maio_26)
    if "target_realizado" not in df.columns and "target_realizado_alt" in df.columns:
        df = df.rename(columns={"target_realizado_alt": "target_realizado"})

    # 5. Unificar contrato + contrato_link (maio_26 e outubro_25)
    if "contrato" in df.columns and "contrato_link" in df.columns:
        link = df["contrato_link"].fillna("").str.strip()
        df.loc[link.str.len() > 0, "contrato"] = link[link.str.len() > 0]
        df.drop(columns=["contrato_link"], inplace=True)

    # 6. Ignorar coluna onboarding quando recorrente já existe
    if "onboarding" in df.columns:
        df.drop(columns=["onboarding"], inplace=True)

    # 7. Garantir colunas obrigatórias
    for col in ["stand", "area_m2", "expositor", "receita_realizada", "receita_prevista",
                "cidade", "target_realizado", "pct_comissao", "recorrente",
                "obs_pagamento", "contrato", "vendedor", "categoria", "status"]:
        if col not in df.columns:
            df[col] = np.nan

    # 8. Converter tipos numéricos
    df["area_m2"] = pd.to_numeric(df["area_m2"], errors="coerce")
    df["receita_realizada"] = _limpar_moeda(df["receita_realizada"])
    df["receita_prevista"] = _limpar_moeda(df["receita_prevista"])
    df["pct_comissao"] = pd.to_numeric(
        df["pct_comissao"].fillna("").astype(str)
            .str.replace(",", ".").str.replace("%", "").str.strip(),
        errors="coerce",
    ).fillna(0)

    # 9. Classificar segmento
    cat = _norm_texto(df["categoria"]).str.lower()
    df["segmento"] = "Outros"
    for padrao, label in SEGMENTOS:
        df.loc[cat.str.contains(padrao, na=False), "segmento"] = label

    # 10. Padronizar cidade
    df["cidade"] = _norm_texto(df["cidade"]).replace("", "NÃO INFORMADA")
    df["cidade"] = df["cidade"].replace(CORRECOES_CIDADE)

    # 11. Padronizar vendedor
    df["vendedor"] = df["vendedor"].fillna("").astype(str).str.upper()
    df.loc[df["vendedor"].isin(["SIM", "NAO", "NÃO", ""]), "vendedor"] = "NÃO INFORMADO"

    # 12. Padronizar recorrente
    df["recorrente"] = df["recorrente"].fillna("").astype(str).str.upper().str.strip()

    # 13. Flags de pagamento
    obs = df["obs_pagamento"].fillna("").astype(str).str.lower()
    df["pgto_a_vista"]    = obs.str.contains(r"à vista|a vista|desconto|pix", regex=True)
    df["pgto_parcelado"]  = obs.str.contains(r"\d+x|parcela|parcelado|entrada|boleto|cartao|cart", regex=True)
    df["possui_comissao"] = df["pct_comissao"] > 0

    # 14. Marcar contrato como ASSINADO para todos (planilha já vem filtrada na origem)
    df["contrato"] = "ASSINADO"

    # 15. Nome do evento
    df["evento"] = nome.rsplit(".", 1)[0]

    # 16. Selecionar e ordenar colunas finais
    colunas_finais = [
        "evento", "stand", "area_m2", "expositor",
        "receita_realizada", "receita_prevista",
        "cidade", "segmento", "target_realizado",
        "pct_comissao", "possui_comissao", "recorrente", "vendedor",
        "pgto_a_vista", "pgto_parcelado", "obs_pagamento", "contrato",
    ]
    df = df[[c for c in colunas_finais if c in df.columns]].copy()

    print(f"   ✅ {len(df)} contratos assinados\n")
    return df


def consolidar(origem) -> pd.DataFrame:
    """
    Aceita:
      - str com caminho de pasta (lê todos os .csv da pasta)
      - lista de caminhos de arquivo
    """
    if isinstance(origem, str) and os.path.isdir(origem):
        arquivos = sorted(
            os.path.join(origem, f)
            for f in os.listdir(origem)
            if f.lower().endswith(".csv")
        )
    elif isinstance(origem, (list, tuple)):
        arquivos = list(origem)
    else:
        raise ValueError("Passe uma pasta ou lista de arquivos CSV.")

    print(f"📂 {len(arquivos)} arquivo(s) encontrado(s).\n")
    dfs = []
    for arq in arquivos:
        try:
            dfs.append(processar_csv(arq))
        except Exception as e:
            print(f"   ❌ Erro em {os.path.basename(arq)}: {e}\n")

    if not dfs:
        print("❌ Nenhum arquivo processado com sucesso.")
        return pd.DataFrame()

    consolidado = pd.concat(dfs, ignore_index=True)
    print(f"🚀 Consolidação concluída! {len(consolidado)} linhas no total.")
    return consolidado


# ─── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    args = sys.argv[1:]

    if not args:
        origem = "."
    elif len(args) == 1 and os.path.isdir(args[0]):
        origem = args[0]
    else:
        origem = args

    df = consolidar(origem)

    if not df.empty:
        saida = "eventos_consolidado.csv"
        df.to_csv(saida, index=False, sep=";")
        print(f"\n💾 Salvo em: {saida}")

        print("\n📊 Receita por evento:")
        print(df.groupby("evento")["receita_realizada"].sum()
              .apply(lambda x: f"R$ {x:,.2f}").to_string())

        print("\n📊 Segmentos:")
        print(df["segmento"].value_counts().to_string())