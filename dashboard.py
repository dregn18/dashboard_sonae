"""Dashboard de saúde ocupacional - Sonae.

Requer: streamlit, streamlit-option-menu, pandas, numpy, plotly, scipy, openpyxl.
Colocar os quatro ficheiros *_ALL.xlsx ao lado deste script (ou na pasta de execução).
A análise é exploratória e não estabelece causalidade.
"""

from __future__ import annotations

from pathlib import Path
import re
import unicodedata
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import kruskal, mannwhitneyu, spearmanr

warnings.filterwarnings("ignore", category=FutureWarning)

CORES = ["#2563EB", "#10B981", "#F59E0B", "#8B5CF6", "#E11D48", "#06B6D4", "#64748B"]
TEMA = "plotly_white"
ARQUIVOS = {
    "Alameda_ALL.xlsx": {"nome": "Antas", "recolhas": "Dados Recolhas", "rh": "Folha2"},
    "Gaia_ALL.xlsx": {"nome": "GaiaShopping", "recolhas": "Folha1", "rh": "Turnos"},
    "Norte_ALL.xlsx": {"nome": "NorteShopping", "recolhas": "Dados recolhas", "rh": "Turnos"},
    "valongo_All.xlsx": {"nome": "Valongo", "recolhas": "Recolhas", "rh": "Turnos"},
}

REGIOES = {
    "Pescoço - Dor": "Pescoço",
    "Ombro direito - Dor": "Ombro direito",
    "Ombro esquerdo - Dor": "Ombro esquerdo",
    "Cotovelo direito - Dor": "Cotovelo direito",
    "Cotovelo esquerdo - Dor": "Cotovelo esquerdo",
    "Punho/Mão direitos - Dor": "Punho/mão direita",
    "Punho/Mão esquerdos - Dor": "Punho/mão esquerda",
    "Região torácica - Dor": "Região torácica",
    "Região lombar - Dor": "Região lombar",
    "Ancas/Coxas - Dor": "Ancas/coxas",
    "Joelhos - Dor": "Joelhos",
    "Tornozelo/Pés - Dor": "Tornozelos/pés",
}

METRICAS = {
    "Força palmar média": "Forca_Palmar_Media",
    "Força dorsal (máximo de 3 testes)": "Forca_Dorsal_Max",
    "Força dorsal (média dos testes)": "Forca_Dorsal_Media",
    "Flexibilidade - Sit and Reach": "Flexibilidade",
    "Mobilidade articular - pontuação": "Mobilidade_Pontuacao",
    "Horas de sono": "Horas de Sono",
    "Carga de sintomas": "Carga de Dor",
    "IMC": "IMC_Calculado",
    "Gordura corporal (%)": "Gordura_Calculada",
    "Idade": "Idade",
    "MEDAS - pontuação": "MEDAS_Score",
    "IPAQ - MET-min/semana": "IPAQ_MET",
}

CATEGORIAS = {"Local": "Local", "Turno": "Turno", "Departamento": "Departamento", "Secção": "Seccao", "Sexo": "Sexo"}
MIN_GRUPO = 5


def normalizar_texto(v, omisso="Não indicado"):
    if pd.isna(v):
        return omisso
    s = re.sub(r"\s+", " ", str(v)).strip()
    return s if s.lower() not in {"", "nan", "none", "nat", "<na>", "-", "n/a"} else omisso


def chave_normalizada(v):
    """Normaliza texto para comparação, ignorando acentos e maiúsculas."""
    s = normalizar_texto(v).upper()
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c))


def numero(serie):
    return pd.to_numeric(serie.astype("string").str.replace(",", ".", regex=False), errors="coerce")


def id_limpo(s):
    return (s.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
            .replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "<NA>": pd.NA}))


def ler_aba(xls, nomes):
    nomes = [nomes] if isinstance(nomes, str) else nomes
    disponiveis = {str(s).strip().casefold(): s for s in xls.sheet_names}
    real = next((disponiveis[n.strip().casefold()] for n in nomes if n.strip().casefold() in disponiveis), None)
    if real is None:
        return pd.DataFrame()
    # Norte/MEDAS e Valongo/Recolhas têm cabeçalho na segunda linha.
    for linha in (0, 1):
        d = pd.read_excel(xls, sheet_name=real, header=linha)
        d.columns = [str(c).strip() for c in d.columns]
        by_lower = {c.casefold(): c for c in d.columns}
        idcol = next((by_lower.get(n.casefold()) for n in ["ID", "Código do Participante"] if n.casefold() in by_lower), None)
        if idcol is None and real.strip().casefold() == "turnos" and "Unnamed: 2" in d.columns:
            # Valongo: a terceira coluna é o ID de RH que corresponde às recolhas.
            idcol = "Unnamed: 2"
        if idcol is not None:
            d = d.rename(columns={idcol: "ID"})
            d["ID"] = id_limpo(d["ID"])
            d = d[d["ID"].notna()].drop_duplicates(subset="ID", keep="first")
            return d
    return pd.DataFrame()


def normalizar_recolhas(d):
    if d.empty:
        return d
    d = d.copy()
    # A sequência de 37 colunas está presente nos quatro ficheiros; em Valongo
    # os nomes dos testes repetem-se ('Teste 1', 'M', etc.), daí o uso posicional.
    if len(d.columns) >= 37 and "ID" in d.columns and d.columns[2] == "ID":
        c = list(d.columns)
        nomes = {
            5: "Gordura_Calculada", 8: "IMC_Calculado",
            12: "Dorsal_T1", 13: "Dorsal_T2", 14: "Dorsal_T3",
            15: "Palmar_D1", 16: "Palmar_D2", 17: "Palmar_D3", 18: "Forca_Dir",
            19: "Palmar_E1", 20: "Palmar_E2", 21: "Palmar_E3", 22: "Forca_Esq",
            23: "Flex_T1", 24: "Flex_T2", 25: "Flex_T3", 26: "Flexibilidade",
            36: "Mobilidade_Pontuacao",
        }
        ren = {c[idx]: val for idx, val in nomes.items() if idx < len(c)}
        d = d.rename(columns=ren)
    for col in ["Gordura_Calculada", "IMC_Calculado", "Dorsal_T1", "Dorsal_T2",
                "Dorsal_T3", "Forca_Dir", "Forca_Esq", "Palmar_D1", "Palmar_D2",
                "Palmar_D3", "Palmar_E1", "Palmar_E2", "Palmar_E3", "Flex_T1",
                "Flex_T2", "Flex_T3", "Flexibilidade", "Mobilidade_Pontuacao"]:
        if col in d:
            d[col] = numero(d[col])
    if "Mobilidade_Pontuacao" in d:
        d["Mobilidade_Pontuacao"] = d["Mobilidade_Pontuacao"].where(d["Mobilidade_Pontuacao"].between(0, 9))
    dorsal = [c for c in ["Dorsal_T1", "Dorsal_T2", "Dorsal_T3"] if c in d]
    if dorsal:
        t = d[dorsal].where(d[dorsal].ge(0))
        d["Forca_Dorsal_Max"] = t.max(axis=1)
        d["Forca_Dorsal_Media"] = t.mean(axis=1)
    for lado, cols in [("Forca_Dir", ["Palmar_D1", "Palmar_D2", "Palmar_D3"]),
                       ("Forca_Esq", ["Palmar_E1", "Palmar_E2", "Palmar_E3"])]:
        presentes = [x for x in cols if x in d]
        if presentes:
            media = d[presentes].where(d[presentes].gt(0)).mean(axis=1)
            d[lado] = d[lado].where(d[lado].gt(0)).fillna(media)
    if "Forca_Dir" in d and "Forca_Esq" in d:
        pares = d[["Forca_Dir", "Forca_Esq"]].where(lambda a: a.gt(0))
        d["Forca_Palmar_Media"] = pares.mean(axis=1).where(pares.notna().all(axis=1))
        base = pares.mean(axis=1).replace(0, np.nan)
        d["Assimetria_Forca"] = (100 * (pares["Forca_Dir"] - pares["Forca_Esq"]).abs() / base)
    flex = [c for c in ["Flex_T1", "Flex_T2", "Flex_T3"] if c in d]
    if flex:
        media = d[flex].where(d[flex].apply(lambda s: s.between(-50, 100))).mean(axis=1)
        d["Flexibilidade"] = d["Flexibilidade"].where(d["Flexibilidade"].between(-50, 100)).fillna(media)
    # Em Valongo há cabeçalhos repetidos como "D" nos testes acessórios.
    d = d.loc[:, ~d.columns.duplicated()].copy()
    return d


def normalizar_rh(d):
    if d.empty:
        return d
    d = d.copy()
    if "Idade do empregado" in d:
        d["Idade"] = numero(d["Idade do empregado"])
    elif "IDADE" in d:
        d["Idade"] = numero(d["IDADE"])
    elif "Idade" in d:
        d["Idade"] = numero(d["Idade"])
    if "Sexo" in d:
        d["Sexo"] = d["Sexo"].map(lambda v: normalizar_texto(v).lower())
        d["Sexo"] = d["Sexo"].replace({"m": "masculino", "f": "feminino", "não indicado": "Não indicado"})
    dep = d["Departamento"] if "Departamento" in d else pd.Series(pd.NA, index=d.index)
    d["Departamento"] = dep.map(lambda v: normalizar_texto(v).upper())
    d["Departamento"] = d["Departamento"].replace({"BAZAAR": "BAZAR", "ARMAZEM": "ARMAZÉM", "NAO ALIMENTAR": "NÃO ALIMENTAR"})

    s = d.get("Unidade organizacional")
    if s is None:
        s = d.get("UO NOVA")
    if s is None:
        s = pd.Series(pd.NA, index=d.index)

    def normalizar_seccao(v):
        s = normalizar_texto(v).upper()
        s = unicodedata.normalize("NFKD", s)
        s = "".join(c for c in s if not unicodedata.combining(c))

        # Unificar todas as designações relacionadas com cafetaria e cozinha
        if "CAFETARIA" in s or "COZINHA CNT" in s or "COZINHA CONTINENTE" in s:
            return "CAFETARIA E COZINHA CNT"

        # Unificar especialistas
        if s.startswith("ESPECIALISTAS"):
            return "ESPECIALISTAS"

        return s

    d["Seccao"] = s.map(normalizar_seccao)

    fontes = [c for c in ["Turnob", "Turno", "TURNO"] if c in d]
    t = pd.Series(pd.NA, index=d.index, dtype="object")
    for col in fontes:
        t = t.fillna(d[col])

    def turno(v):
        s = normalizar_texto(v).upper()
        s = unicodedata.normalize("NFKD", s)
        s = "".join(c for c in s if not unicodedata.combining(c))
        if s.startswith("MANHA"): return "Manhã"
        if s.startswith("TARDE"): return "Tarde"
        if s.startswith("NOITE"): return "Noite"
        if s.startswith("VARIADO") or s.startswith("ROTAT"): return "Variado"
        return "Não indicado"

    d["Turno"] = t.map(turno)
    return d


def normalizar_ipaq(d):
    if d.empty:
        return d
    rename = {"MET": "IPAQ_MET", "Classificacao": "IPAQ_Classificacao", "Classificação": "IPAQ_Classificacao"}
    d = d.rename(columns={k: v for k, v in rename.items() if k in d})
    if "IPAQ_MET" in d:
        d["IPAQ_MET"] = numero(d["IPAQ_MET"]).where(lambda x: x.ge(0))
    if "IPAQ_Classificacao" in d:
        classes = {"high": "Elevada", "moderate": "Moderada", "low": "Baixa",
                   "elevada": "Elevada", "moderada": "Moderada", "baixa": "Baixa"}
        d["IPAQ_Classificacao"] = d["IPAQ_Classificacao"].map(lambda v: classes.get(normalizar_texto(v).lower(), pd.NA))
    return d


def normalizar_medas(d):
    if d.empty:
        return d
    d = d.rename(columns={"Score": "MEDAS_Score", "Classificação": "MEDAS_Classificacao", "Classificacao": "MEDAS_Classificacao"})
    if "MEDAS_Score" in d:
        d["MEDAS_Score"] = numero(d["MEDAS_Score"]).where(lambda x: x.between(0, 14))
    if "MEDAS_Classificacao" in d:
        d["MEDAS_Classificacao"] = d["MEDAS_Classificacao"].map(
            lambda x: {"boa": "Boa", "moderada": "Moderada", "baixa": "Baixa"}.get(normalizar_texto(x).lower(), pd.NA))
    return d


def normalizar_sono(d):
    if d.empty:
        return d
    if "P4" in d:
        # P4 foi corrigido manualmente nos Excel. Não converter 730 -> 7:30.
        d["Horas de Sono"] = numero(d["P4"]).where(lambda x: x.between(2, 14))
    if "P6" in d:
        escala = {0: "Muito boa", 1: "Bastante boa", 2: "Bastante má", 3: "Muito má"}
        d["Qualidade_Sono"] = numero(d["P6"]).map(escala)
    return d


def normalizar_nordico(d):
    if d.empty:
        return d
    d = d.rename(columns=REGIOES)
    for col in REGIOES.values():
        if col in d:
            d[col] = numero(d[col]).where(lambda x: x.between(0, 10))
    return d


def carregar_dados(pasta=None):
    """Função testável sem executar a interface Streamlit."""
    pasta = Path(pasta) if pasta else Path(__file__).resolve().parent
    dfs, faltam, diagnostico = [], [], []
    for filename, cfg in ARQUIVOS.items():
        caminho = pasta / filename
        if not caminho.exists():
            outro = Path.cwd() / filename
            caminho = outro if outro.exists() else caminho
        if not caminho.exists():
            faltam.append(filename)
            continue
        try:
            with pd.ExcelFile(caminho) as xls:
                rh = normalizar_rh(ler_aba(xls, cfg["rh"]))
                rec = normalizar_recolhas(ler_aba(xls, cfg["recolhas"]))
                ipaq = normalizar_ipaq(ler_aba(xls, ["IPAQ"]))
                medas = normalizar_medas(ler_aba(xls, ["MEDAS"]))
                sono = normalizar_sono(ler_aba(xls, ["Sono"]))
                nordico = normalizar_nordico(ler_aba(xls, ["Nordico", "Nórdico"]))
            if rec.empty:
                diagnostico.append(f"{cfg['nome']}: recolhas não encontradas")
                continue
            # Manter também respostas de questionários/RH sem uma recolha física correspondente.
            merged = rec
            for tbl in [rh, ipaq, medas, sono, nordico]:
                if tbl.empty:
                    continue
                novos = [c for c in tbl.columns if c != "ID" and c not in merged.columns]
                if novos:
                    merged = merged.merge(tbl[["ID"] + novos], on="ID", how="outer", validate="one_to_one")
            merged["Local"] = cfg["nome"]
            dfs.append(merged)
        except Exception as exc:
            diagnostico.append(f"{cfg['nome']}: {type(exc).__name__}: {exc}")
    if not dfs:
        return pd.DataFrame(), faltam, diagnostico
    final = pd.concat(dfs, ignore_index=True, sort=False)
    final = final.drop_duplicates(subset=["Local", "ID"], keep="first")
    for c in ["Turno", "Departamento", "Seccao", "Sexo"]:
        if c not in final:
            final[c] = "Não indicado"
        else:
            final[c] = final[c].fillna("Não indicado").astype(str).replace({"<NA>": "Não indicado"})
    cols = [c for c in REGIOES.values() if c in final]
    final["Carga de Dor"] = final[cols].sum(axis=1, min_count=1) if cols else np.nan
    final["N_Regioes_Dor"] = final[cols].gt(0).sum(axis=1).where(final[cols].notna().any(axis=1)) if cols else np.nan
    return final, faltam, diagnostico


def dados_metricos(d, col):
    if col not in d:
        return pd.DataFrame()
    x = d.copy()
    x[col] = pd.to_numeric(x[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return x.dropna(subset=[col])


def estilo(fig, altura=390, legenda=True):
    fig.update_layout(
        template=TEMA, height=altura, font=dict(family="Arial, sans-serif", color="#24324A", size=13),
        margin=dict(l=22, r=22, t=36, b=42),
        paper_bgcolor="white", plot_bgcolor="white",
        legend=dict(orientation="h", y=-0.25, x=0, title_text="") if legenda else dict(visible=False),
        hoverlabel=dict(bgcolor="white", font_size=12),
    )
    fig.update_xaxes(showgrid=False, linecolor="#E2E8F0")
    fig.update_yaxes(gridcolor="#EEF2F7", zerolinecolor="#E2E8F0")
    return fig


def plotar(fig, altura=390, legenda=True):
    import streamlit as st
    st.plotly_chart(estilo(fig, altura=altura, legenda=legenda), use_container_width=True)


def indicadores(d, campos):
    import streamlit as st
    cols = st.columns(len(campos))
    for elem, (rotulo, campo, formato) in zip(cols, campos):
        x = pd.to_numeric(d.get(campo, pd.Series(dtype=float)), errors="coerce").dropna()
        elem.metric(rotulo, formato(x) if len(x) else "-", help=f"Respostas válidas: {len(x)}")


def resumo_por_grupo(df, col, grupo, minimo=MIN_GRUPO):
    if col not in df or grupo not in df:
        return pd.DataFrame(), pd.DataFrame()
    d = dados_metricos(df, col)
    d = d[d[grupo].notna() & d[grupo].ne("Não indicado")].copy()
    if d.empty:
        return pd.DataFrame(), pd.DataFrame()
    r = (d.groupby(grupo, observed=True)[col]
         .agg(n="size", Media="mean", Mediana="median", P25=lambda x: x.quantile(.25), P75=lambda x: x.quantile(.75))
         .reset_index())
    r = r[r["n"] >= minimo].sort_values("Mediana", ascending=False)
    d = d[d[grupo].isin(r[grupo])]
    return r, d


def painel_comparacao(df, opcoes, key, titulo="Comparação entre grupos", grupo_inicial="Departamento"):
    import streamlit as st
    st.subheader(titulo)
    opt = {n: c for n, c in opcoes.items() if c in df and df[c].notna().sum() >= 2}
    if not opt:
        st.info("Ainda não existem medições válidas para esta comparação.")
        return
    col1, col2 = st.columns([1.1, 1])
    nome = col1.selectbox("Indicador", list(opt), key=f"{key}_m")
    grupos = [g for g in ["Departamento", "Secção", "Turno", "Local", "Sexo"] if CATEGORIAS[g] in df]
    ini = grupos.index(grupo_inicial) if grupo_inicial in grupos else 0
    por = col2.selectbox("Comparar por", grupos, index=ini, key=f"{key}_g")
    agrup = CATEGORIAS[por]
    metrica = opt[nome]
    r, d = resumo_por_grupo(df, metrica, agrup)
    if r.empty:
        st.info(f"Sem grupos de {por.lower()} com pelo menos {MIN_GRUPO} medições válidas. Experimente outro filtro.")
        return
    if len(r) <= 8:
        fig = px.box(d, x=agrup, y=metrica, color=agrup, points="outliers",
                     color_discrete_sequence=CORES,
                     labels={agrup: por, metrica: nome})
        plotar(fig, altura=405, legenda=False)
    else:
        fig = px.bar(r.sort_values("Mediana"), x="Mediana", y=agrup, orientation="h",
                     color="Mediana", color_continuous_scale=["#BFDBFE", "#2563EB"],
                     text="Mediana", hover_data={"n": True, "Media": ":.2f", "P25": ":.2f", "P75": ":.2f"},
                     labels={agrup: por, "Mediana": f"Mediana - {nome}"})
        fig.update_traces(texttemplate="%{text:.1f}", textposition="outside")
        fig.update_layout(coloraxis_showscale=False)
        plotar(fig, altura=max(420, 26 * len(r) + 110), legenda=False)
    with st.expander("Ver tabela estatística e número de participantes"):
        st.dataframe(r.rename(columns={agrup: por}).round(2), hide_index=True, use_container_width=True)
        if len(r) >= 2:
            arrays = [d.loc[d[agrup] == g, metrica].values for g in r[agrup]]
            try:
                if len(arrays) == 2:
                    est, p = mannwhitneyu(*arrays, alternative="two-sided")
                    teste = "Mann–Whitney U"
                else:
                    est, p = kruskal(*arrays)
                    teste = "Kruskal–Wallis"
                st.caption(f"Teste exploratório {teste}: estatística = {est:.2f}; p = {p:.3g}. Não ajustado para fatores de confundimento nem para múltiplos testes.")
            except ValueError:
                st.caption("Não foi possível calcular o teste com os valores disponíveis.")


def barras_distribuicao(df, col, nome, ordem=None):
    import streamlit as st
    if col not in df:
        st.info(f"Sem dados disponíveis de {nome}.")
        return
    s = df[col].dropna()
    if s.empty:
        st.info(f"Sem respostas válidas de {nome}.")
        return
    counts = s.value_counts().rename_axis("Categoria").reset_index(name="n")
    counts["Percentagem"] = 100 * counts["n"] / counts["n"].sum()
    if ordem:
        counts["ordem"] = counts["Categoria"].map({v: i for i, v in enumerate(ordem)})
        counts = counts.sort_values("ordem")
    fig = px.pie(counts, names="Categoria", values="n", hole=.62, color="Categoria",
                 color_discrete_sequence=CORES)
    fig.update_traces(textposition="outside", textinfo="label+percent",
                      hovertemplate="%{label}: %{value} participantes (%{percent})<extra></extra>")
    fig.add_annotation(text=f"<b>{len(s)}</b><br>respostas", x=.5, y=.5, showarrow=False,
                       font=dict(size=18, color="#1E293B"))
    plotar(fig, altura=370, legenda=False)


def barras_categorias(df, indicador, tipo, key, ordem=None, grupo_inicial="Departamento"):
    import streamlit as st
    st.subheader(f"{tipo} por estrutura organizacional")
    if indicador not in df:
        st.info("Classificação indisponível.")
        return
    opts = [v for v in ["Departamento", "Secção", "Turno", "Local"] if CATEGORIAS[v] in df]
    ini = opts.index(grupo_inicial) if grupo_inicial in opts else 0
    por = st.selectbox("Comparar por", opts, index=ini, key=key)
    gp = CATEGORIAS[por]
    aux = df[[gp, indicador]].dropna()
    aux = aux[aux[gp].ne("Não indicado")]
    quant = aux.groupby(gp).size()
    aux = aux[aux[gp].isin(quant[quant >= MIN_GRUPO].index)]
    if aux.empty:
        st.info("Não existem grupos com amostra suficiente.")
        return
    r = aux.groupby([gp, indicador], observed=True).size().reset_index(name="n")
    r["Total"] = r.groupby(gp)["n"].transform("sum")
    r["Percentagem"] = 100 * r["n"] / r["Total"]
    if ordem:
        r[indicador] = pd.Categorical(r[indicador], categories=ordem, ordered=True)
        r = r.sort_values(indicador)
    fig = px.bar(r, x=gp, y="Percentagem", color=indicador, barmode="stack",
                 hover_data={"n": True, "Total": True, "Percentagem": ":.1f"},
                 color_discrete_sequence=CORES,
                 labels={gp: por, "Percentagem": "Distribuição (%)", indicador: tipo})
    fig.update_yaxes(range=[0, 103])
    plotar(fig, altura=420, legenda=True)


def dispersao(df, x, y, cor="Local", titulo=None):
    import streamlit as st
    if x not in df or y not in df:
        st.info("Variáveis indisponíveis.")
        return
    d = df.dropna(subset=[x, y]).copy()
    if len(d) < 3:
        st.info("Dados emparelhados insuficientes.")
        return
    d[x], d[y] = numero(d[x]), numero(d[y])
    d = d.dropna(subset=[x, y])
    # Linha de tendência foi removida do px.scatter para evitar o erro do statsmodels
    fig = px.scatter(d, x=x, y=y, color=cor if cor in d else None,
                     opacity=.75, color_discrete_sequence=CORES,
                     title=titulo, hover_data=["Local"] if "Local" in d and cor != "Local" else None)
    fig.update_traces(marker=dict(size=8, line=dict(width=.5, color="white")))
    plotar(fig, altura=385, legenda=bool(cor in d))


def associacao(df, x, y, titulo, cor="Local"):
    import streamlit as st
    st.subheader(titulo)
    if x not in df or y not in df:
        st.info("Indicadores indisponíveis.")
        return
    d = df[[x, y] + ([cor] if cor in df and cor not in [x, y] else [])].copy()
    d[x], d[y] = numero(d[x]), numero(d[y])
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=[x, y])
    if len(d) < 10 or d[x].nunique() < 3 or d[y].nunique() < 3:
        st.info("São necessárias pelo menos 10 observações emparelhadas com variação nos indicadores.")
        return
    rho, p = spearmanr(d[x], d[y])
    c1, c2, c3 = st.columns(3)
    c1.metric("Observações (n)", len(d))
    c2.metric("Spearman (ρ)", f"{rho:+.2f}")
    c3.metric("Valor-p", f"{p:.3g}")
    fig = px.scatter(d, x=x, y=y, color=cor if cor in d else None,
                     opacity=.72, color_discrete_sequence=CORES)
    fig.update_traces(marker=dict(size=8, line=dict(color="white", width=.5)))
    plotar(fig, altura=370)


def mapa_sintomas(df, grupo="Departamento"):
    import streamlit as st
    gp = CATEGORIAS[grupo]
    cols = [c for c in REGIOES.values() if c in df]
    if not cols:
        st.info("Não existem respostas do Questionário Nórdico.")
        return
    d = df[[gp] + cols].copy()
    d = d[d[gp].ne("Não indicado")]
    numeros = d[cols].apply(pd.to_numeric, errors="coerce")
    d[cols] = numeros
    long = d.melt(id_vars=gp, var_name="Região", value_name="Dor").dropna(subset=["Dor"])
    cont = long.groupby([gp, "Região"]).agg(n=("Dor", "size"), com_sintomas=("Dor", lambda z: (z > 0).sum())).reset_index()
    cont = cont[cont.n >= MIN_GRUPO]
    if cont.empty:
        st.info("Sem grupos com respostas suficientes.")
        return
    cont["Prevalência (%)"] = 100 * cont["com_sintomas"] / cont["n"]
    fig = px.density_heatmap(cont, x=gp, y="Região", z="Prevalência (%)", histfunc="avg",
                             text_auto=".0f", color_continuous_scale="Blues",
                             labels={gp: grupo, "Prevalência (%)": "Com sintomas (%)"})
    fig.update_layout(coloraxis_colorbar=dict(title="%"))
    plotar(fig, altura=max(440, len(cols) * 34 + 100))


def ui():
    import streamlit as st
    st.set_page_config(page_title="Sonae | Saúde Ocupacional", page_icon="📊", layout="wide", initial_sidebar_state="expanded")
    try:
        from streamlit_option_menu import option_menu
    except ImportError:
        option_menu = None

    st.markdown('''<style>
      .block-container {padding-top: 2.0rem; padding-bottom: 3rem; max-width: 1600px;}
      h1 {color:#172B4D; letter-spacing:-.6px;} h2,h3 {color:#213653;}
      [data-testid="stMetric"] {background:#F6F9FE;border:1px solid #E4EBF4;border-radius:12px;padding:14px;}
      [data-testid="stSidebar"] {background:#F5F7FB;}
      div[data-testid="stPlotlyChart"] {border:1px solid #EDF1F7;border-radius:14px;padding:5px;background:white;}
    </style>''', unsafe_allow_html=True)

    @st.cache_data(show_spinner="A ler e harmonizar os quatro ficheiros Excel…")
    def ler():
        return carregar_dados()

    dados, faltam, avisos = ler()
    if dados.empty:
        st.error("Não foi possível carregar dados. Coloca os quatro ficheiros Excel na pasta do dashboard.")
        for a in faltam + avisos:
            st.write(a)
        return

    paginas = ["Visão Geral", "Avaliação Física", "Mapa de Sintomas",
               "Sono e Recuperação", "Estilo de Vida", "Cruzamento de Dados", "Análise Individual"]
    icons = ["people-fill", "activity", "clipboard2-pulse", "moon-stars",
             "apple", "diagram-3", "person-bounding-box"]
    with st.sidebar:
        if Path("sv.png").exists():
            st.image("sv.png", use_container_width=True)
        st.markdown("### Saúde Ocupacional")
        if option_menu:
            menu = option_menu(None, paginas, icons=icons, default_index=0,
                               styles={"container": {"padding": "0!important", "background-color": "transparent"},
                                       "nav-link": {"font-size": "14px", "margin": "2px", "color": "#334155"},
                                       "nav-link-selected": {"background-color": "#2563EB", "color": "white"}})
        else:
            menu = st.radio("Navegação", paginas, label_visibility="collapsed")
        st.divider()
        st.metric("IDs únicos na base", dados["ID"].nunique())
        st.markdown("##### Filtros organizacionais")
        locais = st.multiselect("Local", sorted(dados["Local"].unique().tolist()),
                                placeholder="Todos os locais", key="flt_local")
        base = dados[dados.Local.isin(locais)] if locais else dados
        dep_opts = sorted(base["Departamento"].dropna().unique().tolist())
        deps = st.multiselect("Departamento", dep_opts, placeholder="Todos os departamentos", key="flt_dep")
        if deps:
            base = base[base["Departamento"].isin(deps)]
        sec_opts = sorted(base["Seccao"].dropna().unique().tolist())
        secs = st.multiselect("Secção", sec_opts, placeholder="Todas as secções", key="flt_sec")
        if secs:
            base = base[base["Seccao"].isin(secs)]
        turnos = st.multiselect("Turno", [x for x in ["Manhã", "Tarde", "Noite", "Variado", "Não indicado"] if x in base["Turno"].unique()],
                                placeholder="Todos os turnos", key="flt_turno")
        if turnos:
            base = base[base["Turno"].isin(turnos)]
        df = base.copy()
        st.caption(f"Amostra filtrada: **{df['ID'].nunique()}** IDs únicos em {len(df)} registos por local. Sem seleção = todos.")
        if faltam or avisos:
            with st.expander("Ver alertas de carregamento"):
                for a in faltam: st.warning(f"Ficheiro não encontrado: {a}")
                for a in avisos: st.warning(a)

    if df.empty:
        st.warning("Não existem trabalhadores para a combinação de filtros selecionada.")
        return

    if menu == "Visão Geral":
        st.title("Visão geral da amostra")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("IDs únicos", df["ID"].nunique())
        c2.metric("Locais", df.Local.nunique())
        c3.metric("Departamentos", df.Departamento[df.Departamento.ne("Não indicado")].nunique())
        ages = dados_metricos(df, "Idade")
        c4.metric("Idade mediana", f"{ages.Idade.median():.0f} anos" if not ages.empty else "-")
        l, r = st.columns(2)
        with l:
            st.subheader("Distribuição por local")
            c = df.Local.value_counts().rename_axis("Local").reset_index(name="Participantes")
            fig = px.bar(c, x="Local", y="Participantes", color="Local", text="Participantes", color_discrete_sequence=CORES)
            fig.update_traces(textposition="outside")
            plotar(fig, legenda=False)
        with r:
            st.subheader("Distribuição etária")
            d = dados_metricos(df, "Idade")
            if not d.empty:
                plotar(px.histogram(d, x="Idade", color="Local", nbins=15, color_discrete_sequence=CORES), legenda=True)
        l, r = st.columns(2)
        with l:
            st.subheader("Trabalhadores por departamento")
            d = df.Departamento.value_counts().head(15).sort_values().rename_axis("Departamento").reset_index(name="n")
            fig = px.bar(d, x="n", y="Departamento", orientation="h", text="n", color="n", color_continuous_scale="Blues")
            fig.update_layout(coloraxis_showscale=False)
            plotar(fig, altura=450, legenda=False)
        with r:
            st.subheader("Distribuição por turno")
            d = df.Turno.value_counts().rename_axis("Turno").reset_index(name="n")
            fig = px.bar(d, x="Turno", y="n", color="Turno", text="n", color_discrete_sequence=CORES)
            plotar(fig, altura=450, legenda=False)

    elif menu == "Avaliação Física":
        st.title("Avaliação física")
        tabs = st.tabs(["Força palmar", "Força dorsal", "Flexibilidade", "Composição corporal"])
        with tabs[0]:
            indicadores(df, [("Força palmar média", "Forca_Palmar_Media", lambda x: f"{x.median():.1f}"),
                             ("Mão direita - mediana", "Forca_Dir", lambda x: f"{x.median():.1f}"),
                             ("Mão esquerda - mediana", "Forca_Esq", lambda x: f"{x.median():.1f}")])
            l, r = st.columns(2)
            with l:
                st.subheader("Direita vs. esquerda")
                if {"Forca_Dir", "Forca_Esq"}.issubset(df):
                    d = df[["Forca_Dir", "Forca_Esq"]].melt(var_name="Mão", value_name="Força").dropna()
                    d["Mão"] = d["Mão"].map({"Forca_Dir": "Direita", "Forca_Esq": "Esquerda"})
                    plotar(px.box(d, x="Mão", y="Força", color="Mão", points="outliers", color_discrete_sequence=CORES), legenda=False)
            with r:
                st.subheader("Força e idade")
                dispersao(df, "Idade", "Forca_Palmar_Media", "Sexo")
            painel_comparacao(df, {"Força palmar média": "Forca_Palmar_Media", "Mão direita": "Forca_Dir", "Mão esquerda": "Forca_Esq", "Assimetria (%)": "Assimetria_Forca"}, "fis_palmar")
        with tabs[1]:
            st.info("Força dorsal: **máximo das três tentativas válidas** como indicador principal. Também é possível comparar a média.")
            indicadores(df, [("Dorsal - mediana máxima", "Forca_Dorsal_Max", lambda x: f"{x.median():.1f}"),
                             ("Dorsal - média amostral", "Forca_Dorsal_Media", lambda x: f"{x.mean():.1f}"),
                             ("Avaliações válidas", "Forca_Dorsal_Max", lambda x: str(len(x)))])
            l, r = st.columns(2)
            with l:
                st.subheader("Distribuição por local")
                d = dados_metricos(df, "Forca_Dorsal_Max")
                if not d.empty: plotar(px.box(d, x="Local", y="Forca_Dorsal_Max", color="Local", points="outliers", color_discrete_sequence=CORES), legenda=False)
            with r:
                st.subheader("Força dorsal e idade")
                dispersao(df, "Idade", "Forca_Dorsal_Max", "Sexo")
            painel_comparacao(df, {"Força dorsal máxima": "Forca_Dorsal_Max", "Força dorsal média": "Forca_Dorsal_Media"}, "fis_dorsal")
        with tabs[2]:
            st.info("Flexibilidade: resultado médio de **Sit and Reach** (incluindo valores negativos). Incluí também a pontuação de mobilidade articular (0–9), sem classificação clínica automática.")
            indicadores(df, [("Sit and Reach - mediana", "Flexibilidade", lambda x: f"{x.median():.1f}"),
                             ("Sit and Reach - média", "Flexibilidade", lambda x: f"{x.mean():.1f}"),
                             ("Avaliações válidas", "Flexibilidade", lambda x: str(len(x))),
                             ("Mobilidade - mediana (0–9)", "Mobilidade_Pontuacao", lambda x: f"{x.median():.0f}")])
            l, r = st.columns(2)
            with l:
                st.subheader("Flexibilidade por local")
                d = dados_metricos(df, "Flexibilidade")
                if not d.empty: plotar(px.violin(d, x="Local", y="Flexibilidade", color="Local", box=True, points="outliers", color_discrete_sequence=CORES), legenda=False)
            with r:
                st.subheader("Flexibilidade e idade")
                dispersao(df, "Idade", "Flexibilidade", "Sexo")
            painel_comparacao(df, {"Sit and Reach": "Flexibilidade", "Pontuação de mobilidade (0–9)": "Mobilidade_Pontuacao"}, "fis_flex")
        with tabs[3]:
            indicadores(df, [("IMC - mediana", "IMC_Calculado", lambda x: f"{x.median():.1f}"),
                             ("Gordura corporal - mediana", "Gordura_Calculada", lambda x: f"{x.median():.1f}%"),
                             ("IMC ≥ 25 (dados válidos)", "IMC_Calculado", lambda x: f"{100*(x>=25).mean():.1f}%")])
            l, r = st.columns(2)
            with l:
                st.subheader("IMC vs. gordura corporal")
                dispersao(df, "IMC_Calculado", "Gordura_Calculada", "Sexo")
            with r:
                st.subheader("Classes de IMC")
                d = dados_metricos(df, "IMC_Calculado")
                if not d.empty:
                    clases = pd.cut(d.IMC_Calculado, [0, 18.5, 25, 30, 35, 40, np.inf], right=False,
                                    labels=["Baixo peso", "Normal", "Pré-obesidade", "Obesidade I", "Obesidade II", "Obesidade III"])
                    v = clases.value_counts(sort=False).rename_axis("Classe").reset_index(name="n")
                    fig = px.bar(v, x="Classe", y="n", color="Classe", text="n", color_discrete_sequence=CORES)
                    plotar(fig, legenda=False)
            painel_comparacao(df, {"IMC": "IMC_Calculado", "Gordura corporal (%)": "Gordura_Calculada"}, "fis_comp")

    elif menu == "Mapa de Sintomas":
        st.title("Sintomas musculoesqueléticos")
        cols = [c for c in REGIOES.values() if c in df]
        if not cols:
            st.warning("Não há respostas do Questionário Nórdico nos dados selecionados.")
            return
        part = df[cols].apply(pd.to_numeric, errors="coerce")
        r = pd.DataFrame({"Região": cols, "n": part.notna().sum().values, "Com sintomas": part.gt(0).sum().values})
        r = r[r.n >= MIN_GRUPO]
        r["Prevalência (%)"] = 100 * r["Com sintomas"] / r.n
        st.subheader("Prevalência por região corporal")
        fig = px.bar(r.sort_values("Prevalência (%)"), x="Prevalência (%)", y="Região", orientation="h",
                     color="Prevalência (%)", color_continuous_scale=["#DBEAFE", "#1D4ED8"],
                     text="Prevalência (%)", hover_data=["n", "Com sintomas"])
        fig.update_layout(coloraxis_showscale=False)
        fig.update_traces(texttemplate="%{text:.0f}%", textposition="outside")
        plotar(fig, altura=490, legenda=False)
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Com ≥ 1 região sintomática", f"{100*(df['N_Regioes_Dor'].dropna()>0).mean():.1f}%" if df.N_Regioes_Dor.notna().any() else "-")
        with col2:
            st.metric("Regiões com sintomas - mediana", f"{df.N_Regioes_Dor.median():.0f}" if df.N_Regioes_Dor.notna().any() else "-")
        st.subheader("Mapa de sintomas por grupo")
        por = st.selectbox("Agrupar por", ["Departamento", "Secção", "Turno", "Local"], key="mapa_group")
        mapa_sintomas(df, por)
        painel_comparacao(df, {"Carga de sintomas": "Carga de Dor", "N.º de regiões com sintomas": "N_Regioes_Dor"}, "sintomas_org", titulo="Carga de sintomas por grupo")

    elif menu == "Sono e Recuperação":
        st.title("Sono e recuperação")
        indicadores(df, [("Sono - mediana", "Horas de Sono", lambda x: f"{x.median():.1f} h"),
                         ("Abaixo de 7 horas", "Horas de Sono", lambda x: f"{100*(x<7).mean():.1f}%"),
                         ("Respostas válidas", "Horas de Sono", lambda x: str(len(x)))])
        l, r = st.columns(2)
        with l:
            st.subheader("Horas de sono por local")
            d = dados_metricos(df, "Horas de Sono")
            if not d.empty:
                fig = px.box(d, x="Local", y="Horas de Sono", color="Local", points="outliers", color_discrete_sequence=CORES)
                fig.add_hline(y=7, line_dash="dot", line_color="#E11D48", annotation_text="7 h")
                plotar(fig, legenda=False)
        with r:
            st.subheader("Qualidade subjetiva do sono")
            barras_distribuicao(df, "Qualidade_Sono", "qualidade do sono", ["Muito boa", "Bastante boa", "Bastante má", "Muito má"])

        st.subheader("Qualidade subjetiva do sono por turno")
        barras_categorias(
            df,
            "Qualidade_Sono",
            "Qualidade do sono",
            "sono_qual_turno",
            ["Muito boa", "Bastante boa", "Bastante má", "Muito má"],
            grupo_inicial="Turno",
        )

        painel_comparacao(df, {"Horas de sono": "Horas de Sono", "Carga de sintomas": "Carga de Dor", "Força dorsal": "Forca_Dorsal_Max", "Força palmar": "Forca_Palmar_Media"}, "sono_org", grupo_inicial="Turno")
        st.subheader("Sono e outros indicadores")
        l, r = st.columns(2)
        with l:
            associacao(df, "Horas de Sono", "Forca_Palmar_Media", "Sono e força palmar")
        with r:
            associacao(df, "Horas de Sono", "Carga de Dor", "Sono e carga de sintomas")

    elif menu == "Estilo de Vida":
        st.title("Estilo de vida")
        tb1, tb2, tb3 = st.tabs(["Atividade física (IPAQ)", "Dieta mediterrânica (MEDAS)", "Relações com saúde física"])
        with tb1:
            l, r = st.columns(2)
            with l:
                st.subheader("Níveis de atividade física")
                barras_distribuicao(df, "IPAQ_Classificacao", "IPAQ", ["Baixa", "Moderada", "Elevada"])
            with r:
                st.subheader("Volume de atividade - MET-min/semana")
                d = dados_metricos(df, "IPAQ_MET")
                if not d.empty:
                    fig = px.histogram(d, x="IPAQ_MET", nbins=25, color_discrete_sequence=[CORES[0]])
                    fig.update_layout(xaxis_title="MET-min/semana", yaxis_title="Trabalhadores")
                    plotar(fig)
            barras_categorias(df, "IPAQ_Classificacao", "IPAQ", "est_ipaq_org", ["Baixa", "Moderada", "Elevada"])
            painel_comparacao(df, {"Atividade física (MET-min/semana)": "IPAQ_MET"}, "est_ipaq_metr")
        with tb2:
            l, r = st.columns(2)
            with l:
                st.subheader("Adesão à dieta mediterrânica")
                barras_distribuicao(df, "MEDAS_Classificacao", "MEDAS", ["Baixa", "Moderada", "Boa"])
            with r:
                st.subheader("Pontuação MEDAS (0–14)")
                d = dados_metricos(df, "MEDAS_Score")
                if not d.empty:
                    fig = px.histogram(d, x="MEDAS_Score", nbins=15, color_discrete_sequence=[CORES[1]])
                    fig.update_layout(xaxis_title="Pontuação", yaxis_title="Trabalhadores")
                    plotar(fig)
            barras_categorias(df, "MEDAS_Classificacao", "MEDAS", "est_medas_org", ["Baixa", "Moderada", "Boa"])
            painel_comparacao(df, {"Pontuação MEDAS": "MEDAS_Score"}, "est_medas_metr")
        with tb3:
            l, r = st.columns(2)
            with l:
                associacao(df, "IPAQ_MET", "IMC_Calculado", "Atividade física e IMC")
            with r:
                associacao(df, "MEDAS_Score", "Gordura_Calculada", "Dieta mediterrânica e gordura corporal")
            l, r = st.columns(2)
            with l:
                associacao(df, "IPAQ_MET", "Forca_Dorsal_Max", "Atividade física e força dorsal")
            with r:
                associacao(df, "MEDAS_Score", "IMC_Calculado", "Dieta mediterrânica e IMC")

    # NOVA SECÇÃO: CRUZAMENTO DE DADOS
    elif menu == "Cruzamento de Dados":
        st.title("🔀 Exploração Analítica Interativa")
        st.markdown("Utilize esta secção para investigar como diferentes métricas de saúde e estilo de vida interagem entre si na sua equipa.")
        
        tab1, tab2, tab3 = st.tabs(["Gráfico de Dispersão Livre", "Matriz de Correlações (Heatmap)", "Comparações por Categoria"])
        
        # Obter colunas numéricas ricas em informação para análises
        possiveis_num = ['Idade', 'IMC_Calculado', 'Gordura_Calculada', 'Forca_Palmar_Media', 'Forca_Dorsal_Max', 'Flexibilidade', 'Horas de Sono', 'Carga de Dor', 'IPAQ_MET', 'MEDAS_Score']
        num_cols = [c for c in possiveis_num if c in df.columns]
        
        cat_cols = ['Local']
        if 'Qualidade_Sono' in df.columns: cat_cols.append('Qualidade_Sono')
        if 'Sexo' in df.columns: cat_cols.append('Sexo')
        if 'Turno' in df.columns: cat_cols.append('Turno')
        if 'Departamento' in df.columns: cat_cols.append('Departamento')
        
        with tab1:
            st.markdown("##### Construa o seu gráfico cruzando duas variáveis à escolha:")
            cx1, cx2, cx3 = st.columns(3)
            var_x = cx1.selectbox("Eixo Horizontal (X):", num_cols, index=0)
            var_y = cx2.selectbox("Eixo Vertical (Y):", num_cols, index=len(num_cols)-1 if len(num_cols)>1 else 0)
            var_color = cx3.selectbox("Agrupar Cores por:", cat_cols, index=0)
            
            if var_x and var_y:
                d_cruz = df.dropna(subset=[var_x, var_y]).copy()
                if not d_cruz.empty:
                    fig_scatter = px.scatter(d_cruz, x=var_x, y=var_y, color=var_color, hover_name='ID', 
                                             title=f"Relação entre {var_x} e {var_y}")
                    fig_scatter.update_traces(marker=dict(size=9, opacity=0.7, line=dict(width=.5, color="white")))
                    plotar(fig_scatter, altura=450, legenda=True)
                else:
                    st.info("Sem dados suficientes para estas variáveis.")

        with tab2:
            st.markdown("##### Mapa de Calor de Correlações (Variáveis Numéricas)")
            st.info("Quanto mais azul, maior a correlação positiva (crescem juntas). Quanto mais vermelho, correlação inversa (uma sobe, a outra desce).")
            if len(num_cols) > 1:
                df_corr = df[num_cols].corr()
                fig_corr = px.imshow(df_corr, text_auto=".2f", color_continuous_scale="RdBu_r", aspect="auto", origin="lower")
                plotar(fig_corr, altura=550, legenda=False)
            else:
                st.info("Não existem variáveis numéricas suficientes para calcular correlações.")
            
        with tab3:
            st.markdown("##### Comparações de Distribuição (Boxplot)")
            cc1, cc2 = st.columns(2)
            box_y = cc1.selectbox("Métrica Numérica a Avaliar:", num_cols, index=num_cols.index('Carga de Dor') if 'Carga de Dor' in num_cols else 0)
            box_x = cc2.selectbox("Dividir em Categorias por:", cat_cols, index=0)
            
            if box_x and box_y:
                d_box = df.dropna(subset=[box_x, box_y]).copy()
                d_box = d_box[d_box[box_x].ne("Não indicado")]
                if not d_box.empty:
                    fig_box = px.box(d_box, x=box_x, y=box_y, color=box_x, points="all", title=f"Distribuição de {box_y} por {box_x}", color_discrete_sequence=CORES)
                    plotar(fig_box, altura=450, legenda=False)
                else:
                    st.info("Sem dados suficientes para esta comparação.")

    elif menu == "Análise Individual":
        st.title("Análise individual")
        # ID só é apresentado nesta página, não nos painéis agregados.
        op = df[["ID", "Local"]].drop_duplicates().copy()
        op["Escolha"] = op["Local"].astype(str) + " - " + op["ID"].astype(str)
        op = op.sort_values("Escolha")
        escolha = st.selectbox("Trabalhador", op["Escolha"].tolist())
        id_, local_ = op.loc[op.Escolha.eq(escolha), ["ID", "Local"]].iloc[0]
        p = df[df.ID.eq(id_) & df.Local.eq(local_)].iloc[0]
        st.markdown(f"##### {local_} · {normalizar_texto(p.get('Departamento'))} · {normalizar_texto(p.get('Seccao'))} · {normalizar_texto(p.get('Turno'))}")
        campos = [("Idade", "Idade"), ("IMC", "IMC_Calculado"), ("Gordura (%)", "Gordura_Calculada"),
                  ("Força palmar", "Forca_Palmar_Media"), ("Força dorsal (máx.)", "Forca_Dorsal_Max"),
                  ("Sit and Reach", "Flexibilidade"), ("Mobilidade (0–9)", "Mobilidade_Pontuacao"),
                  ("Sono (h)", "Horas de Sono"), ("MEDAS", "MEDAS_Score")]
        for inicio in range(0, len(campos), 4):
            parte = campos[inicio:inicio+4]
            for (titulo, col), cx in zip(parte, st.columns(len(parte))):
                v = p.get(col, np.nan)
                cx.metric(titulo, f"{float(v):.1f}" if pd.notna(v) and isinstance(v, (int, float, np.number)) else "-")
        regioes = [x for x in REGIOES.values() if x in df]
        if regioes:
            # A mediana não representa bem o perfil coletivo quando mais de metade
            # dos participantes reporta 0 sintomas na maioria das regiões.
            # Comparar com a MÉDIA das respostas válidas, como na versão anterior.
            individuo = pd.to_numeric(p[regioes], errors="coerce")
            matriz = df[regioes].apply(pd.to_numeric, errors="coerce")
            media = matriz.mean(axis=0, skipna=True)
            n_validos = matriz.count()
            st.subheader("Perfil de intensidade de sintomas")
            if not individuo.notna().any():
                st.info("Este colaborador não tem respostas válidas do Questionário Nórdico.")
            else:
                # Não transformar respostas em falta em zeros: 0 significa ausência
                # de sintomas, enquanto um valor em falta não foi avaliado.
                valor_ind = [float(v) if pd.notna(v) else None for v in individuo]
                valor_ref = [float(v) if pd.notna(v) else None for v in media]
                eixos = regioes + [regioes[0]]
                fig = go.Figure()
                fig.add_trace(go.Scatterpolar(
                    r=valor_ind + [valor_ind[0]], theta=eixos,
                    fill="toself", connectgaps=False,
                    name="Colaborador", line=dict(color="#2563EB", width=2.5),
                    marker=dict(size=6)
                ))
                fig.add_trace(go.Scatterpolar(
                    r=valor_ref + [valor_ref[0]], theta=eixos,
                    fill="toself", connectgaps=False,
                    name="Média da amostra filtrada", line=dict(color="#10B981", width=2.5),
                    marker=dict(size=5)
                ))
                fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 10], dtick=2)))
                plotar(fig, altura=510)
                with st.expander("Consultar valores por região corporal"):
                    tabela = pd.DataFrame({
                        "Região": regioes,
                        "Colaborador": pd.to_numeric(individuo, errors="coerce").values,
                        "Média da amostra": media.values,
                        "Respostas válidas (n)": n_validos.values,
                    })
                    st.dataframe(tabela.round(2), hide_index=True, use_container_width=True)

    st.divider()


if __name__ == "__main__":
    ui()
