"""
=============================================================
  MICROHELP — API Escucha Social SBS v4.2
  Arquitectura ligera: RSS → Claude (análisis directo)

  Flujo:
    1. RSS feeds peruanos  → obtiene noticias reales
    2. Claude API          → analiza sentimiento y riesgo
    3. Claude Sonnet       → análisis consolidado de riesgo

  Sin BERT — funciona en cualquier servidor con poca RAM
  Autor: Julio Marchena · MICROHELP
=============================================================
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import html
import re
import unicodedata
import requests
from bs4 import BeautifulSoup
import xml.etree.ElementTree as ET
import json
import io
import csv
import os

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
ANTHROPIC_URL     = "https://api.anthropic.com/v1/messages"
MODELO_RAPIDO      = os.getenv("MODELO_RAPIDO", "claude-haiku-4-5-20251001")
MODELO_CONSOLIDADO = os.getenv("MODELO_CONSOLIDADO", "claude-sonnet-5-5")


def texto_de_respuesta(data: dict) -> str:
    """Junta el texto de la respuesta de Claude.
    Los modelos nuevos (Sonnet 5.5) devuelven primero un bloque de razonamiento
    ("thinking") sin campo "text"; por eso no se puede leer content[0]["text"]."""
    if data.get("stop_reason") == "refusal":
        raise ValueError("Claude declinó responder esta solicitud")
    partes = [b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]
    texto = "".join(partes).strip()
    if not texto:
        raise ValueError(f"respuesta sin texto (stop_reason={data.get('stop_reason')})")
    return texto

app = FastAPI(
    title="API Escucha Social SBS v4.2",
    description="RSS Peruanos + Claude para análisis de sentimiento financiero",
    version="4.2"
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Google News RSS — sin API key, hasta 100 noticias por empresa
GOOGLE_NEWS_BASE = "https://news.google.com/rss/search?hl=es-419&gl=PE&ceid=PE:es-419&q="

EMPRESAS_ALIAS = {
    "credicorp":     {
        "prensa":      ["Credicorp Peru", "BCP Banco de Credito"],
        "bvl":         ["Credicorp BVL hecho importancia"],
        "regulatorio": ["Credicorp SMV sancion SBS"],
    },
    "bcp":           {
        "prensa":      ["BCP Banco de Credito Peru"],
        "bvl":         ["BCP BVL hecho importancia acciones"],
        "regulatorio": ["BCP SBS sancion multa"],
    },
    "interbank":     {
        "prensa":      ["Interbank Peru banco"],
        "bvl":         ["Interbank BVL hecho importancia"],
        "regulatorio": ["Interbank SBS sancion multa"],
    },
    "bbva":          {
        "prensa":      ["BBVA Peru banco"],
        "bvl":         ["BBVA Peru BVL hecho importancia"],
        "regulatorio": ["BBVA Peru SBS sancion"],
    },
    "scotiabank":    {
        "prensa":      ["Scotiabank Peru"],
        "bvl":         ["Scotiabank Peru BVL hecho importancia"],
        "regulatorio": ["Scotiabank Peru SBS sancion"],
    },
    "mibanco":       {
        "prensa":      ["Mibanco Peru microfinanzas"],
        "bvl":         ["Mibanco BVL hecho importancia"],
        "regulatorio": ["Mibanco SBS sancion multa"],
    },
    "rimac":         {
        "prensa":      ["Rimac Seguros Peru"],
        "bvl":         ["Rimac Seguros BVL hecho importancia"],
        "regulatorio": ["Rimac Seguros SMV SBS sancion"],
    },
    "pacifico":      {
        "prensa":      ["Pacifico Seguros Peru"],
        "bvl":         ["Pacifico Seguros BVL hecho importancia"],
        "regulatorio": ["Pacifico Seguros SMV SBS sancion"],
    },
    "prima afp":     {
        "prensa":      ["Prima AFP Peru pensiones"],
        "bvl":         ["Prima AFP BVL hecho importancia"],
        "regulatorio": ["Prima AFP SBS sancion"],
    },
    "integra afp":   {
        "prensa":      ["Integra AFP Peru pensiones"],
        "bvl":         ["Integra AFP BVL hecho importancia"],
        "regulatorio": ["Integra AFP SBS sancion"],
    },
    "alicorp":       {
        "prensa":      ["Alicorp Peru"],
        "bvl":         ["Alicorp BVL hecho importancia acciones"],
        "regulatorio": ["Alicorp SMV sancion"],
    },
    "ferreycorp":    {
        "prensa":      ["Ferreycorp Peru Ferreyros"],
        "bvl":         ["Ferreycorp BVL hecho importancia"],
        "regulatorio": ["Ferreycorp SMV sancion"],
    },
    "banbif":        {
        "prensa":      ["BanBif Peru banco"],
        "bvl":         ["BanBif BVL hecho importancia"],
        "regulatorio": ["BanBif SBS sancion"],
    },
    "caja piura":    {
        "prensa":      ["Caja Piura CMAC Peru"],
        "bvl":         ["Caja Piura BVL hecho importancia"],
        "regulatorio": ["Caja Piura SBS sancion multa"],
    },
    "caja huancayo": {
        "prensa":      ["Caja Huancayo CMAC Peru"],
        "bvl":         ["Caja Huancayo BVL hecho importancia"],
        "regulatorio": ["Caja Huancayo SBS sancion multa"],
    },
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36",
    "Accept-Language": "es-PE,es;q=0.9",
}

# ── Modelos Pydantic ──────────────────────────────────────────────────────────
class EmpresaRequest(BaseModel):
    empresa: str
    max_articulos: int = 30
    ventana_contexto: int = 300
    dias_atras: int = 30          # ventana de días que envía el slider del frontend

class NoticiaAnalizada(BaseModel):
    titulo: str
    fuente: str
    fecha: str
    url: str
    contexto: str
    sentimiento: str
    score_riesgo: int
    score_confianza: float
    analizado_por: str
    razon_claude: str
    categoria: str
    relevante: bool = True

class ResultadoAnalisis(BaseModel):
    empresa: str
    fecha_analisis: str
    total_menciones: int
    noticias_positivas: int
    noticias_negativas: int
    noticias_neutrales: int
    score_riesgo_promedio: float
    nivel_alerta: str
    fuentes_consultadas: list[str]
    analizadas_bert: int
    escaladas_claude: int
    noticias: list[NoticiaAnalizada]

# ── Modelo para Análisis Consolidado ──────────────────────────────────────────
class NoticiaResumen(BaseModel):
    titulo: str
    fuente: str
    fecha: str
    categoria: str
    sentimiento: str
    score_riesgo: int
    razon_claude: str = ""

class ResumenRequest(BaseModel):
    titulo: str
    contexto: str = ""
    razon_claude: str = ""

class ConsolidadoRequest(BaseModel):
    empresa: str
    dias_ventana: int = 30
    noticias: list[NoticiaResumen]

# ═══════════════════════════════════════════════════════
# CAPA 1 — RSS
# ═══════════════════════════════════════════════════════
def buscar_google_news(query: str, categoria: str, max_items: int = 15, dias: int = 30) -> list[dict]:
    encontrados = []
    dias = max(1, min(int(dias or 30), 365))
    try:
        # Dos pedidos: con "when:Nd" (Google filtra por días) y sin él (Google devuelve
        # sus 100 notas más relevantes y se filtran aquí por fecha). Con nombres entre
        # comillas, "when:" a veces omite notas que sí son del periodo.
        items, links = [], set()
        for q in (f"{query} when:{dias}d", query):
            resp = requests.get(GOOGLE_NEWS_BASE + q.replace(" ", "+"), headers=HEADERS, timeout=10)
            if resp.status_code != 200:
                continue
            for it in ET.fromstring(resp.content).findall(".//item"):
                link = it.findtext("link", "")
                if link not in links and es_reciente(it.findtext("pubDate", "") or "", dias):
                    links.add(link)
                    items.append(it)
        print(f"[Google News] [{categoria}] '{query}': {len(items)} noticias")
        for item in items[:max_items]:
            titulo     = item.findtext("title", "") or ""
            link       = item.findtext("link",  "") or ""
            pub_date   = item.findtext("pubDate", "") or ""
            fuente_tag = item.find("source")
            fuente     = fuente_tag.text if fuente_tag is not None else "Google News"
            encontrados.append({
                "titulo":      titulo.strip(),
                "fuente":      fuente,
                "fecha":       pub_date[:16] if pub_date else datetime.now().strftime("%Y-%m-%d"),
                "url":         link.strip(),
                "descripcion": titulo,
                "categoria":   categoria,
            })
    except Exception as e:
        print(f"[WARN] Google News [{categoria}]: {str(e)[:60]}")
    return encontrados


# mkt=es-PE fija el mercado peruano aunque el servidor esté en EE. UU.
BING_NEWS_BASE = "https://www.bing.com/news/search?format=rss&mkt=es-PE&setlang=es&cc=PE&q="
BING_POR_FECHA = "&qft=" + requests.utils.quote('sortbydate="1"')


def normalizar(texto: str) -> str:
    """minúsculas y sin tildes, para comparar nombres ("Rímac" == "rimac")."""
    t = unicodedata.normalize("NFD", (texto or "").lower())
    return "".join(c for c in t if unicodedata.category(c) != "Mn")


PALABRAS_GENERICAS = {"financiera", "banco", "caja", "cmac", "peru", "sa", "saa", "s", "a",
                      "de", "del", "la", "el", "los", "las", "y", "seguros", "afp", "edpyme",
                      "cooperativa", "coopac"}


def palabras_clave(nombre: str) -> list[str]:
    """Palabras que identifican a la empresa: "Crediscotia Financiera" -> ["crediscotia"]."""
    palabras = re.findall(r"\w+", normalizar(nombre))
    claves = [p for p in palabras if p not in PALABRAS_GENERICAS]
    return claves or palabras


def menciona(texto: str, claves: list[str]) -> bool:
    t = normalizar(texto)
    return all(re.search(rf"\b{re.escape(c)}\b", t) for c in claves)


def es_reciente(pub_date: str, dias: int) -> bool:
    try:
        fecha = parsedate_to_datetime(pub_date)
        if fecha.tzinfo is None:
            fecha = fecha.replace(tzinfo=timezone.utc)
        return fecha >= datetime.now(timezone.utc) - timedelta(days=dias)
    except Exception:
        return True   # si la fecha no se puede leer, no se descarta


def buscar_bing_news(query: str, categoria: str, max_items: int = 15, dias: int = 30) -> list[dict]:
    """Segunda fuente: Bing News indexa más medios peruanos (Gestión, La República,
    Expreso, Ganamás) y trae un resumen de cada nota. No filtra por días, así que
    se filtra aquí con la fecha de publicación."""
    encontrados = []
    dias = max(1, min(int(dias or 30), 365))
    try:
        # Dos pedidos: por relevancia y por fecha. Desde el servidor, Bing a veces
        # devuelve solo notas antiguas por relevancia; ordenadas por fecha salen las recientes.
        items, vistos_links = [], set()
        for extra in ("", BING_POR_FECHA):
            resp = requests.get(BING_NEWS_BASE + requests.utils.quote(query) + extra, headers=HEADERS, timeout=10)
            if resp.status_code != 200:
                continue
            for it in ET.fromstring(resp.content).findall(".//item"):
                link = it.findtext("link", "")
                if link not in vistos_links:
                    vistos_links.add(link)
                    items.append(it)
        print(f"[Bing News] [{categoria}] '{query}': {len(items)} noticias")
        for item in items:
            pub_date = item.findtext("pubDate", "") or ""
            if not es_reciente(pub_date, dias):
                continue
            fuente = ""
            for hijo in item:
                if hijo.tag.lower().endswith("source"):
                    fuente = hijo.text or ""
            titulo = html.unescape(item.findtext("title", "") or "").strip()
            descripcion = html.unescape(item.findtext("description", "") or "").strip()
            encontrados.append({
                "titulo":      titulo,
                "fuente":      fuente or "Bing News",
                "fecha":       pub_date[:16] if pub_date else datetime.now().strftime("%Y-%m-%d"),
                "url":         (item.findtext("link", "") or "").strip(),
                "descripcion": descripcion or titulo,
                "categoria":   categoria,
                "origen":      "bing",
            })
            if len(encontrados) >= max_items:
                break
    except Exception as e:
        print(f"[WARN] Bing News [{categoria}]: {str(e)[:60]}")
    return encontrados


def obtener_articulos_google(alias: dict, max_art: int, dias: int = 30,
                             nombre_requerido: str | None = None) -> list[dict]:
    """Busca en Google News y Bing News. Si se da nombre_requerido (empresa escrita
    a mano), de Bing solo se quedan las notas que nombran a la empresa en el titular
    o el resumen. Google busca también dentro del cuerpo de la nota, así que sus
    resultados pasan y luego Claude marca como no relevantes las que no tratan de ella."""
    encontrados = []
    vistos      = set()
    por_cat     = max(1, max_art // 3)
    claves      = palabras_clave(nombre_requerido) if nombre_requerido else None

    for categoria, terminos in alias.items():
        for termino in terminos:
            arts = (buscar_google_news(termino, categoria, por_cat, dias)
                    + buscar_bing_news(termino, categoria, por_cat, dias))
            for art in arts:
                # Google agrega " - Medio" al titular; se quita para detectar la misma nota en Bing
                titulo_norm = re.sub(r"\W+", " ", normalizar(art["titulo"].rsplit(" - ", 1)[0])).strip()
                if art["url"] in vistos or titulo_norm in vistos:
                    continue
                if claves and art.get("origen") == "bing" and not menciona(art["titulo"] + " " + art.get("descripcion", ""), claves):
                    print(f"[FILTRO] Descartada (no menciona '{nombre_requerido}'): {art['titulo'][:60]}")
                    continue
                vistos.update({art["url"], titulo_norm})
                encontrados.append(art)

    return encontrados[:max_art]


def obtener_articulos_rss(alias, max_art: int, dias: int = 30, nombre_requerido: str | None = None) -> list[dict]:
    if isinstance(alias, dict):
        return obtener_articulos_google(alias, max_art, dias, nombre_requerido)
    terminos_dict = {"prensa": alias}
    return obtener_articulos_google(terminos_dict, max_art, dias, nombre_requerido)


def extraer_texto_url(url: str) -> str:
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        sopa = BeautifulSoup(resp.content, "html.parser")
        return " ".join(p.get_text() for p in sopa.find_all("p"))
    except Exception:
        return ""


def buscar_contexto(texto: str, terminos: list[str], ventana: int) -> str:
    texto_lower = texto.lower()
    for t in terminos:
        pos = texto_lower.find(t.lower())
        if pos != -1:
            return texto[max(0, pos - ventana): pos + ventana].strip()
    return texto[:ventana].strip()


# ═══════════════════════════════════════════════════════
# CAPA 2 — Claude (analiza todas las noticias)
# ═══════════════════════════════════════════════════════
def analizar_claude(titulo: str, contexto: str, empresa: str) -> tuple:
    if not ANTHROPIC_API_KEY:
        return "NEUTRAL", 10, 0.5, "Claude no configurado — agregue ANTHROPIC_API_KEY", True

    prompt = f"""Eres analista de riesgo financiero de la SBS Perú.

Analiza esta noticia sobre "{empresa}":
TITULAR: {titulo}
CONTEXTO: {contexto[:600]}

Responde SOLO en este JSON exacto sin texto adicional:
{{"relevante": true, "sentimiento": "NEGATIVO", "score_riesgo": 65, "confianza": 0.85, "razon": "explicacion ejecutiva máximo 20 palabras"}}

"relevante" es false si la noticia NO trata sobre "{empresa}" (habla de otra
entidad, de otro país, o solo la nombra de paso). Esas noticias no se cuentan.

Escala de score_riesgo:
- NEGATIVO 95-100: intervención, disolución, liquidación o quiebra de la entidad
- NEGATIVO 60-94: fraude, sanción SBS, pérdidas graves, demanda judicial
- NEGATIVO 30-59: mora elevada, caída utilidades, problemas operativos
- NEUTRAL  10-25: cambios directivos, eventos informativos sin impacto claro
- POSITIVO 0-5:   utilidades récord, expansión, inversión nueva

Responde en español. La razón debe ser ejecutiva y directa."""

    try:
        resp   = requests.post(ANTHROPIC_URL, headers={
            "x-api-key": ANTHROPIC_API_KEY,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }, json={
            "model": MODELO_RAPIDO,
            "max_tokens": 200,
            "messages": [{"role": "user", "content": prompt}],
        }, timeout=20)
        texto  = texto_de_respuesta(resp.json()).replace("```json","").replace("```","")
        result = json.loads(texto)
        sentimiento = result.get("sentimiento", "NEUTRAL")
        score       = int(result.get("score_riesgo", 10))
        confianza   = float(result.get("confianza", 0.8))
        razon       = result.get("razon", "")
        relevante   = bool(result.get("relevante", True))
        return sentimiento, score, confianza, razon, relevante
    except Exception as e:
        return "NEUTRAL", 10, 0.5, f"Error Claude: {str(e)[:60]}", True


# ═══════════════════════════════════════════════════════
# CAPA 3 — Claude Sonnet (análisis consolidado)
# claude-sonnet-4-20250514 fue retirado el 15-jun-2026 y devolvía error 404.
# ═══════════════════════════════════════════════════════
SYSTEM_PROMPT_CONSOLIDADO = """Eres un analista sénior de riesgo reputacional del sistema financiero peruano.
Tu rol es analizar el CONJUNTO de noticias ya clasificadas sobre una entidad financiera y generar un informe consolidado de riesgo.

CONTEXTO:
- Trabajas para la Superintendencia de Banca, Seguros y AFP del Perú (SBS)
- Las noticias ya fueron clasificadas individualmente con sentimiento y score de riesgo
- Tu trabajo es encontrar PATRONES, no repetir el análisis individual

INSTRUCCIONES DE ANÁLISIS:

1. PATRONES: Identifica temas recurrentes. ¿Se repiten sanciones? ¿Hay escalamiento de un problema? ¿Hay correlaciones entre eventos?
   Ejemplo: múltiples sanciones de Indecopi + salida de directivos = señal compuesta de crisis de gobernanza.

2. DIMENSIONES DE RIESGO: Agrupa hallazgos en estas dimensiones:
   - REGULATORIO: Sanciones, multas, incumplimientos normativos
   - GOBERNANZA: Cambios directivos, estructura organizacional
   - FINANCIERO: Indicadores económicos, solidez, liquidez
   - REPUTACIONAL: Percepción pública, imagen de marca
   - OPERATIVO: Fallas en servicio, quejas sistemáticas

3. NIVEL DE RIESGO POR DIMENSIÓN:
   - CRITICO: Múltiples eventos negativos graves, patrón claro
   - ALTO: Eventos negativos significativos con potencial de escalamiento
   - MEDIO: Señales de alerta que requieren monitoreo
   - BAJO: Sin indicadores negativos relevantes
   - POSITIVO: Indicadores favorables que fortalecen la posición

4. CORRELACIONES: Busca conexiones entre noticias que no son evidentes individualmente.

FORMATO DE RESPUESTA (responde SOLO en JSON válido, sin markdown, sin backticks, sin texto adicional):
{
  "entidad": "nombre",
  "periodo": "descripción del periodo",
  "total_noticias": número,
  "distribucion_sentimiento": {"positivo": n, "negativo": n, "neutral": n},
  "score_riesgo_promedio": número,
  "score_riesgo_maximo": número,
  "dimensiones": [
    {"nombre": "REGULATORIO|GOBERNANZA|FINANCIERO|REPUTACIONAL|OPERATIVO", "nivel": "CRITICO|ALTO|MEDIO|BAJO|POSITIVO", "hallazgos": "texto", "noticias_relacionadas": [índices]}
  ],
  "patrones_detectados": [
    {"patron": "texto", "evidencia": "texto", "implicancia": "texto"}
  ],
  "correlaciones": [
    {"eventos": "texto", "interpretacion": "texto"}
  ],
  "conclusion_ejecutiva": "párrafo de 3-5 líneas",
  "nivel_riesgo_global": "CRITICO|ALTO|MEDIO|BAJO",
  "recomendaciones": ["acción 1", "acción 2", "acción 3"]
}

REGLAS:
- Responde SOLO con el JSON, sin texto adicional
- Sé específico y basado en evidencia
- Si no hay suficientes noticias para un patrón, indica "Datos insuficientes para detectar patrones"
- El nivel global debe reflejar la dimensión más crítica
- Las recomendaciones deben ser accionables para un supervisor SBS
- Solo incluye dimensiones donde haya evidencia (no inventes dimensiones vacías)"""


def ejecutar_analisis_consolidado(empresa: str, dias_ventana: int, noticias: list[NoticiaResumen]) -> dict:
    """Llama a Claude Sonnet con todas las noticias para análisis de patrones."""
    if not ANTHROPIC_API_KEY:
        raise HTTPException(500, "ANTHROPIC_API_KEY no configurada")

    # Construir prompt de usuario con las noticias
    resumen = "\n".join(
        f"[{i+1}] Fecha: {n.fecha} | Fuente: {n.fuente} | Categoría: {n.categoria} | "
        f"Sentimiento: {n.sentimiento} | Score: {n.score_riesgo} | "
        f"Título: {n.titulo} | Razón: {n.razon_claude or 'N/A'}"
        for i, n in enumerate(noticias)
    )
    user_prompt = (
        f'Analiza las siguientes {len(noticias)} noticias sobre "{empresa}" '
        f'de los últimos {dias_ventana} días:\n\n{resumen}'
    )

    print(f"\n[CONSOLIDADO] {empresa}: {len(noticias)} noticias → {MODELO_CONSOLIDADO}")

    try:
        resp = requests.post(ANTHROPIC_URL, headers={
            "x-api-key": ANTHROPIC_API_KEY,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }, json={
            "model": MODELO_CONSOLIDADO,
            # Sonnet 5.5 razona antes de responder y ese razonamiento usa tokens:
            # con 4096 el JSON podía quedar cortado.
            "max_tokens": 16000,
            "output_config": {"effort": "medium"},
            "system": SYSTEM_PROMPT_CONSOLIDADO,
            "messages": [{"role": "user", "content": user_prompt}],
        }, timeout=180)

        if resp.status_code != 200:
            print(f"[CONSOLIDADO] Error API: {resp.status_code} {resp.text[:200]}")
            raise HTTPException(resp.status_code, f"Error Claude API: {resp.status_code}")

        data = resp.json()
        if data.get("stop_reason") == "max_tokens":
            raise HTTPException(500, "La respuesta de Claude quedó incompleta; intente con menos noticias")
        texto = texto_de_respuesta(data)
        texto_limpio = texto.replace("```json", "").replace("```", "").strip()
        resultado = json.loads(texto_limpio)
        print(f"[CONSOLIDADO] ✅ Nivel global: {resultado.get('nivel_riesgo_global', '?')}")
        return resultado

    except json.JSONDecodeError as e:
        print(f"[CONSOLIDADO] Error parsing JSON: {str(e)[:100]}")
        raise HTTPException(500, f"Error al parsear respuesta de Claude: {str(e)[:100]}")
    except HTTPException:
        raise
    except Exception as e:
        print(f"[CONSOLIDADO] Error: {str(e)[:100]}")
        raise HTTPException(500, f"Error en análisis consolidado: {str(e)[:100]}")


# ═══════════════════════════════════════════════════════
# PIPELINE
# ═══════════════════════════════════════════════════════
def analizar_articulo(art: dict, terminos: list, ventana: int, empresa: str) -> NoticiaAnalizada:
    texto    = extraer_texto_url(art["url"])
    if len(texto.strip()) < 100:
        texto = art.get("descripcion", art["titulo"])
    contexto = buscar_contexto(texto, terminos, ventana)

    print(f"[Claude] Analizando: '{art['titulo'][:60]}'")
    sentimiento, score, confianza, razon, relevante = analizar_claude(art["titulo"], contexto, empresa)
    print(f"[Claude] → {sentimiento} score={score} relevante={relevante}")

    return NoticiaAnalizada(
        titulo=art["titulo"], fuente=art["fuente"], fecha=art["fecha"],
        url=art["url"], contexto=contexto[:400],
        sentimiento=sentimiento, score_riesgo=score,
        score_confianza=confianza, analizado_por="Claude",
        razon_claude=razon, categoria=art.get("categoria", "prensa"),
        relevante=relevante,
    )


def obtener_analisis(empresa: str, max_art: int, ventana: int, dias: int = 30) -> ResultadoAnalisis:
    alias_raw = EMPRESAS_ALIAS.get(empresa.lower().strip(), None)
    nombre_requerido = None
    if alias_raw is None:
        # Empresa libre: el nombre va entre comillas para que el buscador lo exija
        # tal cual, y luego se descartan las notas que no lo mencionan.
        nombre = empresa.strip()
        nombre_requerido = nombre
        nucleo = " ".join(w for w in nombre.split() if normalizar(w) not in PALABRAS_GENERICAS) or nombre
        prensa = [f'"{nombre}"'] + ([f'"{nucleo}" Peru'] if nucleo != nombre else [])
        alias_raw = {
            "prensa":      prensa,
            "bvl":         [f'"{nombre}" BVL OR acciones OR bonos OR utilidades'],
            "regulatorio": [f'"{nombre}" SBS OR SMV OR Indecopi OR sanción OR multa'],
        }
    articulos = obtener_articulos_rss(alias_raw, max_art, dias, nombre_requerido)

    if not articulos:
        return ResultadoAnalisis(
            empresa=empresa, fecha_analisis=datetime.now().strftime("%Y-%m-%d %H:%M"),
            total_menciones=0, noticias_positivas=0, noticias_negativas=0,
            noticias_neutrales=0, score_riesgo_promedio=0, nivel_alerta="SIN DATOS",
            fuentes_consultadas=[], analizadas_bert=0, escaladas_claude=0, noticias=[]
        )

    if isinstance(alias_raw, dict):
        terminos = [t for lista in alias_raw.values() for t in lista]
    else:
        terminos = alias_raw

    noticias = []
    pos = neg = neu = scores = 0

    for art in articulos:
        n = analizar_articulo(art, terminos, ventana, empresa)
        if not n.relevante:
            print(f"[FILTRO] Claude: no trata sobre {empresa}: {n.titulo[:60]}")
            continue
        noticias.append(n)
        if n.sentimiento == "POSITIVO": pos += 1
        elif n.sentimiento == "NEGATIVO": neg += 1
        else: neu += 1
        scores += n.score_riesgo

    total      = len(noticias)
    score_prom = round(scores / total, 2) if total else 0
    # Una noticia NEUTRAL puntúa 10-25: no debe bastar para encender alerta MEDIA.
    nivel      = "ALTO" if score_prom >= 40 else "MEDIO" if score_prom >= 26 else "BAJO"
    if total == 0:
        nivel = "SIN DATOS"

    print(f"\n[FIN] {empresa}: {total} noticias | Alerta={nivel}")

    return ResultadoAnalisis(
        empresa=empresa, fecha_analisis=datetime.now().strftime("%Y-%m-%d %H:%M"),
        total_menciones=total, noticias_positivas=pos, noticias_negativas=neg,
        noticias_neutrales=neu, score_riesgo_promedio=score_prom, nivel_alerta=nivel,
        fuentes_consultadas=list(set(n.fuente for n in noticias)),
        analizadas_bert=0, escaladas_claude=total, noticias=noticias,
    )


# ═══════════════════════════════════════════════════════
# ENDPOINTS
# ═══════════════════════════════════════════════════════
@app.post("/analizar-empresa", response_model=ResultadoAnalisis)
def analizar_empresa(req: EmpresaRequest):
    return obtener_analisis(req.empresa, req.max_articulos, req.ventana_contexto, req.dias_atras)

@app.post("/analisis-consolidado")
def analisis_consolidado(req: ConsolidadoRequest):
    """Endpoint para análisis consolidado de riesgo.
    Recibe las noticias ya analizadas y genera diagnóstico ejecutivo con Claude Sonnet."""
    if len(req.noticias) == 0:
        raise HTTPException(400, "Se requiere al menos una noticia para el análisis consolidado")
    return ejecutar_analisis_consolidado(req.empresa, req.dias_ventana, req.noticias)

@app.post("/resumir-noticia")
def resumir_noticia(req: ResumenRequest):
    """Resumen de 3 bullets de una noticia. Antes el frontend llamaba a Claude
    directamente desde el navegador (sin clave), y siempre fallaba."""
    if not ANTHROPIC_API_KEY:
        raise HTTPException(500, "ANTHROPIC_API_KEY no configurada")
    prompt = (f"Eres analista SBS Perú. Resume en 3 bullets ejecutivos esta noticia:\n"
              f"TÍTULO: {req.titulo}\nCONTEXTO: {req.contexto[:1500]}\nRAZÓN: {req.razon_claude}\n\n"
              f"Responde solo con 3 bullets cortos en español, en texto plano: sin títulos, sin negritas "
              f"y sin fechas que no estén en el texto.")
    try:
        resp = requests.post(ANTHROPIC_URL, headers={
            "x-api-key": ANTHROPIC_API_KEY,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }, json={
            "model": MODELO_RAPIDO,
            "max_tokens": 300,
            "messages": [{"role": "user", "content": prompt}],
        }, timeout=30)
    except Exception as e:
        raise HTTPException(502, f"No se pudo contactar a Claude: {str(e)[:80]}")
    if resp.status_code != 200:
        print(f"[RESUMEN] Error API: {resp.status_code} {resp.text[:200]}")
        raise HTTPException(502, f"Error Claude API: {resp.status_code}")
    try:
        return {"resumen": texto_de_respuesta(resp.json())}
    except ValueError as e:
        raise HTTPException(502, f"Resumen no disponible: {e}")

@app.get("/exportar-negativas/{empresa}")
def exportar_negativas(empresa: str):
    r = obtener_analisis(empresa, 30, 300)
    neg = [n for n in r.noticias if n.sentimiento == "NEGATIVO"]
    if not neg: raise HTTPException(404, "Sin noticias negativas.")
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["Fecha","Título","Fuente","Sentimiento","Score","Confianza","Razón Claude","Contexto","URL"])
    for n in neg:
        w.writerow([n.fecha,n.titulo,n.fuente,n.sentimiento,n.score_riesgo,n.score_confianza,n.razon_claude,n.contexto,n.url])
    out.seek(0)
    return StreamingResponse(iter([out.getvalue()]), media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=negativas_{empresa}_{datetime.now().strftime('%Y%m%d')}.csv"})

@app.get("/exportar-todas/{empresa}")
def exportar_todas(empresa: str):
    r = obtener_analisis(empresa, 30, 300)
    if not r.noticias: raise HTTPException(404, "Sin noticias.")
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["Fecha","Título","Fuente","Sentimiento","Score","Confianza","Razón Claude","Contexto","URL"])
    for n in r.noticias:
        w.writerow([n.fecha,n.titulo,n.fuente,n.sentimiento,n.score_riesgo,n.score_confianza,n.razon_claude,n.contexto,n.url])
    out.seek(0)
    return StreamingResponse(iter([out.getvalue()]), media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=todas_{empresa}_{datetime.now().strftime('%Y%m%d')}.csv"})

@app.get("/diagnostico-fuentes")
def diagnostico_fuentes(q: str = "Financiera Qapaq", dias: int = 90):
    """Muestra qué responde cada fuente de noticias desde este servidor."""
    salida = {}
    for nombre, url in {
        "google": f"{GOOGLE_NEWS_BASE}{requests.utils.quote(q)}+when:{dias}d",
        "bing":   BING_NEWS_BASE + requests.utils.quote(q),
    }.items():
        try:
            r = requests.get(url, headers=HEADERS, timeout=10)
            items = []
            try:
                items = ET.fromstring(r.content).findall(".//item")
            except Exception as e:
                salida_parse = str(e)[:80]
            else:
                salida_parse = "ok"
            salida[nombre] = {
                "status": r.status_code, "url_final": r.url[:200],
                "content_type": r.headers.get("content-type"), "bytes": len(r.content),
                "parse": salida_parse, "items": len(items),
                "fechas": [i.findtext("pubDate", "")[:16] for i in items[:5]],
                "inicio": r.text[:200],
            }
        except Exception as e:
            salida[nombre] = {"error": str(e)[:120]}
    bing = buscar_bing_news(f'"{q}"', "prensa", 15, dias)
    salida["bing_filtrado"] = [f'{b["fecha"]} | {b["fuente"]} | {b["titulo"][:80]}' for b in bing]
    return salida

@app.get("/empresas")
def listar_empresas():
    return {"empresas": list(EMPRESAS_ALIAS.keys()), "umbral_claude": "todas las noticias"}

@app.get("/health")
def health():
    return {
        "status": "ok", "version": "4.2", "arquitectura": "ligera",
        "capa_1": "RSS feeds peruanos (sin API key)",
        "capa_2": "Claude Haiku (analiza todas las noticias)",
        "capa_3": f"{MODELO_CONSOLIDADO} (análisis consolidado de riesgo)",
        "capa_4": "Resumen por noticia vía /resumir-noticia",
        "claude_disponible": bool(ANTHROPIC_API_KEY),
    }

@app.get("/")
def root():
    return {"mensaje": "SBS Escucha Social v4.2 ✅ — RSS → Claude Haiku + Sonnet (análisis consolidado)"}
