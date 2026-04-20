import os
import requests
import pandas as pd
from dotenv import load_dotenv

from crewai import LLM, Agent, Task, Crew, Process
from crewai.tools import tool

load_dotenv()

_base_url = os.getenv("API_URL", "http://localhost:8001")
API_URL = f"{_base_url}/calcular_pd"

DATA_DIR = os.getenv("DATA_DIR", os.path.join(os.path.dirname(__file__), "datos"))

llm = LLM(
    model="claude-opus-4-7",
    api_key=os.getenv("ANTHROPIC_API_KEY"),
)

try:
    estados_financieros_validacion = pd.read_csv(
        os.path.join(DATA_DIR, "estados_financieros_validacion.csv")
    )
except FileNotFoundError:
    estados_financieros_validacion = pd.DataFrame()


@tool("Modelo de PD para empresa")
def herramienta_modelo_pd(id_empresa: str) -> str:
    """
    Llama a la API del modelo de PD para una empresa concreta
    y devuelve un resumen en texto.
    """
    ident = int(id_empresa)
    respuesta = requests.post(API_URL, json={"id_empresa": ident})
    respuesta.raise_for_status()
    datos = respuesta.json()
    texto = (
        f"Resultado del modelo de PD para id_empresa={ident}: "
        f"PD_12m={datos['pd_12m']:.4f} (~{datos['pd_12m']*100:.2f}%), "
        f"banda de score={datos['banda_score']}."
    )
    return texto


@tool("Análisis financiero de empresa")
def herramienta_analisis_financiero(id_empresa: str) -> str:
    """
    Analiza los estados financieros de la empresa indicada
    y devuelve un resumen con ratios, fortalezas y debilidades.
    """
    ident = int(id_empresa)
    df = estados_financieros_validacion[
        estados_financieros_validacion["id_empresa"] == ident
    ].sort_values("ano")
    if df.empty:
        return f"No se encontraron estados financieros para id_empresa={ident}."

    ultima = df.iloc[-1]

    activos_corrientes = (
        ultima["caja"] + ultima["cuentas_cobrar"] + ultima["inventario"]
    )
    pasivos_corrientes = ultima["cuentas_pagar"] + 1e-6
    ratio_liquidez = activos_corrientes / pasivos_corrientes
    ratio_apalancamiento = ultima["pasivos_totales"] / (ultima["patrimonio"] + 1e-6)
    margen_ebitda = ultima["ebitda"] / (ultima["ingresos"] + 1e-6)
    cobertura_intereses = ultima["ebitda"] / (ultima["gastos_intereses"] + 1e-6)

    if len(df) >= 2:
        crecimiento_ingresos_ultimo = (
            df.iloc[-1]["ingresos"] / (df.iloc[-2]["ingresos"] + 1e-6) - 1
        )
    else:
        crecimiento_ingresos_ultimo = None

    fortalezas = []
    debilidades = []

    if ratio_liquidez >= 1.2:
        fortalezas.append("Buena liquidez de corto plazo.")
    else:
        debilidades.append("Liquidez ajustada.")

    if ratio_apalancamiento <= 3:
        fortalezas.append("Apalancamiento razonable.")
    else:
        debilidades.append("Apalancamiento elevado.")

    if margen_ebitda > 0.10:
        fortalezas.append("Margen operativo saludable.")
    else:
        debilidades.append("Margen operativo reducido.")

    if cobertura_intereses > 3:
        fortalezas.append("Buena cobertura de intereses.")
    else:
        debilidades.append("Cobertura de intereses limitada.")

    if crecimiento_ingresos_ultimo is not None:
        if crecimiento_ingresos_ultimo > 0:
            fortalezas.append("Ingresos en crecimiento.")
        else:
            debilidades.append("Ingresos en contracción.")

    lineas = [
        f"Análisis financiero para id_empresa={ident}:",
        f"- Current ratio (liquidez) = {ratio_liquidez:.2f}",
        f"- Apalancamiento (pasivos/patrimonio) = {ratio_apalancamiento:.2f}",
        f"- Margen EBITDA = {margen_ebitda:.2%}",
        f"- Cobertura EBITDA/intereses = {cobertura_intereses:.2f}x",
    ]
    if crecimiento_ingresos_ultimo is not None:
        lineas.append(
            f"- Crecimiento de ingresos último año = {crecimiento_ingresos_ultimo:.2%}"
        )

    if fortalezas:
        lineas.append("Fortalezas financieras:")
        for f in fortalezas:
            lineas.append(f"  * {f}")
    if debilidades:
        lineas.append("Debilidades y puntos de atención:")
        for d in debilidades:
            lineas.append(f"  * {d}")

    return "\n".join(lineas)


def construir_equipo():
    agente_modelo_pd = Agent(
        role="Agente de modelo de PD",
        goal="Obtener la probabilidad de default y explicarla de forma clara.",
        backstory=(
            "Eres un especialista en modelos de riesgo que interpreta correctamente las salidas "
            "del modelo de probabilidad de default para pymes."
        ),
        tools=[herramienta_modelo_pd],
        llm=llm,
        verbose=True,
    )

    agente_ratios = Agent(
        role="Analista de ratios financieros",
        goal="Analizar los estados financieros y extraer las principales conclusiones de riesgo.",
        backstory=(
            "Eres un analista de riesgos que se enfoca en ratios financieros: liquidez, "
            "apalancamiento, rentabilidad y cobertura de intereses."
        ),
        tools=[herramienta_analisis_financiero],
        llm=llm,
        verbose=True,
    )

    agente_orquestador = Agent(
        role="Orquestador de evaluación de riesgo",
        goal=(
            "Combinar el resultado del modelo de PD con el análisis financiero para elaborar "
            "un resumen ejecutivo coherente y útil para un analista humano."
        ),
        backstory=(
            "Eres un responsable senior de riesgos bancarios que sintetiza información cuantitativa "
            "y cualitativa para apoyar decisiones de crédito a pymes."
        ),
        llm=llm,
        verbose=True,
    )

    tarea_pd = Task(
        description=(
            "Utiliza la herramienta del modelo de PD para obtener la probabilidad de default y la "
            "banda de score de la empresa con id_empresa={id_empresa}."
        ),
        agent=agente_modelo_pd,
        expected_output=(
            "Un párrafo que explique la PD a 12 meses y qué implica la banda de score para el riesgo de crédito."
        ),
    )

    tarea_fin = Task(
        description=(
            "Utiliza la herramienta de análisis financiero para revisar los estados financieros de la empresa "
            "con id_empresa={id_empresa} y resumir sus fortalezas y debilidades."
        ),
        agent=agente_ratios,
        expected_output=(
            "Un resumen claro de las principales fortalezas y debilidades financieras, citando los ratios clave."
        ),
    )

    tarea_orquestador = Task(
        description=(
            "Con la información del modelo de PD y del análisis financiero, redacta un resumen ejecutivo "
            "(2-3 párrafos) que explique:\n"
            "- El nivel de riesgo global de la pyme\n"
            "- Cómo se combinan las señales del modelo y de los ratios\n"
            "- Qué debería revisar el analista humano antes de decidir la concesión del crédito."
        ),
        agent=agente_orquestador,
        expected_output=(
            "Un texto conciso (2-3 párrafos) listo para incluir en un informe de riesgo."
        ),
    )

    equipo = Crew(
        agents=[agente_modelo_pd, agente_ratios, agente_orquestador],
        tasks=[tarea_pd, tarea_fin, tarea_orquestador],
        process=Process.sequential,
        verbose=True,
    )
    return equipo


def ejecutar_equipo_riesgo(id_empresa: int) -> str:
    """
    Lanza el equipo de agentes para una empresa concreta y devuelve
    el resumen ejecutivo generado por el orquestador.
    """
    equipo = construir_equipo()
    resultado = equipo.kickoff(inputs={"id_empresa": str(id_empresa)})
    resumen_ejecutivo = str(resultado)
    return resumen_ejecutivo
