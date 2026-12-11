"""Plain-language texts of the app (Spanish), for fleet managers, general users and recruiters.

Every figure comes from metrics.json or from the tables the app reads; the texts hold none of
their own.
"""

from __future__ import annotations

from energylens.fmt import num, pct


def disclaimer(m: dict) -> str:
    d, p = m["data"], m["privacy"]
    return (
        "**Aviso.** Demostración con datos públicos del Vehicle Energy Dataset (VED, Universidad de "
        f"Michigan, licencia Apache 2.0): {num(d['vehicles'])} autos **particulares** de Ann Arbor "
        "(EE. UU.) entre noviembre de 2017 y noviembre de 2018, **no una flota comercial**. Los autores "
        f"desidentificaron los recorridos; además, aquí se recortan {num(p['trim_m'])} m al inicio y al "
        f"final de cada viaje y solo se muestran zonas con {p['min_trips']} o más viajes de "
        f"{p['min_vehicles']} o más autos: **nunca un recorrido individual**."
    )


INTRO = (
    "Ayuda a un gerente de flota a separar lo que depende del conductor de lo que no (ruta, "
    "tráfico, clima y vehículo) para decidir **a quién capacitar** y **qué autos conviene "
    "reemplazar por eléctricos**. No hace falta saber estadística para usarla."
)


def why(m: dict) -> str:
    """The problem, the usual method and the honest result, from metrics.json."""
    t, c = m["model"]["test"], m["model"]["comparisons"]["vehicle_average"]
    e = m["electrification"]["scaled"]
    ice, hev = e["by_type"]["ICE"], e["by_type"]["HEV"]
    lgbm, avg = t["lightgbm"]["mae"], t["vehicle_average"]["mae"]
    return f"""**El problema.** El consumo de un auto depende de la ruta, el tráfico, el clima y el
propio vehículo, no solo de quien maneja. Comparar litros por 100 km entre conductores culpa a
quien hace las rutas difíciles y no dice qué autos convendría electrificar.

**Lo habitual** es comparar cada viaje con el promedio del auto o de la flota.

**Lo que hace esta app.** Un modelo aprende cuánto debería consumir cada viaje según su ruta,
tráfico, clima, forma de manejar y vehículo. En viajes posteriores al entrenamiento (septiembre a
noviembre de 2018) se equivoca en promedio {num(lgbm, decimals=2)} L/100 km, frente a
{num(avg, decimals=2)} del promedio del propio auto ({pct(-c["difference"] / avg, decimals=0)}
menos). Luego separa cuánto aporta el manejo: {num(m["model"]["vehicles_review"])} de
{num(m["model"]["vehicles_ranked"])} autos muestran evidencia clara de que su forma de manejar
sube el consumo.

**Electrificación.** Para estos autos particulares la autonomía no es el límite: la mediana de
autonomía que necesitarían es {num(e["range_needed_km_median"])} km. Lo que decide es el consumo:
un eléctrico ahorraría unos {num(ice["savings_median_usd_1000km"])} USD por cada 1.000 km frente a
un auto a gasolina, pero solo {num(hev["savings_median_usd_1000km"])} frente a un híbrido, y con la
red eléctrica de Michigan de 2018 emitiría más CO2 que {num(hev["co2_worse_with_ev"])} de los
{num(hev["vehicles"])} híbridos."""


HOW_TO = """1. **Dónde se gasta más:** elige qué ver en el mapa (consumo, velocidad, ralentí o viajes) y
   pasa el cursor sobre una zona.
2. **Por qué este viaje:** elige un auto y uno de sus viajes; la cascada muestra qué subió y qué
   bajó su consumo esperado y lo compara con el real.
3. **A quién capacitar:** los autos cuya forma de manejar más suma al consumo; en cobre, los que
   tienen evidencia clara.
4. **Qué autos electrificar:** cambia la autonomía, los precios o el factor de emisión de la red y
   mira qué autos siguen siendo aptos y cuánto ahorrarían.
5. **Resultados:** cuánto mejor predice el modelo que los métodos simples."""

GLOSSARY = """- **L/100 km:** litros de combustible por cada 100 km; menos es mejor.
- **Zona (hexágono H3):** celda de unos 0,1 km² de un sistema de cuadrícula mundial; agrupa
  viajes de muchos autos para no mostrar recorridos individuales.
- **Consumo esperado:** lo que el modelo calcula que debería consumir el viaje dadas sus
  condiciones. El **rango probable** (P10 a P90) contiene el consumo real unas 8 de cada 10 veces.
- **Aporte:** cuánto sube (+) o baja (signo menos) el consumo esperado cada factor respecto del promedio de
  la flota (valores SHAP).
- **Ralentí:** tiempo con el motor encendido y el auto detenido.
- **Autonomía nominal:** kilómetros que recorre un eléctrico con la batería llena según la EPA.
- **Factor de emisión de la red:** CO2 que emite la generación eléctrica por cada MWh."""

MAP = """Cada hexágono es una zona de Ann Arbor con al menos 5 viajes de 3 autos distintos. El color va
de **crema** (valores bajos) a **ciruela oscuro** (altos), pasando por naranjo. Los extremos se
recortan en los percentiles 5 y 95 para que un valor raro no apague el resto; la leyenda muestra
esos dos valores y la mediana.

**Para qué sirve:** ver si el consumo alto se concentra en zonas lentas o con mucho ralentí o en
vías rápidas. Una ruta que pasa por zonas cobre consume más sin que el conductor tenga la culpa;
el modelo de la sección 2 lo descuenta."""

WATERFALL = """La primera barra es el consumo promedio que el modelo espera en la flota. Cada barra siguiente
suma (cobre) o resta (verde petróleo) según las condiciones del viaje: **ruta y tráfico**
(distancia, velocidad media, paradas, ralentí), **clima y hora**, **manejo** (aceleraciones y
velocidad máxima) y **vehículo** (tipo, peso, cilindrada). La barra gris es el consumo esperado para
este viaje, con su rango probable; la última es lo que realmente consumió.

**Para qué sirve:** si el real queda muy por encima del rango, algo no explicado pasó (carga,
falla, error del sensor). Si la barra de **manejo** es grande y positiva, el estilo de conducción
pesó en ese viaje. Con «por variable» se ven los factores uno a uno."""

COACHING = """Para cada auto con 5 o más viajes de prueba, el punto es el aporte medio de su forma de manejar
(aceleraciones y velocidad máxima) al consumo esperado, y la línea su intervalo del 95 %. Un auto
en **cobre** tiene el intervalo entero por encima de cero: su manejo sube el consumo con evidencia
clara, no por azar de pocos viajes.

**Para qué sirve:** priorizar la capacitación en conducción eficiente. Ojo: las aceleraciones
también dependen del tráfico, y en VED no se sabe si un auto tiene uno o varios conductores."""


def ev_text(m: dict) -> str:
    scale = m["electrification"]["distance_scale"]["ICE"]
    return f"""Cada burbuja es un auto a gasolina o híbrido; su tamaño, los km que recorre al año. El eje
horizontal es la autonomía nominal que necesitaría un eléctrico para cubrir el 95 % de sus días
de manejo (con el frío incluido, medido en los tres eléctricos de VED); la línea punteada, la del
eléctrico de referencia. Los autos a la izquierda de la línea son aptos.

**Distancias.** Los recorridos publicados están recortados por la desidentificación: el artículo de
VED informa unas {num(scale, decimals=1)} veces más kilómetros. «Escaladas» multiplica cada día por ese factor;
«publicadas» usa los kilómetros tal cual. Las dos sobrestiman la cobertura, porque VED solo guarda
lo que se maneja dentro de Ann Arbor y faltan los viajes largos.

**Ahorro.** Por 1.000 km depende solo del consumo medido de cada auto y de los supuestos. Por año
también depende de los km: lo observado en VED (solo Ann Arbor, solo los días con registrador) es
un piso; puedes fijar otra distancia anual. No incluye compra, mantención ni cargador."""


RESULTS = """El error absoluto medio es cuánto se equivoca, en promedio, el consumo esperado frente al real
de cada viaje. Arriba, viajes de septiembre a noviembre de 2018 de autos que el modelo vio antes
(el uso normal). Abajo, autos que el modelo nunca vio, separando los autos en 5 grupos; ahí no
existe el promedio del propio auto y se compara con el promedio de su tipo."""

SOURCES = """| Supuesto | Valor por defecto | Fuente |
|---|--:|---|
| Eléctrico de referencia | 243 km; 18,6 kWh/100 km | EPA (fueleconomy.gov), Nissan Leaf 2018 |
| Autonomía usable | 80 % | **Supuesto** (reserva y envejecimiento de la batería) |
| Gasolina | 2,596 USD/galón | EIA, regular, Medio Oeste (PADD II), promedio 2018 |
| Electricidad | 0,150 USD/kWh | BLS, precios promedio de energía, Detroit, noviembre 2018 |
| CO2 de la gasolina | 8.887 g/galón | EPA, emisiones del tubo de escape |
| CO2 de la red | 1.312,6 lb/MWh + 4,88 % de pérdidas | EPA eGRID2018, subregión RFCM (Michigan) |
| Apto / con carga ocasional | 95 % / 80 % de los días | **Supuesto** (regla de decisión) |"""

FLEET = """VED son autos particulares: días cortos, sin rutas asignadas y con conductores desconocidos.
En una flota comercial (reparto, ventas, servicio técnico) el mismo método se aplicaría así:

- **Datos:** telemetría del vehículo (velocidad, consumo, temperatura) que ya entregan los
  sistemas de gestión de flota, más tarjetas de combustible y la asignación de conductor a
  vehículo. Con conductor identificado, el aporte del manejo se calcula por persona y no por auto.
- **Capacitar:** cruzar el aporte del manejo con los km de cada conductor para estimar los litros
  que ahorraría una capacitación, y medir el efecto antes y después.
- **Electrificar:** los días de reparto son más largos y regulares que los de un auto particular,
  así que la autonomía sí puede ser el límite; el análisis de días cubiertos con frío pasa a ser
  la primera prueba, seguida del costo total de propiedad (compra, mantención, cargadores).
- **Privacidad:** los recorridos siguen siendo datos personales del conductor; se publican solo
  agregados por zona, como aquí."""


def results_text(m: dict) -> str:
    t, cv, cmp = m["model"]["test"], m["model"]["cv"], m["model"]["comparisons"]
    conf = m["model"]["conformal"]
    va = cmp["vehicle_average"]
    return f"""- En {num(m["model"]["test_trips"])} viajes futuros de {num(m["model"]["test_vehicles"])}
  autos, el modelo se equivoca {num(t["lightgbm"]["mae"], decimals=2)} L/100 km en promedio
  ({pct(t["lightgbm"]["mape"])} del consumo), frente a {num(t["vehicle_average"]["mae"], decimals=2)}
  del promedio del propio auto y {num(t["linear"]["mae"], decimals=2)} del modelo lineal. La
  diferencia con el promedio del auto es {num(va["difference"], decimals=2)} L/100 km (intervalo del
  95 %: {num(va["ci_low"], decimals=2)} a {num(va["ci_high"], decimals=2)}, remuestreando autos).
- En autos nunca vistos el error sube a {num(cv["lightgbm"]["mae"], decimals=2)}, frente a
  {num(cv["linear"]["mae"], decimals=2)} del lineal y {num(cv["type_average"]["mae"], decimals=2)}
  del promedio por tipo.
- El rango probable (P10 a P90) contenía el consumo real en {pct(t["lightgbm"]["coverage_80"])} de
  los viajes futuros, menos que el 80 % buscado. Ensanchado con un margen de
  {num(conf["margin"], decimals=2)} L/100 km calibrado en julio y agosto, contiene el
  {pct(t["lightgbm_conformal"]["coverage_80"])}. Ese ajuste se agregó después de ver el resultado
  de prueba; se informan las dos cifras."""


# Three short reading tips per section, shown next to the chart (the full texts above stay one
# click away, under «Más detalle»).
TIPS = {
    "map": [
        "Cada hexágono es una zona con 5 o más viajes de 3 o más autos.",
        "Más oscuro, más alto el valor; pasa el cursor para ver la cifra.",
        "Compara consumo con velocidad y ralentí: las zonas lentas suelen gastar más.",
    ],
    "trip": [
        "Parte del consumo promedio de la flota y suma lo que aporta cada factor.",
        "Cobre sube el consumo esperado; petróleo lo baja.",
        "La última barra es lo que el viaje consumió de verdad.",
    ],
    "coaching": [
        "Cada punto es un auto: cuánto suma su forma de manejar al consumo.",
        "En cobre, los que tienen el intervalo entero sobre cero: evidencia clara.",
        "Conviene empezar por los que hacen más viajes.",
    ],
    "ev": [
        "Cada burbuja es un auto; su tamaño, los km que recorre al año.",
        "A la izquierda de la línea punteada, el eléctrico cubre sus días: es apto.",
        "Más arriba, más ahorro (o CO2 evitado); bajo cero, el eléctrico empeora.",
    ],
    "results": [
        "Más corta es mejor: es el error medio por viaje en L/100 km.",
        "Cobre es el modelo de este proyecto; gris, los métodos simples.",
        "Arriba, viajes futuros de autos conocidos; abajo, autos nunca vistos.",
    ],
}
