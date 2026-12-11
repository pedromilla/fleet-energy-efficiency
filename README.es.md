# EnergyLens — a quién capacitar y qué autos electrificar, descontando ruta, clima y vehículo

[![CI](https://github.com/pedromilla/fleet-energy-efficiency/actions/workflows/ci.yml/badge.svg)](https://github.com/pedromilla/fleet-energy-efficiency/actions/workflows/ci.yml)
![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-0E5A5C)
![Licencia: MIT](https://img.shields.io/badge/licencia-MIT-A4521B)

*[English version](README.md)*

> **Autos particulares, no una flota comercial.** El Vehicle Energy Dataset sigue durante un año
> a 384 autos privados de Ann Arbor (Michigan). El método se traslada a una flota; las cifras de
> electrificación no (una furgoneta de reparto hace días más largos y regulares). En ningún lugar
> se muestra un recorrido GPS individual: solo zonas con 5 o más viajes de 3 o más autos.

![Demo animada: la app muestra un mapa del consumo por zona, explica paso a paso el consumo esperado de un viaje, ordena los autos cuyo manejo suma consumo y recalcula qué autos podría reemplazar un eléctrico al cambiar la autonomía y los precios.](reports/figures/demo.gif)

## En breve

<!-- results:tldr:start -->
- **Dolor:** el consumo de un auto depende de la ruta, el tráfico, el clima y el vehículo, no solo de quien maneja; los L/100 km sin normalizar culpan a quien hace las rutas difíciles y no dicen qué autos electrificar.
- **Modelo:** LightGBM cuantílico del consumo esperado de cada viaje a partir de variables físicas (VED, 32.552 viajes de 384 autos). En viajes posteriores (sep-nov 2018) se equivoca **0,88 L/100 km**, frente a 1,42 del promedio del propio auto (38 % menos; IC 95 % de la diferencia −0,63 a −0,46). SHAP separa cada viaje en ruta, clima, manejo y vehículo.
- **Decisión:** capacitar a los 39 de 158 autos cuyo manejo suma consumo con 95 % de confianza. La autonomía no es el límite para estos autos particulares (mediana de autonomía necesaria: 83 km); un eléctrico ahorra 44 USD por 1.000 km frente a un auto a gasolina, pero 7,7 frente a un híbrido, y con la red de Michigan de 2018 emitiría más CO2 que 34 de 77 híbridos: electrificar primero los de gasolina.
<!-- results:tldr:end -->

## Demo

- **App (Streamlit Community Cloud):** https://energylens.streamlit.app/
- **Respaldo estático (reporte Quarto en GitHub Pages):**
  https://pedromilla.github.io/fleet-energy-efficiency/

Ambas leen resultados precalculados de `data/app/` (menos de 1 MB) y nunca entrenan. Pasos de
despliegue: [`docs/deploy.md`](docs/deploy.md).

### Cómo usar la demo (5 minutos, sin conocimientos previos)

1. Lee la **guía rápida**: el problema, por qué conviene el enfoque y las palabras clave.
2. **1. Dónde se gasta más:** mapa H3 de Ann Arbor por consumo, velocidad, ralentí o viajes.
3. **2. Por qué este viaje:** cascada desde el consumo esperado de la flota, pasando por ruta,
   clima, manejo y vehículo, hasta el esperado del viaje y el real.
4. **3. A quién capacitar:** autos cuyo manejo suma consumo, con intervalos del 95 %.
5. **4. Qué autos electrificar:** cambia la autonomía del eléctrico, los precios y el factor de
   emisión de la red; las burbujas y el ahorro se recalculan.
6. **5–6. Resultados y flota comercial:** la comparación con los baselines y cómo se aplicaría
   el método a una flota real.

## Datos y licencia

| Fuente | Licencia | Uso |
|---|---|---|
| [Vehicle Energy Dataset (VED)](https://github.com/gsoh/VED), commit `6baa496` (G. S. Oh, D. J. LeBlanc, H. Peng, Universidad de Michigan) | Apache 2.0 | Series por viaje (velocidad cada segundo, GPS, señales del motor y la batería, temperatura exterior); datos fijos de cada auto |
| EPA (fueleconomy.gov, emisiones de un vehículo típico, eGRID2018), EIA (vía FRED), BLS | Datos públicos de EE. UU. | Supuestos del reemplazo eléctrico, cada uno citado |

Noviembre de 2017 a noviembre de 2018: 384 autos (264 a gasolina, 93 híbridos, 24 híbridos
enchufables, 3 eléctricos), 32.552 viajes y 167.954 km tras la desidentificación de los autores.
Archivos fijados a su SHA-256. Fuentes, checksums, física, privacidad y diccionario:
[`data/README.md`](data/README.md). Artículo: Oh, LeBlanc y Peng, *IEEE Transactions on
Intelligent Transportation Systems* (2020), arXiv:1905.02081.

## Enfoque

```mermaid
flowchart LR
  A[Muestras VED<br/>por viaje] --> B[Física por viaje: combustible desde MAF,<br/>energía cinética, ralentí, paradas, temperatura]
  A --> C[Privacidad: recorte de 300 m,<br/>celdas H3 con 5+ viajes y 3+ autos]
  B --> D[LightGBM cuantílico P10/P50/P90<br/>vs promedio del auto y lineal]
  D --> E[Entrena nov-ago, prueba sep-nov;<br/>GroupKFold por auto]
  E --> F[SHAP: ruta, clima,<br/>manejo, vehículo]
  F --> G[A quién capacitar]
  B --> H[Distancia diaria y factor de frío<br/>vs autonomía, precios, CO2 de la red]
  H --> I[Qué autos electrificar]
```

1. **Física** (`physics.py`): combustible por viaje desde el caudal de combustible o, si falta,
   desde el flujo de aire y las correcciones de mezcla (Algoritmo 1 del artículo); energía
   cinética positiva por km con el peso de cada auto; ralentí, paradas, temperatura; filtros de
   calidad.
2. **Privacidad** (`privacy.py`): recorte de 300 m en ambos extremos de cada viaje, celdas H3 de
   resolución 9, publicadas solo con 5 o más viajes de 3 o más autos.
3. **Modelo** (`model.py`): LightGBM cuantílico (P10, P50, P90) de L/100 km; entrena con
   nov-ago y se prueba una vez con sep-nov; GroupKFold por auto para autos no vistos; TreeSHAP del
   P50 agrupado en ruta y tráfico, clima y hora, manejo y vehículo.
4. **Electrificación** (`electrify.py`): porcentaje de días de manejo de cada auto que cubre un
   Nissan Leaf 2018, con un factor de frío medido en los eléctricos de VED; ahorro y CO2 por
   1.000 km y por año.

## Resultados frente al baseline

<!-- results:tables:start -->
### Viajes posteriores de autos conocidos (3.157 viajes, 201 autos, sep-nov 2018)

| Modelo | MAE (L/100 km) | MAPE | Cobertura P10-P90 (meta 80 %) | Ancho del intervalo |
|---|--:|--:|--:|--:|
| **LightGBM cuantílico (P10/P50/P90)** | 0,88 | 10,9 % | 74,1 % | 2,59 |
| LightGBM, intervalo ensanchado en jul-ago (conformal) | 0,88 | 10,9 % | 84,9 % | 3,20 |
| Baseline: promedio del propio auto | 1,42 | 17,0 % | 79,8 % | 4,33 |
| Baseline: lineal (distancia, temperatura, tipo) | 2,03 | 24,8 % | 83,8 % | 7,17 |

### Autos nunca vistos (GroupKFold de 5 por auto, período de entrenamiento)

| Modelo | MAE (L/100 km) | MAPE | Cobertura P10-P90 (meta 80 %) | Ancho del intervalo |
|---|--:|--:|--:|--:|
| **LightGBM cuantílico (P10/P50/P90)** | 1,19 | 13,2 % | 63,3 % | 2,65 |
| Baseline: promedio del tipo de auto | 2,32 | 25,6 % | 79,9 % | 6,98 |
| Baseline: lineal (distancia, temperatura, tipo) | 2,29 | 25,3 % | 79,8 % | 7,17 |

### Reemplazo eléctrico (medianas, supuestos por defecto, distancias escaladas)

| Tipo | Autos | Aptos (95 % de los días) | Ahorro, USD/1.000 km | CO2 evitado, kg/1.000 km | El eléctrico emite más CO2 |
|---|--:|--:|--:|--:|--:|
| Gasolina (ICE) | 165 | 164 | 44,1 | 129,4 | 0 |
| Híbrido (HEV) | 77 | 77 | 7,7 | 5,1 | 34 |
<!-- results:tables:end -->

Reportes completos (en inglés): [`reports/model.md`](reports/model.md),
[`reports/electrification.md`](reports/electrification.md) y la
[ficha del modelo](reports/model_card.md).

**Qué significan las cifras.** El modelo supera al promedio del propio auto porque conoce la ruta,
el clima y el manejo de cada viaje; en autos que nunca vio aún reduce a la mitad el error de los
baselines simples. El intervalo P10-P90 sin ajustar cubría menos viajes de lo prometido (74 %);
ensanchado con un margen calibrado en julio y agosto llega al 85 %. Ese margen se agregó después
de ver el resultado de prueba y se informan ambas cifras.

## Cómo reproducir

```bash
make setup     # Python 3.11/3.12
make data      # descarga VED (~176 MB, checksums) y arma la tabla de viajes (~3 GB extraídos)
make features  # física por viaje y celdas H3 privadas
make train     # modelo cuantílico, baselines y SHAP
make evaluate  # reemplazo eléctrico, tablas de la app y documentos generados
make figures   # gráficos PNG para el README (necesita Chrome o Chromium)
make report    # respaldo estático Quarto en report/_site (necesita Quarto)
make app       # app Streamlit sobre data/app/
make test lint
```

`make all` corre data, features, train y evaluate. Semillas fijas (42).

## Limitaciones, sesgos y ética

- **Autos particulares, una ciudad:** días urbanos cortos y una geocerca en Ann Arbor; faltan los
  viajes fuera de ella, así que el porcentaje de días que cubre un eléctrico es una cota superior.
- **Conductor o auto:** VED no dice quién maneja; el «manejo» se mide por auto y también refleja
  el tráfico. Capacitar requiere datos por conductor y medir antes y después.
- **Distancias recortadas:** la desidentificación quitó cerca del 70 % del kilometraje del
  artículo; el ahorro anual con la distancia observada es un piso, por eso también se da por
  1.000 km.
- **Supuestos:** precios y factores de la red de Michigan en 2018; la autonomía usable y los
  umbrales de decisión son supuestos rotulados, y todos se pueden cambiar en la app.
- **Privacidad:** los recorridos GPS son datos personales aunque estén desidentificados; la app y
  los reportes publican solo celdas H3 agregadas; la tabla de viajes versionada no tiene
  coordenadas, solo fecha y hora.

## Próximos pasos

- Atribución por conductor y prueba antes/después de la capacitación en una flota real.
- Electrificación por ruta para flotas con rutas fijas, más costo total de propiedad.
- Grupos de estilo de manejo (HDBSCAN) para orientar el contenido de la capacitación.

Código bajo [licencia MIT](LICENSE) © Pedro Milla. Los datos conservan su licencia original
(VED: Apache 2.0).
