# Despliegue, figuras y GIF de la demo

La app nunca entrena: lee `data/app/` (0,66 MB, escrito por `make evaluate`). La interfaz está
en español.

## 1. Streamlit Community Cloud (app en vivo)

1. Entra a <https://share.streamlit.io> con la cuenta de GitHub dueña del repositorio.
2. **Create app** → **Deploy a public app from GitHub**:
   - Repository: `[GITHUB_USER]/fleet-energy-efficiency`, branch `main`.
   - Main file path: `app/streamlit_app.py`.
   - App URL: un subdominio corto, por ejemplo `energylens`.
   - **Advanced settings** → Python **3.12**. No se necesitan secretos (el mapa base de CARTO no
     pide token).
3. **Deploy.** La instalación usa `requirements.txt` (sin las librerías del pipeline).
4. Revisa que se vean el aviso, el mapa con calles y las seis secciones, y copia la URL en
   `DEMO_URL_P08` del `profile.yaml` del espacio de trabajo.

## 2. GitHub Pages (respaldo estático con Quarto)

1. **Settings** → **Pages** → Source: **GitHub Actions**. Con `gh`:
   `gh api -X POST repos/[GITHUB_USER]/fleet-energy-efficiency/pages -f build_type=workflow`.
2. **Actions** → **Pages (static Quarto report)** → **Run workflow** (también corre en cada push
   a `main` que cambie `data/app/`, el paquete o el script del reporte).
3. Abre `https://[GITHUB_USER].github.io/fleet-energy-efficiency/`.

En local: `make report` y sirve `report/_site` con `python -m http.server -d report/_site`.

## 3. Figuras

`make figures` exporta cinco gráficos de la app a `reports/figures/*.png` con el mismo código de
la app. Necesita kaleido (incluido en `make setup`), Chrome o Chromium, y red para las teselas del
mapa. Para copiarlas al sitio:

```bash
.venv/Scripts/python -m energylens.figures --copy-to ../portfolio-site/proyectos/img/energylens
```

## 4. GIF de la demo (`reports/figures/demo.gif`)

Graba unos 20 segundos de la app local (`make app`) a 1280 x 720 con ScreenToGif:

1. El aviso y la guía rápida (2 s).
2. **1. Dónde se gasta más:** el mapa; cambia a «Tiempo en ralentí».
3. **2. Por qué este viaje:** elige otro viaje y pasa a «Por variable».
4. **3. A quién capacitar:** el gráfico de puntos.
5. **4. Qué autos electrificar:** baja la autonomía a 120 km y sube los km por año.

Exporta a 10–12 cuadros por segundo y 960 px de ancho, bajo 5 MB.
