# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
# Build only from the allowlisted context produced by build_context.py.
FROM python:3.12-slim@sha256:a6e34c598f2467ed0e9a8d349809fcd8b5c603269512df273a0bb1784edc11b1

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080 \
    BRAIN_CHAPTER_DIR=/app/chapters \
    BRAIN_LITERATURE_DIR=/app/literature \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends fonts-dejavu-core fonts-wqy-zenhei \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 workbench \
    && useradd --uid 10001 --gid 10001 --create-home workbench

WORKDIR /app/brain-ui
COPY brain-ui/requirements.txt ./requirements.txt
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY brain-ui/server.py brain-ui/engine.py brain-ui/chapters.py brain-ui/report_store.py brain-ui/definitions.py brain-ui/term_definitions.json brain-ui/dsm.py brain-ui/dsm_categories.json brain-ui/literature.py brain-ui/seo.py brain-ui/gunicorn.conf.py ./
COPY brain-ui/static/index.html brain-ui/static/app.js brain-ui/static/style.css brain-ui/static/favicon.svg brain-ui/static/social-preview.png brain-ui/static/structured-data.json brain-ui/static/robots.txt brain-ui/static/sitemap.xml ./static/
COPY brain-ui/reference.py brain-ui/reference_circuit.py brain-ui/reference_reports.py brain-ui/comparison_reports.py ./
COPY brain-ui/study_timelines.py brain-ui/study_psychiatric.json brain-ui/study_neuro.json brain-ui/study_other.json ./
COPY brain-ui/molecular.py brain-ui/molecular_reports.py ./
COPY brain-ui/molecular_studies/ ./molecular_studies/
COPY brain-ui/molecular_catalog/ ./molecular_catalog/
COPY brain-ui/molecular_binding/ ./molecular_binding/
COPY brain-ui/static/molecular.js brain-ui/static/molecular.css ./static/
COPY brain-ui/static/reference.html brain-ui/static/reference.js brain-ui/static/reference.css brain-ui/static/gray726.png ./static/
COPY brain-ui/static/parameter-help.js brain-ui/static/disorder-report.js brain-ui/static/reference-import.js brain-ui/static/term-help.js brain-ui/static/reference-circuit.js brain-ui/static/reference-circuit.css ./static/
COPY brain-ui/static/model-comparison.js brain-ui/static/model-comparison.css ./static/
COPY brain-ui/static/comparison-time.js brain-ui/static/comparison-time.css ./static/
COPY brain-ui/static/course-figures.js brain-ui/static/home-time.js brain-ui/static/home-time.css ./static/
COPY brain-ui/static/comparison-study.js brain-ui/static/comparison-study.css ./static/
COPY brain-ui/fonts/LICENSE-WenQuanYi.txt brain-ui/fonts/LICENSE-GPL-2.txt ./fonts/
COPY brain-ui/fonts/NotoSansThai-Regular.ttf brain-ui/fonts/NotoSans-Regular.ttf brain-ui/fonts/LICENSE-Noto.txt ./fonts/
COPY LICENSE LICENSING.md /app/
COPY Comp-Neuro-code/ /app/Comp-Neuro-code/
COPY chapters/ /app/chapters/
COPY literature/ /app/literature/
COPY build-manifest.json /app/build-manifest.json

USER 10001:10001
EXPOSE 8080
CMD ["gunicorn", "--config", "gunicorn.conf.py", "server:app"]
