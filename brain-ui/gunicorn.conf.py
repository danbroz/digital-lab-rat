# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Production HTTP serving; PORT is supplied by Cloud Run."""
import os

bind = "0.0.0.0:" + str(int(os.environ.get("PORT", "8080")))
workers = 1
worker_class = "gthread"
threads = 4
# A simulation can consume up to 45 seconds before an export is generated.
timeout = 90
graceful_timeout = 60
keepalive = 5
worker_tmp_dir = "/tmp"
accesslog = "-"
errorlog = "-"
# Report URLs are bearer capabilities; omit paths and query strings in logs.
access_log_format = '%(h)s %(t)s "%(m)s" %(s)s %(b)s %(L)s'
