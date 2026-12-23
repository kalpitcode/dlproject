# Gunicorn reads this file automatically when started from the project folder.
import os

bind = f"0.0.0.0:{os.environ.get('PORT', '7860')}"
# One process, because each would load its own copy of the models and keep its
# own rate limit counts. Threads keep the page responsive during detection.
workers = 1
threads = 8
timeout = 120
