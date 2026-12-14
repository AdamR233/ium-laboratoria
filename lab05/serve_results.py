import socket
import time
from functools import partial
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

RESULTS_DIR = "/results"
RESULTS_FILE = Path(RESULTS_DIR) / "wyniki.txt"

# Sprawdzenie, czy usługa train jest widoczna po nazwie w sieci compose
for _ in range(30):
    try:
        address = socket.gethostbyname("train")
        print(f"Usluga train widoczna w sieci pod adresem {address}", flush=True)
        break
    except socket.gaierror:
        print("Usluga train jeszcze niewidoczna, czekam...", flush=True)
        time.sleep(1)

while not RESULTS_FILE.exists():
    print("Czekam na plik z wynikami treningu...", flush=True)
    time.sleep(2)

print(RESULTS_FILE.read_text(encoding="utf-8"), flush=True)
print("Serwer z wynikami dziala na porcie 8000", flush=True)
handler = partial(SimpleHTTPRequestHandler, directory=RESULTS_DIR)
HTTPServer(("", 8000), handler).serve_forever()
