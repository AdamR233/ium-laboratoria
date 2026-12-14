import os
from pathlib import Path

message = os.getenv("GREETING", "Witaj z app.py (wartosc domyslna z kodu)")
print(message)

output = Path("/data/wynik.txt")
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(message + "\n", encoding="utf-8")
print(f"Zapisano wiadomosc do {output}")
