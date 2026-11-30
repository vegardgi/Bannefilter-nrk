# Bannefilter for NRK TV

Lim inn en lenke fra NRK TV, så laster serveren ned programmet, transkriberer det
lokalt med Whisper, finner banneordene fra ordlisten og lager en ny versjon der de
er dempet og erstattet med pip, stillhet eller ditt eget opptak. Videoen er urørt.
Ferdige programmer kan spilles av i nettleseren eller sendes til Apple TV med AirPlay fra Safari.

Alt kjører på din egen maskin. Ingen innlogging, ingen betalte tjenester.
Programmer med DRM kan ikke behandles (du får beskjed).

## Installasjon (Mac)

```sh
brew install uv ffmpeg
git clone <repo-url> bannefilter-nrk
cd bannefilter-nrk
uv sync
```

## Start

```sh
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Åpne <http://localhost:8000> – eller `http://<mac-ens-navn>.local:8000` fra iPhone/iPad
på samme nett. Første transkribering laster ned Whisper-modellen (ca. 6 GB for large) og en mindre
modell for finjustering av tidskoder (ca. 1,2 GB).

Opptak av egne erstatningsord krever mikrofontilgang, som nettlesere bare gir på
`localhost` (eller https). Gjør derfor opptak i nettleseren på Mac-en selv.

Data (database, nedlastede programmer, opptak) lagres i `./data`. Annen plassering:
`BANNEFILTER_DATA=/sti/til/mappe uv run uvicorn ...`

Endrer du ordlisten eller slår av enkelttreff, trykker du «Bygg på nytt» – da brukes den
lagrede transkripsjonen, så det går på sekunder i stedet for å transkribere på nytt.

## Modellvalg

Standard er `NbAiLab/nb-whisper-large-verbatim` (NB-Whisper fra Nasjonalbiblioteket,
«verbatim» beholder banning og muntlig språk). Den er mest treffsikker, men treg på CPU
– målt til ca. 2× sanntid på 4 CPU-kjerner (44 min program på ca. 20 min). Velg en mindre modell med
miljøvariabelen `BANNEFILTER_MODEL`:

| Modell | Fart | Treffsikkerhet |
|---|---|---|
| `NbAiLab/nb-whisper-large-verbatim` (standard) | treg | best |
| `NbAiLab/nb-whisper-medium-verbatim` | ca. 2× raskere | god |
| `NbAiLab/nb-whisper-small-verbatim` | ca. 5× raskere | grei |

```sh
BANNEFILTER_MODEL=NbAiLab/nb-whisper-medium-verbatim uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
```

`BANNEFILTER_MODEL` kan også peke på en lokal mappe med en CTranslate2-modell.
Andre innstillinger: `BANNEFILTER_COMPUTE` (standard `int8`), `BANNEFILTER_THREADS`
(antall CPU-tråder, `0` = alle). faster-whisper bruker CPU på Mac (ikke GPU).

## Tester

```sh
uv run pytest
```
