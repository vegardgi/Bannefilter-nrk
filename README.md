# Bannefilter for NRK TV

Lim inn en lenke fra NRK TV, så henter serveren lydsporet, transkriberer det lokalt med
Whisper og finner banneordene fra ordlisten. Når du spiller av, strømmes programmet rett
fra NRK gjennom serveren, og de få bitene (4,8 s) som inneholder banneord får lyden
dempet og erstattet med pip, stillhet eller ditt eget opptak underveis. Videoen er urørt.
Avspilling skjer i nettleseren (Safari anbefales) eller med AirPlay til Apple TV.

**Ingenting av programmet lagres.** Video lagres aldri, og lydsporet ligger bare
midlertidig på disk til transkriberingen er ferdig. Det som blir igjen er tekst:
transkripsjonen og treffene (noen hundre kB), slik at du kan endre ordlisten uten å
transkribere på nytt. Også dette slettes automatisk når programmet ikke er sett på
7 dager (`BANNEFILTER_KEEP_DAYS`, `0` = aldri), og du kan slette det selv i listen.
Avspilling krever derfor nett, akkurat som på tv.nrk.no.

Alt kjører på din egen maskin. Ingen innlogging, ingen betalte tjenester.
Programmer med DRM kan ikke behandles (du får beskjed).

## Installasjon (Mac)

Krever macOS 14 eller nyere. uv henter selv riktig Python-versjon (3.13).

```sh
brew install uv ffmpeg
git clone https://github.com/vegardgi/bannefilter-nrk.git ~/bannefilter-nrk
cd ~/bannefilter-nrk
git checkout claude/adoring-gates-nml0sf
uv sync
```

## Start

Kjør alltid fra prosjektmappen:

```sh
cd ~/bannefilter-nrk
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Åpne <http://localhost:8000> – eller `http://<mac-ens-navn>.local:8000` fra iPhone/iPad
på samme nett.

**AirPlay:** Apple TV henter strømmen selv fra Mac-en, så åpne appen via Mac-ens
nettverksnavn (`http://<mac-ens-navn>.local:8000`, se Systeminnstillinger → Generelt →
Deling), ikke `localhost`. Opptak av egne ord gjøres derimot på `localhost` (se under). Første transkribering laster ned Whisper-modellen (ca. 6 GB for large) og en mindre
modell for finjustering av tidskoder (ca. 1,2 GB).

Opptak av egne erstatningsord krever mikrofontilgang, som nettlesere bare gir på
`localhost` (eller https). Gjør derfor opptak i nettleseren på Mac-en selv.

Data (database med ordliste, transkripsjoner og treff, samt dine opptak) lagres i `./data`. Annen plassering:
`BANNEFILTER_DATA=/sti/til/mappe uv run uvicorn ...`

Endrer du ordlisten eller slår av enkelttreff, trykker du «Bruk endringene» – da brukes den
lagrede transkripsjonen, så det går på sekunder i stedet for å transkribere på nytt.
(Nye banneord i ordlisten får finjustert tidskoden sin; da hentes lyden kort på nytt.)

## Fart: se mens den jobber

Du trenger ikke vente til programmet er ferdig behandlet. Lyden hentes fra NRK på
noen sekunder (parallelt), og transkriberingen går fortløpende i biter. Etter et
par minutter dukker spilleren opp, og den viser hvor langt behandlingen har kommet
og om du kan starte med en gang eller bør vente litt for å slippe stopp.

På Mac med Apple Silicon brukes **MLX** (Apples GPU-rammeverk) automatisk, som er
mange ganger raskere enn CPU. Første gang konverteres NB-Whisper verbatim til
MLX-format (et par minutter, lagres i `~/.cache/bannefilter/mlx`). Modellene lastes
i bakgrunnen når serveren starter, så start den gjerne litt før du skal se.

## Modellvalg

Standard er `NbAiLab/nb-whisper-large-verbatim` (NB-Whisper fra Nasjonalbiblioteket,
«verbatim» beholder banning og muntlig språk). Velg en annen med `BANNEFILTER_MODEL`,
f.eks. `NbAiLab/nb-whisper-medium-verbatim` (raskere, litt mindre treffsikker).

Andre innstillinger:

| Variabel | Standard | Betydning |
|---|---|---|
| `BANNEFILTER_BACKEND` | `auto` | `mlx` (Apple-GPU) eller `cpu` (faster-whisper) |
| `BANNEFILTER_BEAM` | `1` | Beam-størrelse på CPU (`5` er litt grundigere, ca. 40 % tregere) |
| `BANNEFILTER_KEEP_DAYS` | `7` | Slett programmer som ikke er sett på så mange dager (`0` = aldri) |
| `BANNEFILTER_DATA` | `./data` | Hvor database og opptak lagres |

## Tester

```sh
uv run pytest
```
