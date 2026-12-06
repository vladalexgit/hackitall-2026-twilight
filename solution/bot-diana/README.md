# Spice Rush – bot de competiție

Bot complet autonom pentru Spice Rush (HackITall 2026): licitează magazine, semnează contracte de
aprovizionare, setează prețuri și se reface singur după deconectări sau reporniri.
Python 3.9+ fără nicio dependență externă (doar biblioteca standard).

## Pornire în ziua competiției

```bash
python3 solution/bot.py --server https://<server> --api-key <CHEIA_ECHIPEI> --playing-ticks <N>
```

- `--playing-ticks N` – numărul de tick-uri al fazei PLAYING, **dacă organizatorii îl anunță**.
  Serverul nu îl publică. Fără el, botul îl deduce (limita de durată a contractelor = 10% din joc)
  imediat ce începe PLAYING și îl memorează în `learned.json` pentru rundele următoare; în licitația
  primei runde folosește `--default-ticks` (implicit 300).
- Serverul și cheia pot veni și din variabilele `SPICE_SERVER` / `SPICE_API_KEY`.
- Porniți botul **înainte de licitație** și lăsați-l să ruleze: același proces joacă toate cele trei
  runde (FINISHED → LOBBY → AUCTION → PLAYING) fără intervenție.
- Dacă procesul moare, reporniți-l cu aceeași comandă: își reconstruiește starea din server
  (magazine, stocuri, contracte, sold) și continuă din tick-ul curent.
- Jurnal: `solution/logs/bot-<timp>-<pid>.log` (DEBUG) plus o linie de stare pe tick în consolă.
- Un singur proces per cheie de echipă (două procese s-ar supralicita între ele).

## Cum câștigă

Scor = bani + stoc × cel mai mic preț de furnizor + valoarea de rambursare a contractelor.
Echipa fără niciun magazin este descalificată în rundă (DNQ), deci prima regulă este: **cel puțin un
magazin, mereu**.

### Licitație (`spice/auction.py`)
- Fiecare magazin este evaluat din modelul economic al serverului: profit/tick estimat × tick-uri rămase.
- Limita de ofertă `W` = min(buget, θ·valoare − valoarea opțiunii de a aștepta un magazin viitor).
  Magazinele pe care rivalii nu le mai pot absorbi (plafon de magazine, bani) sunt considerate aproape
  gratuite, deci botul nu supraplătește devreme.
- Nivelul pieței se învață din rundele închise (medie exponențială a prețurilor de adjudecare).
- Ofertele se trimit târziu (trei „focuri” înainte de termen, calibrate cu ceasul serverului și RTT),
  ca rivalii să nu aibă timp de răspuns; escaladare geometrică față de prețul afișat, niciodată peste `W`.
- Soldurile rivalilor sunt publice (`/leaderboard`): când se poate, oferta „blochează” runda (egală cu
  banii celui mai bogat rival eligibil).
- Protecție DNQ: cu cât rămân mai puține runde și botul nu are niciun magazin, cu atât urcă limita,
  până la tot soldul.
- Se păstrează capital de lucru pentru primele contracte.
- Funcționează și în modul `ZONE_PARALLEL` (mai multe runde deschise simultan).

### Aprovizionare (`spice/trader.py`)
- Contract semnat la tick `t` → activ la `t+1`, livrează din `t+2`. Botul comandă pentru cererea
  estimată la prețul optim, cu o rezervă de 12%, în limita raftului.
- **Trucul de anulare**: un contract anulat cu un tick înainte de final recuperează 1,6 tick-uri de
  cost în schimbul ultimei livrări → cost unitar (d−1,6)/(d−2) față de d/(d−1). Botul o face doar
  când stocul rămas acoperă cererea.
- Contractele nu depășesc sfârșitul jocului; la final nu rămâne stoc nevândut plătit scump.
- Furnizorul cel mai ieftin primul, comenzi împărțite pe capacitatea liberă; primă mică de preț când
  capacitatea e disputată (activarea se face în ordinea prețului oferit). Contractele rămase în coadă
  sunt anulate la timp (o coadă expirată valorează zero).
- Dacă jocul are altă lungime decât cea presupusă, limita de durată este redescoperită din mesajul
  de eroare al serverului, fără cost.

### Prețuri
- Căutare pe prețuri întregi care maximizează venit + valoarea stocului reportat + valoarea
  variației de rating (ratingul aduce clienți în toate tick-urile rămase).
- Prețul mediu al rivalilor din zonă este dedus din variația propriului rating.
- Parametrii cererii (cerere/client, elasticitate) sunt re-estimați din vânzările reale.
- Raft gol → preț maxim (cerere 0), ca să nu existe penalizare de rating pentru lipsă de stoc.

### Robustețe (`spice/api.py`, `bot.py`)
- Conexiuni keep-alive, reîncercări pentru citiri; scrierile se reîncearcă doar dacă sigur nu au
  ajuns la server (nicio ofertă sau comandă dublă).
- Flux SSE cu reconectare și buget de reconectări; dacă fluxul tace, botul trece pe interogare periodică.
- Tot ce ține de timp folosește ceas monoton; sincronizare cu ceasul serverului din antetul `Date`.
- Fiecare tick verifică starea reală (stoc, sold, contracte) față de predicție și se corectează.

## Parametri

Valorile implicite sunt cele din manual (cerere/client 1,5; k 3; țintă 0,8; +0,02 / −0,05; scală 0,05;
penalizare anulare 20%). Dacă organizatorii anunță altele, există opțiuni: `--demand-per-customer`,
`--elasticity-k`, `--cancel-penalty`, `--contract-fraction`, `--fulfil-target`, `--fulfil-reward`,
`--stockout-penalty`, `--rating-scale`, `--min-rating`, `--max-rating`. `--lock-params` oprește
re-estimarea automată. Vezi `python3 solution/bot.py --help`.

## Test local

```bash
# server local (profilul local, port 8080) – vezi SpiceRush/README.md
python3 solution/tools/run_match.py --server http://localhost:8080 \
    --bots "mine,ref,rival:allin,rival:steady,rival:sniper,rival:dumper" \
    --ticks 60 --tick-ms 500 --auction-secs 3 --playbot <cale/playbot>
```

`tools/run_match.py` creează jocul prin API-ul de admin, pornește boții și afișează clasamentul;
`tools/rival.py` conține adversari de antrenament. Atenție: scriptul anulează jocul activ și resetează
serverul local.

## Structură

| Fișier | Rol |
|---|---|
| `bot.py` | bucla principală, fazele jocului, recuperare |
| `spice/api.py` | client HTTP, SSE, sincronizare de ceas |
| `spice/world.py` | modelul economic (cerere, rating, rambursări) |
| `spice/auction.py` | strategia de licitație |
| `spice/trader.py` | contracte, prețuri, învățare |
