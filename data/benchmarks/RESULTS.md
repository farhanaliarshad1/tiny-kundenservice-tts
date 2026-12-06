# Benchmark results (measured by `scripts/04_benchmark_eval.py`)

- Machine: AMD Ryzen 7 7435HS, Windows 11 (build 26300), Python 3.11.9, onnxruntime 1.32.0
- Generated: 2026-12-06 19:26
- Sentences: 100 held-out customer-service sentences (`data/raw/heldout_cs.csv`) + 100 hard cases (`data/raw/hard_cases.csv`), raw text through the production normalizer.
- Speed = total audio duration / total pure ONNX inference time (the `X-Real-Time-Factor` header); text normalization and phonemization are excluded and listed separately.
- 1 thread: `intra_op_num_threads=1`, process pinned to one logical core. 4 threads: `intra_op_num_threads=4`.
- WER: faster-whisper `small` (int8, CPU), normalizer-aware scoring from Session 2; "OK" = sentence WER <= 10 %.

| Configuration | Model | Size (MB) | 1 thread | 4 threads | Median ms (4 thr.) | Held-out WER | Hard WER | Hard OK |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| piper-thorsten | de_DE-thorsten-medium | 63.2 | 12.3x | 22.8x | 208.7 | 3.84 % | 5.26 % | 76/100 |
| piper-kerstin | de_DE-kerstin-low | 63.1 | 16.3x | 31.4x | 162.8 | 6.04 % | 10.61 % | 59/100 |
| tiny-M2 | tiny_kundenservice M2 | 21.4 | 64.3x | 107.0x | 38.8 | 2.26 % | 4.01 % | 84/100 |
| tiny-F2 | tiny_kundenservice F2 | 21.4 | 63.6x | 106.8x | 39.2 | 2.16 % | 3.43 % | 89/100 |
| tiny-M2+vocos | tiny_kundenservice M2 | 38.0 | 26.9x | 54.8x | 79.7 | 2.06 % | 3.36 % | 85/100 |
| tiny-F2+vocos | tiny_kundenservice F2 | 38.0 | 24.2x | 54.2x | 80.9 | 2.64 % | 3.67 % | 86/100 |

Front end (normalizer + phonemizer/G2P), mean per sentence at 4 threads: piper-thorsten 1.6 ms, piper-kerstin 1.5 ms, tiny-M2 10.0 ms, tiny-F2 1.2 ms, tiny-M2+vocos 1.2 ms, tiny-F2+vocos 1.2 ms.

<details><summary>tiny-M2+vocos: 15 hard cases over 10 % WER (mixed 5, email 3, ticket 2, order 1, price 1, percent 1, url 1, phone 1)</summary>

| id | WER | reference | Whisper heard |
|---|---:|---|---|
| hard001 | 11 % | Retoure drei Millionen siebenhunderteinundvierzigtausendeinhundertsiebzig über achtundzwanzig Euro fünfzig ist am achtzehnten April eingegangen, Infos unter we we we Punkt beispiel Bindestrich shop Punkt de e Schrägstrich termin. | Riture 3.741.178 über 28,50 Euro ist am 18. April eingegangen. Infos unter www.beispielbindestrichshop.de Schreckstrichtermin |
| hard002 | 17 % | Antworten Sie einfach auf kundenservice ät mein Bindestrich kundenkonto Punkt de e. | Antworten Sie einfach auf kundenserviceetmain-kundenkonto.de |
| hard010 | 41 % | Am dritten November um zwölf Uhr fünfzehn wurden zweihunderteinundsiebzig Euro neunundvierzig von Konto eine Million achthunderteinstausendsechshundertsiebenundsiebzig gebucht. | Am 3. November um 12.15 Uhr wurden 271,49 Euro von Konto eine Million 800,000 CK 177 gebucht. |
| hard012 | 14 % | Betroffen ist die Order be e, zwei null zwei fünf, neun neun drei null. | Betroffen ist die Order BE-2020-259930. |
| hard027 | 17 % | Der Artikel ist von siebenhunderteinundneunzig Euro neun auf achthundertsechzig Euro neun reduziert. | Der Artikel ist von 791,9 auf 860,9 reduziert. |
| hard029 | 11 % | Mit dem Code sparen Sie zwanzig Prozent auf alles. | Mit dem Coach sparen Sie 20% auf alles. |
| hard043 | 16 % | Retoure sechs Millionen neunhundertachtundachtzigtausendsiebenhundertvierzehn über eintausenddreihundertdreiundfünfzig Euro dreiundzwanzig ist am einundzwanzigsten Januar eingegangen, Infos unter we we we Punkt musterhandel Punkt de e Schrägstrich termin. | Riture 6.988.714 über 1.353.23 ist am 21. Januar eingegangen. Infos unter www.musterhandel.de Schreckstrichtermin |
| hard046 | 44 % | Ihre Fallnummer ist sechs eins eins neun fünf acht. | Ihre Fallnummer ist 6.1.1958. |
| hard050 | 12 % | Ticket Nummer neun acht drei null neun sieben: Rückruf am Freitag um siebzehn Uhr fünfundvierzig unter null vier null, fünf sechs sieben zwei vier acht vier. | Ticket Nummer 983097, Rückruf am Freitag um 17.45 Uhr unter 040 5672484. |
| hard060 | 22 % | Vorgang sieben sieben fünf sieben sieben wurde soeben aktualisiert. | Vorgang 7.7.5.7.7. wurde so eben aktualisiert. |
| hard062 | 17 % | Antworten Sie einfach auf service ät beispiel Bindestrich shop Punkt de e. | Antworten Sie einfach auf service-etb-shop.de. |
| hard065 | 12 % | Alle Details stehen auf we we we Punkt service Bindestrich beispiel Punkt de e Schrägstrich tracking. | Alle Details stehen auf www.servicebindestrich.de-tracking. |
| hard067 | 11 % | Retoure neun Millionen zweihundertachtundsechzigtausendeinhunderteinunddreißig über eintausendsiebenhundertneunzig Euro neunundvierzig ist am neunten März eingegangen, Infos unter we we we Punkt mein Bindestrich kundenkonto Punkt de e Schrägstrich hilfe. | Retoure 9.268.131 über 1.799.49 ist am 9. März eingegangen. Infos unter www.meinbindestrichkundenkonto.de |
| hard074 | 31 % | Unsere Notfallnummer lautet null acht neun, zwei sechs sieben sieben neun eins zwei. | Unsere Notfallnummer lautet 089-2677912. |
| hard084 | 15 % | Die Bestätigung ging an support ät beispiel Bindestrich shop Punkt de e raus. | Die Bestätigung ging an support.ed-shop.de raus. |

</details>

<details><summary>tiny-F2+vocos: 14 hard cases over 10 % WER (mixed 3, url 2, percent 2, ticket 2, email 2, price 1, phone 1, order 1)</summary>

| id | WER | reference | Whisper heard |
|---|---:|---|---|
| hard009 | 11 % | Öffnen Sie bitte we we we Punkt beispiel Bindestrich shop Punkt de e Schrägstrich termin in Ihrem Browser. | Öffnen Sie bitte www.beispielbinde-shop.de-termin in Ihrem Browser. |
| hard010 | 41 % | Am dritten November um zwölf Uhr fünfzehn wurden zweihunderteinundsiebzig Euro neunundvierzig von Konto eine Million achthunderteinstausendsechshundertsiebenundsiebzig gebucht. | Am 3. November um 12.15 Uhr wurden 271,49 Euro von Konto eine Million 800,000 CK 177 gebucht. |
| hard027 | 17 % | Der Artikel ist von siebenhunderteinundneunzig Euro neun auf achthundertsechzig Euro neun reduziert. | Der Artikel ist von 791,9 auf 860,9 reduziert. |
| hard029 | 11 % | Mit dem Code sparen Sie zwanzig Prozent auf alles. | Mit dem Coach sparen Sie 20% auf alles. |
| hard037 | 25 % | Alle Details stehen auf we we we Punkt beispiel Bindestrich shop Punkt de e Schrägstrich hilfe. | Alle Details stehen auf www.beispielbinderstrichshop.de-hilfe. |
| hard042 | 11 % | Mit dem Code sparen Sie fünfzig Prozent auf alles. | Mit dem Coach sparen Sie 50 Prozent auf alles. |
| hard046 | 44 % | Ihre Fallnummer ist sechs eins eins neun fünf acht. | Ihre Fallnummer ist 6.1.1958. |
| hard060 | 11 % | Vorgang sieben sieben fünf sieben sieben wurde soeben aktualisiert. | Vorgang 7.7.5.7.7. wurde soeben aktualisiert. |
| hard062 | 17 % | Antworten Sie einfach auf service ät beispiel Bindestrich shop Punkt de e. | Antworten Sie einfach auf service-ad-shop.de. |
| hard067 | 15 % | Retoure neun Millionen zweihundertachtundsechzigtausendeinhunderteinunddreißig über eintausendsiebenhundertneunzig Euro neunundvierzig ist am neunten März eingegangen, Infos unter we we we Punkt mein Bindestrich kundenkonto Punkt de e Schrägstrich hilfe. | Riture 9.268.131 über 1.799.49 ist am 9. März eingegangen. Infos unter www.meinbindestrichkundenkonto.de |
| hard074 | 31 % | Unsere Notfallnummer lautet null acht neun, zwei sechs sieben sieben neun eins zwei. | Unsere Notfallnummer lautet 089-2677912. |
| hard084 | 15 % | Die Bestätigung ging an support ät beispiel Bindestrich shop Punkt de e raus. | Die Bestätigung ging an Support at Beispiel binde Strich shop.de raus. |
| hard088 | 41 % | Am dreiundzwanzigsten Mai zweitausendsiebenundzwanzig um vierzehn Uhr wurden einhundertdreiundachtzig Euro neunzig von Konto acht Millionen einhundertneunundvierzigtausendeinhundertdreiundsiebzig gebucht. | Am 23. Mai 2027 um 14 Uhr wurden 183,90 Euro von Konto 8,149.000 endein 173 gebucht. |
| hard091 | 27 % | Gemeint ist Auftrag zwei eins zwei vier, vier eins fünf, richtig? | Gemeint ist Auftrag 2124, 415, richtig? |

</details>

<details><summary>tiny-M2: 16 hard cases over 10 % WER (mixed 7, email 3, ticket 2, url 2, price 1, phone 1)</summary>

| id | WER | reference | Whisper heard |
|---|---:|---|---|
| hard001 | 11 % | Retoure drei Millionen siebenhunderteinundvierzigtausendeinhundertsiebzig über achtundzwanzig Euro fünfzig ist am achtzehnten April eingegangen, Infos unter we we we Punkt beispiel Bindestrich shop Punkt de e Schrägstrich termin. | Riture 3.741.178 über 28,50 Euro ist am 18. April eingegangen. Infos unter www.beispielbindestrichshop.de Schreckstrichtermin |
| hard010 | 41 % | Am dritten November um zwölf Uhr fünfzehn wurden zweihunderteinundsiebzig Euro neunundvierzig von Konto eine Million achthunderteinstausendsechshundertsiebenundsiebzig gebucht. | Am 3. November um 12.15 Uhr wurden 271,49 Euro von Konto eine Million 800,000 CK 177 gebucht. |
| hard027 | 17 % | Der Artikel ist von siebenhunderteinundneunzig Euro neun auf achthundertsechzig Euro neun reduziert. | Der Artikel ist von 791,9 auf 860,9 reduziert. |
| hard043 | 16 % | Retoure sechs Millionen neunhundertachtundachtzigtausendsiebenhundertvierzehn über eintausenddreihundertdreiundfünfzig Euro dreiundzwanzig ist am einundzwanzigsten Januar eingegangen, Infos unter we we we Punkt musterhandel Punkt de e Schrägstrich termin. | Riture 6.988.714 über 1.353.23 ist am 21. Januar eingegangen. Infos unter www.musterhandel.de Schreckstrichtermin |
| hard046 | 56 % | Ihre Fallnummer ist sechs eins eins neun fünf acht. | Ihre Fallnummer ist 6.119.58 |
| hard050 | 12 % | Ticket Nummer neun acht drei null neun sieben: Rückruf am Freitag um siebzehn Uhr fünfundvierzig unter null vier null, fünf sechs sieben zwei vier acht vier. | Ticket Nummer 983097, Rückruf am Freitag um 17.45 Uhr unter 040 5672484. |
| hard060 | 22 % | Vorgang sieben sieben fünf sieben sieben wurde soeben aktualisiert. | Vorgang 7.7.5.7.7. wurde so eben aktualisiert. |
| hard062 | 17 % | Antworten Sie einfach auf service ät beispiel Bindestrich shop Punkt de e. | Antworten Sie einfach auf service-add-shop.de. |
| hard064 | 30 % | Antworten Sie einfach auf hilfe ät musterhandel Punkt de e. | Antworten Sie einfach auf hilfeetmusterhandel.de |
| hard065 | 12 % | Alle Details stehen auf we we we Punkt service Bindestrich beispiel Punkt de e Schrägstrich tracking. | Alle Details stehen auf www.ServiceBindestrich.de-Tracking. |
| hard067 | 26 % | Retoure neun Millionen zweihundertachtundsechzigtausendeinhunderteinunddreißig über eintausendsiebenhundertneunzig Euro neunundvierzig ist am neunten März eingegangen, Infos unter we we we Punkt mein Bindestrich kundenkonto Punkt de e Schrägstrich hilfe. | Riture 9.268. Tauusend 131 über 1.799.49 ist am 9. März eingegangen. Infos unter www.meinbindestrichkundenkonto.de Schreckstrichhilfe |
| hard074 | 31 % | Unsere Notfallnummer lautet null acht neun, zwei sechs sieben sieben neun eins zwei. | Unsere Notfallnummer lautet 089-2677912. |
| hard084 | 15 % | Die Bestätigung ging an support ät beispiel Bindestrich shop Punkt de e raus. | Die Bestätigung ging an support.ed-shop.de raus. |
| hard088 | 24 % | Am dreiundzwanzigsten Mai zweitausendsiebenundzwanzig um vierzehn Uhr wurden einhundertdreiundachtzig Euro neunzig von Konto acht Millionen einhundertneunundvierzigtausendeinhundertdreiundsiebzig gebucht. | Am 23. Mai 2027 um 14 Uhr wurden 183,90 Euro von Konto 8 Millionen 149 Tause Ent 173 gebucht. |
| hard092 | 11 % | Öffnen Sie bitte we we we Punkt beispiel Bindestrich shop Punkt de e Schrägstrich rechnungen in Ihrem Browser. | Öffnen Sie bitte www.beispielbindestrichshop.de Schreckstrichrechnungen in Ihrem Browser. |
| hard095 | 12 % | Am einundzwanzigsten Dezember um neun Uhr zwanzig wurden fünfzehn Euro von Konto fünf Millionen fünfhundertvierundvierzigtausendfünfhundertzweiundachtzig gebucht. | Am 21. Dezember um 9 Uhr 20 wurden 15 Euro von Konto 5 Millionen 544 582 gebucht. |

</details>

<details><summary>tiny-F2: 11 hard cases over 10 % WER (mixed 3, email 2, order 1, price 1, percent 1, ticket 1, phone 1, date 1)</summary>

| id | WER | reference | Whisper heard |
|---|---:|---|---|
| hard010 | 41 % | Am dritten November um zwölf Uhr fünfzehn wurden zweihunderteinundsiebzig Euro neunundvierzig von Konto eine Million achthunderteinstausendsechshundertsiebenundsiebzig gebucht. | Am 3. November um 12.15 Uhr wurden 271,49 Euro von Konto eine Million 800,000 CK 177 gebucht. |
| hard012 | 14 % | Betroffen ist die Order be e, zwei null zwei fünf, neun neun drei null. | Betroffen ist die Order BE-2020259930. |
| hard027 | 17 % | Der Artikel ist von siebenhunderteinundneunzig Euro neun auf achthundertsechzig Euro neun reduziert. | Der Artikel ist von 791,9 auf 860,9 reduziert. |
| hard042 | 11 % | Mit dem Code sparen Sie fünfzig Prozent auf alles. | Mit dem Coach sparen sie 50 Prozent auf alles. |
| hard046 | 44 % | Ihre Fallnummer ist sechs eins eins neun fünf acht. | Ihre Fallnummer ist 6.1.1958. |
| hard062 | 25 % | Antworten Sie einfach auf service ät beispiel Bindestrich shop Punkt de e. | Antworten Sie einfach auf service-at-shop.de. |
| hard067 | 15 % | Retoure neun Millionen zweihundertachtundsechzigtausendeinhunderteinunddreißig über eintausendsiebenhundertneunzig Euro neunundvierzig ist am neunten März eingegangen, Infos unter we we we Punkt mein Bindestrich kundenkonto Punkt de e Schrägstrich hilfe. | Riture 9.268.131 über 1.799.49 ist am 9. März eingegangen. Infos unter www.meinbindestrichkundenkonto.de |
| hard074 | 31 % | Unsere Notfallnummer lautet null acht neun, zwei sechs sieben sieben neun eins zwei. | Unsere Notfallnummer lautet 089-2677912. |
| hard082 | 18 % | Ihr Abo beginnt am zehnten März und endet am zweiten Februar. | Ihr Abo beginnt am 10 März und endet am 2 Februar. |
| hard084 | 23 % | Die Bestätigung ging an support ät beispiel Bindestrich shop Punkt de e raus. | Die Bestätigung ging an support.at-shop.de raus. |
| hard088 | 41 % | Am dreiundzwanzigsten Mai zweitausendsiebenundzwanzig um vierzehn Uhr wurden einhundertdreiundachtzig Euro neunzig von Konto acht Millionen einhundertneunundvierzigtausendeinhundertdreiundsiebzig gebucht. | Am 23. Mai 2027 um 14 Uhr wurden 183,90 Euro von Konto 8,149.000 enden 173 gebucht. |

</details>
