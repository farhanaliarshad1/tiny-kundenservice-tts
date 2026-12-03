"""Session 2 / Milestone 2: build the German text sets for teacher synthesis.

Writes (data/raw/):
  train_sentences.csv  ~4,500 sentences: >= 1,800 customer-service ("cs") sentences from
                       hand-written frames with slot values, plus ~2,700 broad German
                       sentences from the Mozilla Common Voice sentence collector (CC0).
                       Columns: id, split (train/val), category, source, license, text_raw, text
                       (text = normalize_de(text_raw), the exact string the teacher reads).
  hard_cases.csv       100 held-out edge cases (numbers, prices, dates, times, phone
                       numbers, codes, email, URL, abbreviations). Separate frames and a
                       separate random seed; checked for zero overlap with train/val.
  text_stats.json      counts per category and the overlap check result.

The CS frames below were written for this project (Sie-form, fictional names and
domains such as beispiel-shop.de; no real companies or people).

Usage:
  .venv\\Scripts\\python scripts\\01_generate_text.py [--cs 1850] [--broad 2700] [--seed 2026]
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.phonemizer_worker import normalize_de  # noqa: E402

RAW = ROOT / "data" / "raw"
CV_FILE = RAW / "sources" / "cv_de_sentence-collector.txt"
CV_URL = ("https://github.com/common-voice/common-voice/blob/3acf94e65c97ea1409a070ade72f379e7caea7da/"
          "server/data/de/sentence-collector.txt")
LEFTOVER = re.compile(r"[\d€%#@/&+=_<>|\[\]{}*~^$§]")

# ---------------------------------------------------------------------------
# Slot values (fictional)
# ---------------------------------------------------------------------------
AGENTS = ["Lena", "Jonas", "Sarah", "Tobias", "Miriam", "Felix", "Anna", "David", "Julia",
          "Lukas", "Katharina", "Moritz", "Laura", "Niklas", "Sophie", "Elias"]
SURNAMES = ["Becker", "Schneider", "Wagner", "Hoffmann", "Schulz", "Koch", "Richter", "Klein",
            "Wolf", "Neumann", "Schwarz", "Zimmermann", "Krüger", "Hartmann", "Lange", "Werner",
            "Krause", "Lehmann", "Schmitt", "Braun", "Vogel", "Fuchs", "Keller", "Frank"]
# (nominative, accusative, dative) noun phrases
PRODUCTS = [
    ("die Kaffeemaschine", "die Kaffeemaschine", "der Kaffeemaschine"),
    ("der Staubsauger", "den Staubsauger", "dem Staubsauger"),
    ("das Tablet", "das Tablet", "dem Tablet"),
    ("die Winterjacke", "die Winterjacke", "der Winterjacke"),
    ("der Bürostuhl", "den Bürostuhl", "dem Bürostuhl"),
    ("die Kopfhörer", "die Kopfhörer", "den Kopfhörern"),
    ("das Smartphone", "das Smartphone", "dem Smartphone"),
    ("die Bettwäsche", "die Bettwäsche", "der Bettwäsche"),
    ("der Rucksack", "den Rucksack", "dem Rucksack"),
    ("die Waschmaschine", "die Waschmaschine", "der Waschmaschine"),
    ("das Fahrradschloss", "das Fahrradschloss", "dem Fahrradschloss"),
    ("die Laufschuhe", "die Laufschuhe", "den Laufschuhen"),
    ("der Wasserkocher", "den Wasserkocher", "dem Wasserkocher"),
    ("die Schreibtischlampe", "die Schreibtischlampe", "der Schreibtischlampe"),
    ("das Gartenset", "das Gartenset", "dem Gartenset"),
    ("der Drucker", "den Drucker", "dem Drucker"),
    ("die Matratze", "die Matratze", "der Matratze"),
    ("das Kinderfahrrad", "das Kinderfahrrad", "dem Kinderfahrrad"),
]
WEEKDAYS = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag"]
MONTHS = ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September",
          "Oktober", "November", "Dezember"]
DOMAINS = ["beispiel-shop.de", "musterhandel.de", "mein-kundenkonto.de", "service-beispiel.de"]
MAIL_USERS = ["service", "kundenservice", "retoure", "rechnung", "support", "hilfe"]
URL_PATHS = ["retoure", "tracking", "konto", "hilfe", "rechnungen", "termin"]
DEPARTMENTS = ["der Buchhaltung", "der Technik", "der Versandabteilung", "der Reklamationsabteilung",
               "meiner Teamleitung", "dem Fachbereich Rechnungen", "der Vertragsabteilung"]
PAYMENTS = ["per PayPal", "per Kreditkarte", "per Lastschrift", "auf Rechnung", "per Überweisung"]


class Slots:
    def __init__(self, rng: random.Random):
        self.r = rng

    def agent(self): return self.r.choice(AGENTS)
    def name(self): return f"{self.r.choice(['Frau', 'Herr'])} {self.r.choice(SURNAMES)}"
    def prod(self): return self.r.choice(PRODUCTS)
    def weekday(self): return self.r.choice(WEEKDAYS)
    def dept(self): return self.r.choice(DEPARTMENTS)
    def pay(self): return self.r.choice(PAYMENTS)
    def days(self): return self.r.choice([2, 3, 5, 7, 10, 14])

    def price(self) -> str:
        r = self.r
        kind = r.random()
        if kind < 0.15:
            return f"{r.randint(1, 99)} Euro"
        euros = r.choice([r.randint(1, 49), r.randint(50, 499), r.randint(500, 2499)])
        cents = r.choice([0, 9, 49, 50, 90, 95, 99, r.randint(1, 99)])
        whole = f"{euros:,}".replace(",", ".")
        return f"{whole},{cents:02d} {'€' if kind < 0.75 else 'Euro'}"

    def date(self) -> str:
        r = self.r
        d, m = r.randint(1, 28), r.randint(1, 12)
        kind = r.random()
        if kind < 0.4:
            return f"{d:02d}.{m:02d}.{r.choice([2025, 2026, 2027])}"
        if kind < 0.6:
            return f"{d}.{m}."
        return f"{d}. {MONTHS[m - 1]}"

    def time(self) -> str:
        r = self.r
        h = r.randint(7, 19)
        m = r.choice([0, 0, 15, 30, 45, 10, 20, 40, 50])
        return f"{h} Uhr" if m == 0 and r.random() < 0.5 else f"{h}:{m:02d} Uhr"

    def time_range(self) -> str:
        a = self.r.randint(7, 15)
        return f"{a} und {a + self.r.choice([2, 3, 4])} Uhr"

    def order(self) -> str:
        r = self.r
        kind = r.random()
        if kind < 0.5:
            return str(r.randint(10000, 9999999))
        if kind < 0.8:
            return f"{r.randint(1000, 9999)}-{r.randint(100, 999)}"
        return f"BE-{r.choice([2025, 2026])}-{r.randint(100, 9999)}"

    def ticket(self) -> str: return str(self.r.randint(100, 999999))
    def customer(self) -> str: return f"KD-{self.r.choice([2023, 2024, 2025])}-{self.r.randint(10, 9999)}"

    def phone(self) -> str:
        r = self.r
        kind = r.random()
        if kind < 0.35:
            return f"0800 {r.randint(100, 999)} {r.randint(1000, 9999)}"
        if kind < 0.7:
            return f"0{r.choice([30, 40, 89, 69, 221, 711, 351])} {r.randint(100000, 9999999)}"
        return f"+49 {r.choice([30, 40, 89, 69, 211])} {r.randint(100000, 9999999)}"

    def email(self) -> str: return f"{self.r.choice(MAIL_USERS)}@{self.r.choice(DOMAINS)}"
    def url(self) -> str: return f"www.{self.r.choice(DOMAINS)}/{self.r.choice(URL_PATHS)}"
    def percent(self) -> str: return f"{self.r.choice([5, 10, 15, 20, 25, 30, 50])} %"
    def count(self) -> int: return self.r.randint(2, 6)


# ---------------------------------------------------------------------------
# Training frames: category -> list of frames (str.format with Slots attributes via lambda)
# Each frame is a callable(Slots) -> str so grammar can vary per slot.
# ---------------------------------------------------------------------------
def F(template: str):
    """Frame helper: {agent}, {name}, {price}, ... are filled from Slots; {p0}/{p1}/{p2} = product cases."""
    def make(s: Slots) -> str:
        p = s.prod()
        fixed = {"p0": p[0], "p1": p[1], "p2": p[2], "P0": p[0][0].upper() + p[0][1:]}
        used: dict[str, set] = {}

        def fill(m: re.Match) -> str:
            key = m.group(1)
            if key in fixed:
                return fixed[key]
            for _ in range(20):  # every occurrence gets its own, different value
                v = str(getattr(s, key)())
                if v not in used.setdefault(key, set()):
                    break
            used[key].add(v)
            return v
        return re.sub(r"\{(\w+)\}", fill, template)
    return make


CS_FRAMES: dict[str, list] = {
    "greeting": [
        F("Guten Tag, hier ist der Kundenservice, mein Name ist {agent}. Wie kann ich Ihnen helfen?"),
        F("Herzlich willkommen beim Kundenservice, Sie sprechen mit {agent}."),
        F("Guten Morgen, {agent} am Apparat. Was kann ich heute für Sie tun?"),
        F("Schönen guten Tag, {name}, vielen Dank für Ihren Anruf."),
        F("Hallo und willkommen, hier spricht {agent} vom Kundenservice."),
        F("Guten Abend, {name}. Schön, dass Sie sich bei uns melden."),
        F("Vielen Dank für Ihre Geduld, {name}. Jetzt bin ich ganz für Sie da."),
        F("Guten Tag, {name}, Sie sind jetzt mit {agent} verbunden."),
        "Willkommen beim Kundenservice. Damit ich Ihnen schnell helfen kann, nennen Sie mir bitte Ihr Anliegen.",
        "Guten Tag, wie darf ich Ihnen heute weiterhelfen?",
        "Vielen Dank für Ihren Anruf. Bitte nennen Sie mir zuerst Ihre Kundennummer.",
        "Herzlich willkommen. Geht es um eine bestehende Bestellung oder um eine neue Anfrage?",
        "Schön, dass Sie anrufen. Womit kann ich Ihnen heute behilflich sein?",
        "Guten Tag, Sie haben den Kundenservice erreicht. Was führt Sie heute zu uns?",
        "Danke, dass Sie gewartet haben. Wie kann ich Ihnen helfen?",
        "Guten Tag. Darf ich zunächst Ihren vollständigen Namen aufnehmen?",
        "Herzlich willkommen zurück. Ich sehe, Sie haben uns letzte Woche schon einmal kontaktiert.",
        "Guten Tag, ich bin heute Ihre Ansprechpartnerin für alle Fragen rund um Ihre Bestellung.",
        "Guten Tag, ich bin heute Ihr Ansprechpartner für alle Fragen rund um Ihren Vertrag.",
    ],
    "identification": [
        F("Könnten Sie mir bitte Ihre Kundennummer nennen? Sie beginnt mit KD."),
        F("Vielen Dank, ich habe Ihr Kundenkonto mit der Kundennummer {customer} gefunden."),
        F("Zur Sicherheit: Ist Ihre Kundennummer {customer}?"),
        F("Ich habe Sie gefunden, {name}. Ist Ihre Telefonnummer noch die {phone}?"),
        F("Ist die E-Mail-Adresse {email} noch aktuell?"),
        F("Bitte bestätigen Sie mir noch Ihr Geburtsdatum, {name}."),
        "Damit ich Ihr Kundenkonto finde, brauche ich bitte Ihre Postleitzahl und Ihren Nachnamen.",
        "Aus Datenschutzgründen muss ich Ihnen vorab zwei kurze Fragen stellen.",
        "Vielen Dank, die Angaben stimmen überein. Wir können jetzt fortfahren.",
        "Leider finde ich unter diesem Namen kein Kundenkonto. Haben Sie vielleicht mit einer anderen Adresse bestellt?",
        "Können Sie mir bitte die Rechnungsnummer von Ihrer Bestellbestätigung vorlesen?",
        "Ich buchstabiere zur Kontrolle noch einmal Ihren Nachnamen.",
    ],
    "order_tracking": [
        F("Ihre Bestellung {order} wurde am {date} versandt."),
        F("Ihre Bestellnummer lautet {order}, die Lieferung ist bereits unterwegs."),
        F("Laut Sendungsverfolgung wird Ihr Paket voraussichtlich am {weekday} zwischen {time_range} zugestellt."),
        F("Ich sehe gerade, dass Ihre Bestellung {order} heute um {time} das Lager verlassen hat."),
        F("{P0} aus Ihrer Bestellung ist leider noch nicht auf Lager, wir rechnen mit einer Lieferung am {date}."),
        F("Die Lieferung erfolgt voraussichtlich am {date} zwischen {time_range}."),
        F("Ihre Bestellung mit der Nummer {order} befindet sich im Paketzentrum."),
        F("Der Paketdienst hat am {weekday} einen Zustellversuch unternommen, leider waren Sie nicht zu Hause."),
        F("Ihr Paket liegt seit dem {date} in der Filiale zur Abholung bereit."),
        F("Die Sendung zu Bestellung {order} wurde in {count} Paketen verschickt."),
        F("Den Tracking-Link für Bestellung {order} sende ich Ihnen gleich an {email}."),
        F("Den aktuellen Status finden Sie jederzeit unter {url}."),
        "Ihre Bestellung wurde bereits verpackt und wird heute noch an den Versanddienstleister übergeben.",
        "Es tut mir leid, die Sendungsverfolgung zeigt seit drei Tagen keinen neuen Status.",
        "Ich habe einen Nachforschungsauftrag beim Paketdienst gestartet.",
        "Sobald sich der Status ändert, erhalten Sie automatisch eine Benachrichtigung per E-Mail.",
        "Ihre Lieferung kommt in zwei Teilen, der zweite Teil folgt in den nächsten Tagen.",
        "Möchten Sie die Lieferadresse noch ändern? Das ist bis zum Versand möglich.",
        "Das Paket wurde laut Paketdienst beim Nachbarn abgegeben.",
        "Die Zustellung verzögert sich leider wegen des hohen Paketaufkommens.",
    ],
    "returns_refunds": [
        F("Die Rückerstattung über {price} wird in {days} Werktagen überwiesen."),
        F("Wir haben Ihre Retoure am {date} erhalten, die Gutschrift über {price} ist veranlasst."),
        F("Sie erhalten {price} zurück, und zwar {pay}, so wie Sie bezahlt haben."),
        F("Die Rücksendung von {p2} ist innerhalb von dreißig Tagen kostenlos."),
        F("Ich habe Ihnen das Retourenlabel für {p1} an {email} geschickt."),
        F("Die Gutschrift für Bestellung {order} sollte spätestens am {date} auf Ihrem Konto sein."),
        F("Für {p1} erstatten wir Ihnen den vollen Kaufpreis von {price}."),
        F("Sie können {p1} auch in jeder Filiale zurückgeben, bitte bringen Sie den Lieferschein mit."),
        F("Die Versandkosten von {price} werden Ihnen ebenfalls erstattet."),
        F("Bei der Rücksendung von {p2} haben wir leider Gebrauchsspuren festgestellt."),
        "Ihre Stornierung ist bestätigt, die Rückerstattung wurde bereits veranlasst.",
        "Bitte loggen Sie sich in Ihren Account ein und laden Sie das Retourenlabel als PDF herunter.",
        "Die Rückerstattung erfolgt automatisch, sobald die Retoure bei uns geprüft wurde.",
        "Sie müssen die Originalverpackung nicht aufbewahren, ein stabiler Karton reicht völlig aus.",
        "Möchten Sie den Artikel umtauschen oder lieber das Geld zurück?",
        "Die Stornierung ist leider nicht mehr möglich, weil das Paket schon unterwegs ist.",
        "Sie können die Annahme des Pakets aber einfach verweigern, dann kommt es automatisch zurück.",
        "Ich habe die Rückerstattung manuell angestoßen, Sie bekommen gleich eine Bestätigung.",
        "Bitte legen Sie den Rücksendeschein ausgefüllt in das Paket.",
        "Der Umtausch ist kostenlos, Sie bekommen die neue Größe direkt nach Eingang der Retoure.",
    ],
    "complaint_defect": [
        F("{P0} ist also beschädigt angekommen, das tut mir sehr leid."),
        F("Könnten Sie uns bitte ein Foto von {p2} und vom Karton schicken, zum Beispiel an {email}?"),
        F("Ich habe für Sie das Support-Ticket #{ticket} angelegt."),
        F("Ihre Ticketnummer lautet {ticket}, bitte notieren Sie sich diese."),
        F("Bitte senden Sie uns z. B. ein Foto des Schadens inkl. Lieferschein."),
        F("Wir schicken Ihnen kostenlos einen Ersatz für {p1}, er ist am {weekday} bei Ihnen."),
        F("Für die Unannehmlichkeiten schreiben wir Ihnen einen Gutschein über {price} gut."),
        F("Sie erhalten als Entschädigung {percent} Rabatt auf Ihre nächste Bestellung."),
        F("Seit wann tritt das Problem mit {p2} genau auf?"),
        F("Die Garantie für {p1} läuft noch bis zum {date}."),
        "Hat sich das Gerät nach dem Neustart wieder eingeschaltet?",
        "Bitte trennen Sie das Gerät für etwa dreißig Sekunden vom Strom und schalten Sie es dann wieder ein.",
        "Ich gebe den Fall an unsere Technik weiter, die sich innerhalb von zwei Werktagen bei Ihnen meldet.",
        "Es fehlt also ein Teil in der Lieferung? Das kläre ich sofort für Sie.",
        "Wir holen das defekte Gerät kostenlos bei Ihnen ab.",
        "Damit wir den Fehler nachvollziehen können, beschreiben Sie ihn mir bitte so genau wie möglich.",
        "Ich habe Ihre Reklamation aufgenommen und als dringend markiert.",
        "Ein Techniker kann am Donnerstagvormittag zu Ihnen kommen. Passt Ihnen das?",
    ],
    "billing_payment": [
        F("Die Rechnung über {price} ist am {date} fällig."),
        F("Wir haben Ihre Zahlung über {price} am {date} erhalten, vielen Dank."),
        F("Der Betrag von {price} wird am {date} {pay} abgebucht."),
        F("Ihre monatliche Grundgebühr beträgt {price}, inklusive Mehrwertsteuer."),
        F("Die Versandkosten betragen {price}, ab {price} Bestellwert ist der Versand kostenlos."),
        F("Sie erhalten {percent} Rabatt, also ca. {price} weniger auf die Rechnung."),
        F("Auf Ihrer Rechnung vom {date} wurden {price} zu viel berechnet."),
        F("Die offene Summe von {price} können Sie bequem {pay} begleichen."),
        F("Ich korrigiere die Rechnung und schicke sie Ihnen erneut an {email}."),
        F("Wir können Ihnen eine Ratenzahlung über {count} Monate anbieten."),
        "Die Mahngebühr nehme ich Ihnen selbstverständlich wieder heraus.",
        "Bitte geben Sie bei der Überweisung unbedingt die Rechnungsnummer als Verwendungszweck an.",
        "Die Lastschrift konnte leider nicht eingezogen werden, weil das Konto nicht gedeckt war.",
        "Ihre neue Bankverbindung ist hinterlegt und gilt ab der nächsten Abrechnung.",
        "Die doppelte Abbuchung war ein technischer Fehler, das Geld wird Ihnen zurückerstattet.",
        "Ihre Rechnungen finden Sie jederzeit als PDF in Ihrem Kundenkonto.",
        "Der Gutscheincode wurde leider nicht übernommen, ich ziehe den Betrag manuell ab.",
    ],
    "appointment": [
        F("Ihr Rückruftermin ist am {weekday} um {time}."),
        F("Ich habe Ihren Termin auf den {date} um {time} verschoben."),
        F("Der Techniker kommt am {date} zwischen {time_range}."),
        F("Passt Ihnen {weekday} um {time} besser?"),
        F("Ihr Beratungstermin am {date} ist bestätigt, die Einladung kommt per E-Mail."),
        F("Den Termin können Sie bis {time} am Vortag kostenlos absagen."),
        F("Wir rufen Sie am {weekday} unter der Nummer {phone} zurück."),
        F("Einen freien Termin hätte ich am {date} um {time}."),
        "Möchten Sie den Termin lieber vormittags oder nachmittags?",
        "Ich trage Ihnen den Termin ein und schicke Ihnen eine Erinnerung am Vortag.",
        "Leider ist diese Woche kein Termin mehr frei. Darf ich Ihnen einen Termin in der nächsten Woche anbieten?",
        "Ihr Termin wurde storniert, Ihnen entstehen dadurch keine Kosten.",
        "Bitte halten Sie beim Termin Ihre Vertragsunterlagen bereit.",
        "Der Rückruf erfolgt innerhalb der nächsten zwei Stunden.",
    ],
    "contact_info": [
        F("Sie erreichen uns unter {phone}."),
        F("Bitte rufen Sie die Nummer {phone} an."),
        F("Schreiben Sie uns gerne an {email}."),
        F("Unsere Hotline ist Mo.-Fr. von 8:00 bis 18:00 Uhr erreichbar."),
        F("Den Status finden Sie unter {url}."),
        F("Das Formular für die Reklamation finden Sie unter {url}."),
        F("Unsere Technik-Hotline erreichen Sie Mo.-Fr. unter {phone}."),
        "Am Samstag sind wir von 9 bis 14 Uhr für Sie da.",
        F("Am {weekday} ist die Hotline ausnahmsweise nur bis {time} besetzt."),
        "Sie können uns auch rund um die Uhr über den Chat auf unserer Webseite erreichen.",
        "Die Hotline ist für Sie aus dem deutschen Festnetz kostenlos.",
        "Am einfachsten geht es über die App, dort sehen Sie alle Bestellungen auf einen Blick.",
    ],
    "account_contract": [
        F("Ihr Vertrag läuft noch bis zum {date} und verlängert sich danach um jeweils einen Monat."),
        F("Die Kündigung ist zum {date} bestätigt."),
        F("Ihr neues Passwort können Sie unter {url} festlegen."),
        F("Ich habe Ihre neue Adresse gespeichert, {name}."),
        F("Ihr Tarif kostet ab dem {date} nur noch {price} im Monat."),
        F("Die Bestätigung der Kündigung schicken wir Ihnen an {email}."),
        "Ihr Kundenkonto ist vorübergehend gesperrt, weil das Passwort dreimal falsch eingegeben wurde.",
        "Ich habe Ihnen einen Link zum Zurücksetzen des Passworts geschickt.",
        "Die Änderung Ihrer Adresse wird in etwa einer Stunde in allen Systemen sichtbar sein.",
        "Möchten Sie den Newsletter weiterhin erhalten?",
        "Ihr Kundenkonto wurde erfolgreich gelöscht, Sie erhalten dazu noch eine Bestätigung.",
        "Bevor Sie kündigen, darf ich Ihnen noch ein Angebot machen?",
        "Ihre Daten werden selbstverständlich vertraulich behandelt.",
    ],
    "empathy": [
        F("Das tut mir wirklich leid, {name}, dass Sie so lange warten mussten."),
        F("Ich verstehe Ihren Ärger, {name}, und kümmere mich persönlich darum."),
        F("Es tut mir sehr leid, dass {p0} nicht wie erwartet funktioniert."),
        F("Entschuldigen Sie bitte die Verzögerung, {name}."),
        "Es tut mir wirklich leid, dass Ihr Paket noch nicht angekommen ist.",
        "Ich verstehe Ihren Ärger vollkommen und entschuldige mich für die Unannehmlichkeiten.",
        "Das ist natürlich sehr ärgerlich, und ich kann gut verstehen, dass Sie enttäuscht sind.",
        "Danke, dass Sie uns darauf aufmerksam gemacht haben. So etwas sollte nicht passieren.",
        "Ich entschuldige mich im Namen des gesamten Teams.",
        "Sie haben völlig recht, das hätte schneller gehen müssen.",
        "Ich kann gut nachvollziehen, dass das für Sie sehr frustrierend ist.",
        "Keine Sorge, wir finden gemeinsam eine Lösung.",
        "Es tut mir leid, dass Sie mehrmals anrufen mussten.",
        "Vielen Dank für Ihr Verständnis und Ihre Geduld.",
        "Das war ein Fehler auf unserer Seite, und dafür möchte ich mich ausdrücklich entschuldigen.",
        "Ich höre, dass Sie gerade sehr verärgert sind, und das ist absolut verständlich.",
        "Lassen Sie mich das bitte sofort für Sie in Ordnung bringen.",
        "Es tut mir leid, dass Sie diese Erfahrung mit uns gemacht haben.",
        "Ich bleibe an Ihrem Fall dran, bis alles geklärt ist.",
        "Selbstverständlich kümmere ich mich darum und melde mich bis morgen Mittag bei Ihnen.",
    ],
    "hold_escalation": [
        F("Einen kleinen Moment bitte, ich verbinde Sie mit {dept}."),
        F("Ich leite Ihr Anliegen an {dept} weiter, Sie bekommen innerhalb von {days} Werktagen eine Antwort."),
        F("Darf ich Sie für etwa {count} Minuten in die Warteschleife legen?"),
        F("Ich spreche kurz mit {dept} und bin gleich wieder bei Ihnen."),
        F("Ihr Fall wurde unter der Vorgangsnummer {ticket} an {dept} übergeben."),
        "Einen Moment bitte, ich schaue mir das kurz im System an.",
        "Vielen Dank fürs Warten, ich bin wieder für Sie da.",
        "Bitte bleiben Sie dran, ich bin in wenigen Sekunden wieder bei Ihnen.",
        "Das muss ich kurz mit einer Kollegin klären. Darf ich Sie einen Moment halten?",
        "Ich verbinde Sie jetzt mit meiner Teamleitung, die kann Ihnen hier weiterhelfen.",
        "Falls die Verbindung abbricht, rufe ich Sie sofort zurück.",
        "Das System lädt gerade etwas langsam, haben Sie bitte noch einen Augenblick Geduld.",
        "Ihr Anliegen hat höchste Priorität, ich habe es direkt an die Fachabteilung weitergegeben.",
        "Leider kann ich das nicht selbst entscheiden, aber ich setze mich persönlich dafür ein.",
    ],
    "clarification": [
        F("Habe ich Sie richtig verstanden, dass {p0} am {date} geliefert wurde?"),
        F("Nur damit ich alles richtig notiere: Es geht um Bestellung {order}, korrekt?"),
        F("Sie möchten also {p1} zurückschicken und den Betrag von {price} erstattet bekommen?"),
        "Könnten Sie das bitte noch einmal wiederholen? Die Verbindung war gerade etwas schlecht.",
        "Darf ich Ihnen dazu noch eine kurze Frage stellen, bevor ich den Vorgang abschließe?",
        "Ich fasse kurz zusammen, was wir besprochen haben.",
        "Haben Sie dazu noch weitere Fragen?",
        "Ist das für Sie so in Ordnung?",
        "Welche Größe hatten Sie ursprünglich bestellt?",
        "Wann ist Ihnen der Fehler zum ersten Mal aufgefallen?",
        "Ist die Lieferadresse dieselbe wie die Rechnungsadresse?",
        "Haben Sie die Ware bereits zurückgeschickt, oder ist sie noch bei Ihnen?",
    ],
    "goodbye": [
        F("Vielen Dank für Ihren Anruf, {name}, und noch einen schönen Tag."),
        F("Gern geschehen, {name}. Ich wünsche Ihnen ein schönes Wochenende."),
        F("Danke für Ihre Geduld, {name}. Auf Wiederhören."),
        "Gibt es sonst noch etwas, das ich für Sie tun kann? Dann wünsche ich Ihnen einen schönen Tag.",
        "Es war mir eine Freude, Ihnen zu helfen. Auf Wiederhören.",
        "Vielen Dank, dass Sie sich die Zeit genommen haben. Bis zum nächsten Mal.",
        "Ich wünsche Ihnen viel Freude mit Ihrer Bestellung.",
        "Falls noch etwas sein sollte, melden Sie sich einfach wieder bei uns.",
        "Danke für Ihr Vertrauen. Einen schönen Abend noch.",
        "Sie erhalten gleich noch eine kurze Umfrage zu diesem Gespräch. Wir freuen uns über Ihre Bewertung.",
        "Alles klar, dann ist alles erledigt. Auf Wiederhören und bleiben Sie gesund.",
        "Dann wünsche ich Ihnen noch einen angenehmen Tag. Auf Wiederhören.",
    ],
}

# ---------------------------------------------------------------------------
# Hard cases: separate frames, separate seed, never used for training.
# ---------------------------------------------------------------------------
HARD_FRAMES: dict[str, list] = {
    "price": [F("Der Gesamtbetrag beläuft sich auf {price}."), F("Ihr Guthaben beträgt derzeit {price}."),
              F("Für die Expresslieferung berechnen wir zusätzlich {price}."),
              F("Der Artikel ist von {price} auf {price} reduziert.")],
    "date": [F("Die Frist endet am {date}."), F("Ihr Abo beginnt am {date} und endet am {date}."),
             F("Wir haben Ihre Nachricht vom {date} erhalten.")],
    "time": [F("Das Paket wird morgen gegen {time} gebracht."), F("Der Anschluss ist ab {time} wieder freigeschaltet."),
             F("Die Wartung dauert von {time} bis {time}.")],
    "phone": [F("Unsere Notfallnummer lautet {phone}."), F("Notieren Sie sich bitte die {phone}."),
              F("Erreichbar ist die Zentrale über {phone}.")],
    "order": [F("Betroffen ist die Order {order}."), F("Gemeint ist Auftrag {order}, richtig?"),
              F("Die Rechnungsnummer {order} gehört zu einer Sammelbestellung.")],
    "ticket": [F("Das Ticket #{ticket} ist jetzt geschlossen."), F("Vorgang {ticket} wurde soeben aktualisiert."),
               F("Ihre Fallnummer ist {ticket}.")],
    "customer": [F("Unter Kundennummer {customer} sind zwei Adressen hinterlegt."),
                 F("Die Kunden-Nr. {customer} ist leider gesperrt.")],
    "email": [F("Antworten Sie einfach auf {email}."), F("Die Bestätigung ging an {email} raus.")],
    "url": [F("Alle Details stehen auf {url}."), F("Öffnen Sie bitte {url} in Ihrem Browser.")],
    "abbrev": [F("Das gilt ggf. auch für Zubehör, z. B. Ladekabel, Hüllen usw."),
               F("Der Preis versteht sich inkl. MwSt. und zzgl. Versand."),
               F("Die Lieferung dauert ca. {days} Tage, bzw. am Wochenende etwas länger."),
               F("Sie erhalten evtl. eine zweite Mail, d. h. bitte prüfen Sie auch den Spam-Ordner.")],
    "percent": [F("Mit dem Code sparen Sie {percent} auf alles."), F("Die Preise steigen um {percent}.")],
    "mixed": [F("Am {date} um {time} wurden {price} von Konto {order} gebucht."),
              F("Ticket #{ticket}: Rückruf am {weekday} um {time} unter {phone}."),
              F("Retoure {order} über {price} ist am {date} eingegangen, Infos unter {url}.")],
}


def build_cs(rng: random.Random, target: int, frames: dict[str, list], seen: set[str]) -> list[dict]:
    """Fill frames round-robin until `target` unique normalized sentences exist."""
    slots = Slots(rng)
    out: list[dict] = []
    jobs = [(cat, fr) for cat, lst in frames.items() for fr in lst]
    stale = 0
    while len(out) < target and stale < 50:
        added = 0
        rng.shuffle(jobs)
        for cat, fr in jobs:
            raw = fr(slots) if callable(fr) else fr
            norm = normalize_de(raw)
            if LEFTOVER.search(norm):
                raise ValueError(f"normalizer left symbols in {raw!r} -> {norm!r}")
            key = norm.lower()
            if key in seen:
                continue
            seen.add(key)
            out.append({"category": cat, "text_raw": raw, "text": norm})
            added += 1
            if len(out) >= target:
                break
        stale = stale + 1 if added == 0 else 0
    return out


def build_broad(rng: random.Random, target: int, seen: set[str]) -> list[dict]:
    lines = CV_FILE.read_text(encoding="utf-8").splitlines()
    allowed = re.compile(r"^[A-Za-zÄÖÜäöüß ,.!?;:'\"„“‚‘()-]+$")
    by_prefix: set[str] = set()
    pool = []
    for s in lines:
        s = s.strip()
        words = s.split()
        if not (6 <= len(words) <= 22 and 30 <= len(s) <= 160 and s[-1] in ".!?" and allowed.match(s)):
            continue
        if any(len(w) > 3 and w.isupper() for w in words):  # acronyms
            continue
        pool.append(s)
    rng.shuffle(pool)
    out = []
    for s in pool:
        prefix = " ".join(s.lower().split()[:3])  # the file has many near-duplicates
        norm = normalize_de(s)
        key = norm.lower()
        if prefix in by_prefix or key in seen or LEFTOVER.search(norm):
            continue
        by_prefix.add(prefix)
        seen.add(key)
        out.append({"category": "broad", "text_raw": s, "text": norm})
        if len(out) >= target:
            break
    return out


def words(s: str) -> set[str]:
    return set(re.findall(r"[a-zäöüß]+", s.lower()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cs", type=int, default=1850)
    ap.add_argument("--broad", type=int, default=2700)
    ap.add_argument("--hard", type=int, default=100)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    if not CV_FILE.exists():
        print(f"missing {CV_FILE}; download it from {CV_URL.replace('/blob/', '/raw/')}")
        return 1

    # Hard cases first, with their own seed, so their sentences are reserved.
    hard_seen: set[str] = set()
    hard = build_cs(random.Random(args.seed + 999_983), args.hard, HARD_FRAMES, hard_seen)

    seen = set(hard_seen)  # train/val may never produce a hard-case sentence
    cs = build_cs(random.Random(args.seed), args.cs, CS_FRAMES, seen)
    broad = build_broad(random.Random(args.seed + 1), args.broad, seen)

    # Leakage check: exact match is impossible by construction; also reject near-duplicates.
    train_rows = cs + broad
    train_words = [words(r["text"]) for r in train_rows]
    worst = 0.0
    for h in hard:
        hw = words(h["text"])
        for tw in train_words:
            j = len(hw & tw) / max(1, len(hw | tw))
            worst = max(worst, j)
    if worst >= 0.8:
        print(f"leakage: a hard case has word-set Jaccard {worst:.2f} with a training sentence")
        return 1

    # Split by sentence (each sentence later gets both voices in the same split).
    rng = random.Random(args.seed + 7)
    for r in train_rows:
        r["split"] = "val" if rng.random() < args.val_frac else "train"

    RAW.mkdir(parents=True, exist_ok=True)
    fields = ["id", "split", "category", "source", "license", "text_raw", "text"]
    with open(RAW / "train_sentences.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for i, r in enumerate(cs):
            w.writerow({"id": f"cs{i:05d}", "source": "project-frames", "license": "Apache-2.0", **r})
        for i, r in enumerate(broad):
            w.writerow({"id": f"cv{i:05d}", "source": "common-voice-de-sentence-collector",
                        "license": "CC0-1.0", **r})
    with open(RAW / "hard_cases.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "category", "text_raw", "text"])
        w.writeheader()
        for i, r in enumerate(hard):
            w.writerow({"id": f"hard{i:03d}", **r})

    stats = {
        "cs": len(cs), "broad": len(broad), "total_train_val": len(train_rows), "hard_cases": len(hard),
        "split": dict(Counter(r["split"] for r in train_rows)),
        "cs_categories": dict(Counter(r["category"] for r in cs)),
        "hard_categories": dict(Counter(r["category"] for r in hard)),
        "max_hard_vs_train_jaccard": round(worst, 3),
        "exact_overlap_hard_train": len({r["text"].lower() for r in hard} & {r["text"].lower() for r in train_rows}),
        "cv_source": CV_URL, "seed": args.seed,
    }
    (RAW / "text_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    short = [k for k, n in (("cs", len(cs)), ("broad", len(broad)), ("hard", len(hard)))
             if n < {"cs": args.cs, "broad": args.broad, "hard": args.hard}[k]]
    if short:
        print("WARNING: fewer sentences than requested for:", short)
    return 0


if __name__ == "__main__":
    sys.exit(main())
