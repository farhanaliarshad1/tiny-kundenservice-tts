"""Hard-case test set for the German customer-service normalizer (CLAUDE.md §5C.8).

Run: .venv\\Scripts\\python -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.phonemizer_worker import normalize_de  # noqa: E402

# (input, expected normalized output)
HARD_CASES = [
    # prices
    ("14,90 €", "vierzehn Euro neunzig"),
    ("€ 3,50", "drei Euro fünfzig"),
    ("4,95 Euro", "vier Euro fünfundneunzig"),
    ("0,99 €", "neunundneunzig Cent"),
    ("1 €", "ein Euro"),
    ("1.249,00 €", "eintausendzweihundertneunundvierzig Euro"),
    ("129,99 EUR", "einhundertneunundzwanzig Euro neunundneunzig"),
    # times
    ("15:30 Uhr", "fünfzehn Uhr dreißig"),
    ("um 9:05", "um neun Uhr fünf"),
    ("1:00 Uhr", "ein Uhr"),
    ("8 bis 18 Uhr", "acht bis achtzehn Uhr"),
    # dates and ordinals
    ("am 12.03.2026", "am zwölften März zweitausendsechsundzwanzig"),
    ("am 3. Mai", "am dritten Mai"),
    ("bis zum 1.6.", "bis zum ersten Juni"),
    # ticket, order, customer, tracking codes: digit by digit
    ("Ticket #482", "Ticket Nummer vier acht zwei"),
    ("Support-Ticket #482", "Support-Ticket Nummer vier acht zwei"),
    # "#" must not add a second "Nummer" when the text already says it
    ("#51562", "Nummer fünf eins fünf sechs zwei"),
    ("Nummer #51562", "Nummer fünf eins fünf sechs zwei"),
    ("Nr. #51562", "Nummer fünf eins fünf sechs zwei"),
    ("Kundennummer #51562", "Kundennummer fünf eins fünf sechs zwei"),
    ("Paketnummer #51562", "Paketnummer fünf eins fünf sechs zwei"),
    ("Bestellung mit der Nummer 48213", "Bestellung mit der Nummer vier acht zwei eins drei"),
    ("Die Bestellnummer lautet 4821-337.", "Die Bestellnummer lautet vier acht zwei eins, drei drei sieben."),
    ("Kundennummer KD-2024-118", "Kundennummer ka de, zwei null zwei vier, eins eins acht"),
    ("Rechnungsnummer: 2026-0042", "Rechnungsnummer zwei null zwei sechs, null null vier zwei"),
    ("#77", "Nummer sieben sieben"),
    # phone numbers: digit by digit with group pauses
    ("0800 123 4567", "null acht null null, eins zwei drei, vier fünf sechs sieben"),
    ("030/12345678", "null drei null, eins zwei drei vier fünf sechs sieben acht"),
    ("+49 30 1234567", "plus vier neun, drei null, eins zwei drei vier fünf sechs sieben"),
    ("+49 (0)89 123 456", "plus vier neun, acht neun, eins zwei drei, vier fünf sechs"),
    # phone after "Nummer" (regression: the code rule used to take only the area code)
    ("die Nummer 0800 405 3145 an", "die Nummer null acht null null, vier null fünf, drei eins vier fünf an"),
    ("unter der Nummer 040 7510022 zurück",
     "unter der Nummer null vier null, sieben fünf eins null null zwei zwei zurück"),
    ("Telefonnummer 0711/2751916", "Telefonnummer null sieben eins eins, zwei sieben fünf eins neun eins sechs"),
    # email and URLs
    ("service@beispiel-shop.de", "service ät beispiel Bindestrich shop Punkt de e"),
    ("www.beispiel-shop.de/tracking", "we we we Punkt beispiel Bindestrich shop Punkt de e Schrägstrich tracking"),
    ("https://hilfe.example.com/faq", "hilfe Punkt example Punkt com Schrägstrich faq"),
    # percentages and decimals
    ("20 % Rabatt", "zwanzig Prozent Rabatt"),
    ("2,5 Prozent", "zwei Komma fünf Prozent"),
    # abbreviations and weekday ranges
    ("z. B. ein Foto", "zum Beispiel ein Foto"),
    ("inkl. Lieferschein", "inklusive Lieferschein"),
    ("ca. 3 Tage", "circa drei Tage"),
    ("Paketzentrum Nr. 3", "Paketzentrum Nummer drei"),
    ("Mo.-Fr.", "Montag bis Freitag"),
    ("bzw. ggf. usw.", "beziehungsweise gegebenenfalls und so weiter"),
    # cardinals
    ("3 bis 5 Werktagen", "drei bis fünf Werktagen"),
    ("101 Artikel", "einhunderteins Artikel"),
    ("21 Tage", "einundzwanzig Tage"),
]


class HardCases(unittest.TestCase):
    def test_hard_cases(self):
        failures = []
        for text, expected in HARD_CASES:
            got = normalize_de(text)
            if got != expected:
                failures.append(f"{text!r}\n   expected: {expected!r}\n   got:      {got!r}")
        self.assertFalse(failures, "\n" + "\n".join(failures))

    def test_no_digits_or_symbols_left(self):
        for text, _ in HARD_CASES:
            got = normalize_de(text)
            self.assertNotRegex(got, r"[\d€%#@]", f"leftover in {got!r}")


if __name__ == "__main__":
    unittest.main()
