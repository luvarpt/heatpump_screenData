

# 1) roztriedenie
python 01_triedenie.py ./fotky --out ./triedene --move

# 2) parse A (nastavenia)
python 02_parse_nastavenia.py ./triedene/kandidati_nastavenia --csv nastavenia.csv --debug

# 3) parse B (info)
python 03_parse_info.py ./triedene/kandidati_info --csv info.csv --debug

