import json
import unicodedata
from django.conf import settings
from functools import lru_cache

@lru_cache(maxsize=2)
def _read(path,mtime):
    with open(path,encoding='utf-8') as stream:
        return json.load(stream)

def catalog():
    path=settings.TIDPC_CATALOG
    return _read(str(path),path.stat().st_mtime_ns)

def normalize_search(value):
    # Fold case, accents and compatibility characters; treat punctuation as spaces.
    value = unicodedata.normalize('NFKD', str(value)).casefold().replace('&', ' and ')
    value = ''.join(c for c in value if not unicodedata.combining(c))
    return ' '.join(''.join(c if c.isalnum() else ' ' for c in value).split())


_search_index = (None, ())


def indexed_diseases(data):
    global _search_index
    cached_source, cached_rows = _search_index
    if cached_source is data:
        return cached_rows
    rows = []
    for disease in data['diseases']:
        raw = tuple(str(v).strip().casefold() for v in
                    [disease['name'], disease['id'], *disease.get('aliases', [])])
        normalized = tuple(normalize_search(v) for v in raw)
        compact = tuple(v.replace(' ', '') for v in normalized)
        rows.append((disease, raw, normalized, compact))
    # Keep only one index, rebuilt automatically when the catalog file changes.
    _search_index = (data, rows)
    return rows


def search(query):
    raw_query = query.strip().casefold()
    normalized_query = normalize_search(query)
    if not normalized_query:
        return []
    compact_query = normalized_query.replace(' ', '')
    matches = []
    for disease, raw, normalized, compact in indexed_diseases(catalog()):
        if raw_query == raw[0]:
            tier = 0
        elif raw_query in raw[1:]:
            tier = 1
        elif normalized_query == normalized[0]:
            tier = 2
        elif normalized_query in normalized[1:]:
            tier = 3
        elif len(compact_query) >= 4 and compact_query in compact:
            tier = 4
        elif raw[0].startswith(raw_query) or normalized[0].startswith(normalized_query):
            tier = 5
        elif any(raw_query in value or normalized_query in normalized[i]
                 for i, value in enumerate(raw)):
            tier = 6
        elif len(compact_query) >= 4 and any(compact_query in value for value in compact):
            tier = 7
        else:
            continue
        matches.append(((tier, len(raw[0]), raw[0], raw[1]), disease))
    return [disease for _, disease in sorted(matches, key=lambda item: item[0])[:50]]


def resolve(key):
    matches=[d for d in catalog()['diseases'] if d['id']==key]
    if len(matches)!=1: raise ValueError('Select one disease from the catalog.')
    return matches[0]
