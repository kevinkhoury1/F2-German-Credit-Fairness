"""Download the original UCI data, cache it, and validate its basic schema."""
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from io import BytesIO
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip'


def validate(data):
    rows = [line.split() for line in data.decode('ascii').splitlines() if line.strip()]
    if len(rows) != 1000 or any(len(row) != 21 for row in rows):
        raise ValueError('Expected 1000 rows with 20 features and one target.')
    counts = {label: sum(row[-1] == label for row in rows) for label in ('1', '2')}
    if counts != {'1': 700, '2': 300}:
        raise ValueError(f'Unexpected original target distribution: {counts}')
    if any(row[8] not in {'A91', 'A92', 'A93', 'A94', 'A95'} for row in rows):
        raise ValueError('Unexpected personal status code.')
    return counts


def main():
    folder = ROOT / 'data' / 'raw'
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / 'german.data'
    if target.exists():
        data = target.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            archive_bytes = response.read()
        with ZipFile(BytesIO(archive_bytes)) as archive:
            names = [name for name in archive.namelist() if Path(name).name == 'german.data']
            if len(names) != 1:
                raise ValueError('Official archive does not contain a unique german.data.')
            data = archive.read(names[0])
            validate(data)
            target.write_bytes(data)
            for name in archive.namelist():
                if Path(name).name == 'german.doc':
                    (folder / 'german.doc').write_bytes(archive.read(name))
    counts = validate(data)
    metadata = {'source': URL, 'license': 'CC BY 4.0', 'sha256': hashlib.sha256(data).hexdigest(),
                'rows': 1000, 'original_features': 20, 'original_target_counts': counts,
                'target_definition': 'Original 1 = good credit; original 2 = bad credit'}
    (folder / 'source.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Validated official dataset: {target}')


if __name__ == '__main__':
    main()
