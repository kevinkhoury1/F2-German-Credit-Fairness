"""Download the original UCI data, cache it, and validate its schema and checksum."""
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip'
EXPECTED_SHA256 = 'b21f3d81db8071257d5ff1deaeba1fd4303b62712e6fcc9715c7a86202cb5871'


def validate(data: bytes) -> dict[str, int]:
    rows = [line.split() for line in data.decode('ascii').splitlines() if line.strip()]
    if len(rows) != 1000 or any(len(row) != 21 for row in rows):
        raise ValueError('Expected 1000 rows with 20 features and one target.')
    counts = {label: sum(row[-1] == label for row in rows) for label in ('1', '2')}
    if counts != {'1': 700, '2': 300}:
        raise ValueError(f'Unexpected original target distribution: {counts}')
    if any(row[8] not in {'A91', 'A92', 'A93', 'A94', 'A95'} for row in rows):
        raise ValueError('Unexpected personal status code.')
    return counts


def main() -> None:
    folder = ROOT / 'data' / 'raw'
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / 'german.data'
    if target.exists():
        raw = target.read_bytes()
        data = raw.replace(b'\r\n', b'\n')
        if data != raw:
            target.write_bytes(data)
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
    sha256 = hashlib.sha256(data).hexdigest()
    if sha256 != EXPECTED_SHA256:
        raise ValueError(f'Checksum mismatch for german.data: got {sha256}, expected {EXPECTED_SHA256}')
    metadata = {
        'source': URL,
        'license': 'CC BY 4.0',
        'sha256': sha256,
        'rows': 1000,
        'original_features': 20,
        'original_target_counts': counts,
        'target_definition': 'Original 1 = good credit; original 2 = bad credit',
    }
    (folder / 'source.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    print(f'Validated official dataset: {target} (sha256={sha256[:12]}...)')


if __name__ == '__main__':
    main()
