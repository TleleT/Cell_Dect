"""Restore the PanNuke and RT-DETR-R18 files into a fresh checkout."""
import hashlib
import json
import tempfile
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def assemble(folder, name, count, expected):
    dest = folder / name
    digest = hashlib.sha256()
    with dest.open('xb') as stream:
        for i in range(count):
            data = (HERE / f'{name}.{i:03d}').read_bytes()
            digest.update(data)
            stream.write(data)
    if digest.hexdigest() != expected:
        raise ValueError(f'SHA256 mismatch: {name}')
    return dest


def main():
    dataset = ROOT / 'datasets/PanNuke'
    weights = ROOT / 'weights/rtdetr-r18.pt'
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp)
        if not dataset.exists():
            archive = assemble(stage, 'PanNuke.zip', 20,
                '383b1ff618d22fb83ae2d930c7437d46edd761f09ce82eb2f90fb29df0581ac2')
            with ZipFile(archive) as z:
                z.extractall(stage)
            folder = stage / 'datasets/PanNuke'
            config = folder / 'pannuke.yaml'
            lines = config.read_text(encoding='utf8').splitlines()
            lines[0] = 'path: ' + json.dumps(dataset.as_posix(), ensure_ascii=False)
            config.write_text('\n'.join(lines) + '\n', encoding='utf8')
            dataset.parent.mkdir(exist_ok=True)
            folder.rename(dataset)
            print('Restored', dataset)
        else:
            print('Skipped existing directory', dataset)
        if not weights.exists():
            model = assemble(stage, 'rtdetr-r18.pt', 6,
                '09d2bb02597162b10e7ef9a1f4146bd20fb638589579dcf73a67dcac21df5713')
            weights.parent.mkdir(exist_ok=True)
            weights.hardlink_to(model)
            print('Restored', weights)
        else:
            print('Skipped existing file', weights)


if __name__ == '__main__':
    main()
