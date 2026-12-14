"""Build the bookmarked frame collection and paper from a completed conv_arithmetic run."""
import argparse
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from pypdf import PdfReader, PdfWriter


def render_gifs(collection, cases, destination):
    import pypdfium2 as pdfium
    from PIL import Image

    destination.mkdir(exist_ok=True)
    with pdfium.PdfDocument(collection) as pdf:
        start = 0
        for case in cases:
            end = start + case['frames']
            # Match the author's 600 dpi rasterization and 25% resize.
            sizes = [tuple(round(n * 150 / 72) for n in pdf.get_page_size(i))
                     for i in range(start, end)]
            canvas = tuple(map(max, zip(*sizes)))
            frames = []
            for i, size in enumerate(sizes, start):
                page = pdf[i]
                bitmap = page.render(scale=600 / 72)
                # Numerical frames can have extra whitespace below the input grid.
                image = Image.new('RGB', canvas, 'white')
                image.paste(bitmap.to_pil().resize(size, Image.Resampling.LANCZOS))
                bitmap.close()
                page.close()
                frames.append(image.quantize())
            frames[0].save(destination / f"{case['name']}.gif", save_all=True,
                           append_images=frames[1:], duration=1000, loop=0)
            start = end
    print(f'Wrote {len(cases)} animations to {destination}')


def render(repo, output, tectonic, offline, gifs=False):
    artifacts = repo / 'artifacts'
    cases = json.loads((artifacts / 'author.json').read_text(encoding='utf-8'))['cases']
    frames = [artifacts / 'frames' / f"{case['name']}_{step:02d}.tex"
              for case in cases for step in range(case['frames'])]
    if len(cases) != 19 or len(frames) != 358:
        raise ValueError('Expected 19 author examples and 358 frames.')

    command = [tectonic, '--untrusted']
    if offline:
        command.append('--only-cached')
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        build = Path(tmp)
        figures = build / 'pdf'
        figures.mkdir()

        def compile_frame(source):
            result = subprocess.run(
                [*command, '--reruns', '0', '--outdir', figures, source],
                cwd=build, capture_output=True, text=True, errors='replace')
            if result.returncode:
                raise RuntimeError(f'{source.name}\n{result.stdout}\n{result.stderr}')

        with ThreadPoolExecutor(max_workers=min(12, os.cpu_count() or 1)) as pool:
            for count, _ in enumerate(pool.map(compile_frame, frames), 1):
                if count % 50 == 0 or count == len(frames):
                    print(f'Rendered {count}/{len(frames)} frames', flush=True)

        writer = PdfWriter()
        writer.add_metadata({
            '/Title': 'A guide to convolution arithmetic for deep learning - 358 frames',
            '/Author': 'Vincent Dumoulin and Francesco Visin (original code and diagrams)',
        })
        for case in cases:
            first = len(writer.pages)
            for step in range(case['frames']):
                frame = figures / f"{case['name']}_{step:02d}.pdf"
                writer.add_page(PdfReader(frame).pages[0])
            writer.add_outline_item(case['name'], first)
        collection = build / 'Convolution_358_frames.pdf'
        writer.write(collection)

        # Compile in a fresh directory so only the newly rendered figures are used.
        for source in ('conv_arithmetic.tex', 'bibliography.bib', 'natbib/natbib.bst'):
            shutil.copyfile(repo / source, build / Path(source).name)
        subprocess.run([*command, 'conv_arithmetic.tex'], cwd=build, check=True)
        paper = build / 'conv_arithmetic.pdf'
        rebuilt = PdfReader(paper)
        figures_used = sum(
            obj.get_object().get('/Subtype') == '/Form'
            for page in rebuilt.pages if '/XObject' in page['/Resources']
            for obj in page['/Resources']['/XObject'].values()
        )
        if figures_used != 96:
            raise ValueError(f'Expected 96 figures in the paper, found {figures_used}.')
        if gifs:
            render_gifs(collection, cases, output / 'gif')
        collection.replace(output / collection.name)
        paper.replace(output / 'Convolution_paper_rebuilt.pdf')
        print(f'Wrote both PDFs to {output} ({len(rebuilt.pages)} paper pages, {figures_used} figures)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--tectonic', default='tectonic', help='Tectonic executable')
    parser.add_argument('--offline', action='store_true', help='Use only cached TeX resources')
    parser.add_argument('--gifs', action='store_true', help='Also render animations with pypdfium2 and Pillow')
    args = parser.parse_args()
    executable = shutil.which(args.tectonic)
    if not executable:
        parser.error(f'Tectonic executable not found: {args.tectonic}')
    render(args.run_dir.resolve() / 'repo', args.output.resolve(), Path(executable).resolve(),
           args.offline, args.gifs)


if __name__ == '__main__':
    main()
