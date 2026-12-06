"""Install the same public fixture in fresh candidate and 487e4592 source archives."""
import subprocess
import sys
import tarfile
from pathlib import Path

kit = Path(__file__).resolve().parent
repo, candidate, directory = sys.argv[1:]
base = '487e4592816081ca3a3e762bb8ca4a530ab622d3'
for label, pin in [('inline', base), ('wavefront', candidate)]:
    tree = Path(directory) / label
    tree.mkdir(parents=True, exist_ok=False)
    sha = subprocess.check_output(['git', '-C', repo, 'rev-parse', '--verify', pin+'^{commit}'], text=True).strip()
    with subprocess.Popen(['git', '-C', repo, 'archive', sha], stdout=subprocess.PIPE) as archive:
        with tarfile.open(fileobj=archive.stdout, mode='r|') as files:
            files.extractall(tree, filter='data')
        if archive.wait():
            raise SystemExit('git archive failed for '+sha)
    (tree/'engine.pin').write_text(sha+'\n')
    if label == 'inline':
        subprocess.run([sys.executable, kit/'observe-parent.py', tree], check=True)
    with (tree/'tests/gpu/suites/glass-refraction.gpu.test.ts').open('ab') as suite:
        suite.write((kit/'public-fixture.ts.inc').read_bytes())
