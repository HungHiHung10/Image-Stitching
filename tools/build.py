# Author: Nguyen Huu Khanh Hung - 23120271 (Member 3). Original portable build helper.
from console import log
import argparse
import platform
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def build(root=ROOT, cuda=None, arch='sm_75'):
    source_dir = root / 'src'
    sources = [source_dir / name for name in ('app/main.cu', 'versions/runner.cu', 'versions/v0.cu')]
    sources += sorted(path for folder in ('core', 'cpu', 'third_party')
                      for path in (source_dir / folder).glob('*.cpp'))
    binary = root / ('stitch.exe' if platform.system() == 'Windows' else 'stitch')
    nvcc = shutil.which('nvcc')
    use_cuda = bool(nvcc) if cuda is None else cuda
    compiler = nvcc if use_cuda else shutil.which('g++')
    if not compiler:
        raise RuntimeError('Install CUDA nvcc for the GPU build' if use_cuda else 'Install g++ for the CPU build')
    command = [compiler, '-I', str(source_dir), '-O3']
    if use_cuda:
        sources += sorted((source_dir / 'cuda').glob('*.cu'))
        sources += [source_dir / 'versions' / f'v{version}.cu' for version in (1, 2, 3)]
        command += ['-std=c++17', '--fmad=false', f'-arch={arch}', '-DSTITCH_CUDA']
    else:
        command += ['-std=c++14', '-x', 'c++']
    command += [str(path) for path in sources] + ['-o', str(binary)]
    log('PROCESS', ' '.join(command))
    subprocess.run(command, check=True, cwd=root)
    return binary, command

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--cuda', dest='cuda', action='store_true')
    mode.add_argument('--cpu', dest='cuda', action='store_false')
    parser.set_defaults(cuda=None)
    parser.add_argument('--arch', default='sm_75', help='CUDA architecture (default: sm_75 for Colab T4)')
    args = parser.parse_args()
    build(cuda=args.cuda, arch=args.arch)
