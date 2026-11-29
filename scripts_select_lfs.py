"""Select original PNG LFS objects with deterministic per-pack + byte budgets.

Avoid exhausting a public repository's Git LFS traffic merely to make a dataset.
Outputs one comma-delimited batch per line; shell feeds each batch to git-lfs.
"""
from __future__ import annotations
import argparse
import hashlib
import os
from collections import defaultdict
from pathlib import Path
import subprocess
import sys

EXCLUDE=('preview','screenshot','cover','mockup','example','promo','logo','banner','readme','@2x','@4x')


def choose(repo:Path, packs:list[str], per_pack:int, bytes_per_pack:int, per_object:int=3*1024*1024):
    found=subprocess.check_output(['git','-C',str(repo),'ls-files','-z']).decode('utf8').split('\0')
    by_pack=defaultdict(lambda:defaultdict(list))
    for name in found:
        if not name.endswith('.png') or any(n in name.lower() for n in EXCLUDE):continue
        pack=name.split('/')[0]
        if pack not in packs or '/2D/' not in name:continue
        path=repo/name
        try: raw=path.read_bytes()
        except (FileNotFoundError, OSError): continue
        if not raw.startswith(b'version https://git-lfs.github.com/spec/v1\n'):continue
        try: size=int(raw.split(b'size ')[-1].strip())
        except ValueError:continue
        if size>per_object or size<30: continue
        # Balance at the subfolder level; giant sets of same animation poses cannot crowd everything else.
        rel=name[len(pack)+1:];segments=rel.split('/')
        group='/'.join(segments[1:3]) if len(segments)>3 else segments[-1].split('.')[0][:12]
        by_pack[pack][group].append((name,size))
    selected=[]
    for pack in packs:
        groups=by_pack[pack]
        for key in groups:
            groups[key].sort(key=lambda item:hashlib.sha256(item[0].encode()).hexdigest())
        keys=sorted(groups)
        count=used=0
        while keys and count<per_pack:
            upcoming=[]
            for key in keys:
                while groups[key]:
                    name, size=groups[key].pop(0)
                    if used+size<=bytes_per_pack:
                        selected.append(name);count+=1;used+=size
                        break
                if groups[key]: upcoming.append(key)
                if count>=per_pack: break
            keys=upcoming
        print(f'budget {pack}: {count} LFS PNG objects, {used/1048576:.2f} MiB',file=sys.stderr)
    return selected


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkout',type=Path,required=True)
    p.add_argument('--per-pack',type=int,default=65)
    p.add_argument('--mib-per-pack',type=int,default=15)
    p.add_argument('--batch',type=int,default=60)
    p.add_argument('packs',nargs='+')
    a=p.parse_args()
    files=choose(a.checkout,a.packs,a.per_pack,a.mib_per_pack*1048576)
    if not files:
        raise SystemExit('No LFS candidate PNG objects in pinned sparse checkout')
    for idx in range(0,len(files),a.batch):
        print(','.join(files[idx:idx+a.batch]))
    print(f'{len(files)} total LFS PNG objects selected',file=sys.stderr)

if __name__=='__main__':main()
