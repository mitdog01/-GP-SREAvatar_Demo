import os
import os.path as osp
import subprocess

def link_dir(target, link):
    """Make the directory link `link` point to `target`: a junction on Windows (needs no admin rights), a symlink elsewhere."""
    target, link = osp.abspath(target), osp.abspath(link)
    os.makedirs(osp.dirname(link), exist_ok=True)
    if os.name == 'nt':
        subprocess.run(['cmd', '/c', 'mklink', '/J', link, target], check=True, stdout=subprocess.DEVNULL)
    else:
        os.symlink(target, link, target_is_directory=True)
