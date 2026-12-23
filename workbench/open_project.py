"""Open a subtitle project and its audio in a fresh workbench tab."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import webbrowser
from urllib.request import ProxyHandler, Request, build_opener
from urllib.error import URLError


def main():
    root = Path(__file__).resolve().parent
    project = Path(sys.argv[1]).expanduser().resolve(strict=True)
    audio = Path(sys.argv[2]).expanduser().resolve() if len(sys.argv) > 2 else None
    import server
    url = f'http://127.0.0.1:{server.PORT}/'
    env = dict(os.environ, CANTONESE_NO_BROWSER='1')
    process = subprocess.Popen(['/bin/bash', str(root/'字幕工具.sh'), 'web'], env=env,
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, start_new_session=True)
    opener = build_opener(ProxyHandler({}))
    for _ in range(120):
        try:
            with opener.open(url+'_health', timeout=1) as response:
                health=json.load(response)
            if (health.get('identity')==server.IDENTITY and
                    health.get('version')==server.version()):
                break
        except (URLError, OSError, ValueError):
            pass
        if process.poll() is not None and process.returncode:
            raise RuntimeError('工作台未能启动，请查看终端提示')
        time.sleep(.25)
    else:
        raise RuntimeError('工作台启动超时')
    data=json.dumps({'project':str(project), 'audio':str(audio) if audio else None}).encode()
    req=Request(url+'_register_open',data=data,headers={'X-Workbench-Identity':server.IDENTITY})
    with opener.open(req,timeout=10) as response:
        ticket=json.load(response)['ticket']
    target=url+'#open='+ticket
    print('正在打开项目：',project,flush=True)
    webbrowser.open_new_tab(target)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        print('打开失败：',exc,file=sys.stderr)
        sys.exit(1)
