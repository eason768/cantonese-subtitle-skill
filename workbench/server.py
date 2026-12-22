"""Loopback-only interface for the subtitle CLI."""
import hashlib
import json
import os
import secrets
import tempfile
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from subtitle import resolve_model, export, particle_reference, romanize, transcribe

TOKEN = secrets.token_urlsafe(24)
ENGINE = threading.Lock()
ROOT = Path(__file__).resolve().parent
PAGE = ROOT / 'index.html'
PORT = int(os.environ.get('CANTONESE_PORT', '8767'))
SERVICE = 'cantonese-subtitle-workbench'
IDENTITY = hashlib.sha256(os.fsencode(ROOT)).hexdigest()


def version():
    digest = hashlib.sha256()
    for name in ('server.py', 'subtitle.py', 'index.html', 'particle_readings.json', 'qwen_worker.py', 'sensevoice_worker.py'):
        digest.update((ROOT / name).read_bytes())
    return digest.hexdigest()


class WorkbenchServer(ThreadingHTTPServer):
    def __init__(self, address, current_version):
        self.version = current_version
        self.page = PAGE.read_text(encoding='utf-8').replace('__TOKEN__', TOKEN).encode()
        self.activity_lock = threading.Lock()
        self.active = 0
        self.restarting = False
        self.open_tickets = {}
        self.project_sessions = {}
        self.ticket_lock = threading.Lock()
        super().__init__(address, Handler)


class Handler(BaseHTTPRequestHandler):
    def send(self, body, kind, status=200):
        self.send_response(status)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def json(self, data, status=200):
        self.send(json.dumps(data,ensure_ascii=False).encode(), 'application/json; charset=utf-8', status)

    def do_GET(self):
        if self.path == '/_health':
            self.json({'service':SERVICE, 'identity':IDENTITY, 'version':self.server.version})
        elif self.path == '/particle-readings':
            self.json(particle_reference())
        elif self.path == '/':
            self.send(self.server.page, 'text/html; charset=utf-8')
        else:
            self.send(b'', 'text/plain', 404)

    def do_POST(self):
        if self.path == '/_register_open':
            if self.headers.get('Origin') or self.headers.get('X-Workbench-Identity') != IDENTITY:
                self.json({'error':'仅允许本机启动器登记项目'},403)
                return
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<65536:
                    raise ValueError('项目路径无效')
                data=json.loads(self.rfile.read(size))
                project_path=Path(data['project']).resolve(strict=True)
                audio_path=Path(data['audio']).resolve() if data.get('audio') else None
                if not project_path.is_file() or project_path.stat().st_size>8*1024*1024:
                    raise ValueError('项目文件不存在或过大')
                project_bytes=project_path.read_bytes()
                project=json.loads(project_bytes.decode('utf-8-sig'))
                ticket=secrets.token_urlsafe(32)
                with self.server.ticket_lock:
                    now=time.monotonic()
                    self.server.open_tickets={k:v for k,v in self.server.open_tickets.items() if v['expires']>now}
                    self.server.open_tickets[ticket]={'project':project,'path':project_path,'revision':hashlib.sha256(project_bytes).hexdigest(),'audio':audio_path,'expires':now+600}
                self.json({'ticket':ticket})
            except (ValueError,KeyError,OSError,TypeError) as exc:
                self.json({'error':str(exc)},400)
            return
        if self.path == '/_restart':
            self.request_restart()
            return
        if self.headers.get('X-Local-Token') != TOKEN:
            self.json({'error':'工作台服务已更新。请先保存核稿，再刷新此页面。'},403)
            return
        with self.server.activity_lock:
            if self.server.restarting:
                self.json({'error':'工作台正在重启。请先保存核稿，再刷新此页面。'},503)
                return
            self.server.active += 1
        try:
            self.process_request()
        finally:
            with self.server.activity_lock:
                self.server.active -= 1

    def request_restart(self):
        if self.headers.get('Origin') or self.headers.get('X-Workbench-Identity') != IDENTITY:
            self.json({'error':'请从本地启动入口更新服务'},403)
            return
        with self.server.activity_lock:
            if self.server.active:
                self.json({'error':'工作台正在处理音频或导出，请等任务完成后再双击启动'},409)
                return
            self.server.restarting = True
        self.json({'restarting':True})
        threading.Thread(target=self.server.shutdown,daemon=True).start()

    def process_request(self):
        try:
            length = int(self.headers.get('Content-Length','0'))
            if not 0 < length <= 512*1024*1024:
                raise ValueError('请求为空或超过 512 MB')
            if self.path in ('/open-project','/open-audio'):
                data=json.loads(self.rfile.read(length))
                ticket=data.get('ticket','')
                with self.server.ticket_lock:
                    item=self.server.open_tickets.get(ticket)
                    if not item or item['expires']<=time.monotonic():
                        self.server.open_tickets.pop(ticket,None)
                        raise ValueError('打开链接已失效，请重新运行启动文件')
                    if self.path=='/open-project':
                        session=secrets.token_urlsafe(32)
                        self.server.project_sessions[session]={'path':item['path'],'revision':item['revision']}
                        self.json({'project':item['project'],'audio_name':item['audio'].name if item['audio'] else None,'session':session})
                    else:
                        self.server.open_tickets.pop(ticket,None)
                        path=item['audio']
                        if path is None or not path.is_file():
                            raise ValueError('关联音频不存在，请手动选择')
                        self.send(path.read_bytes(),'application/octet-stream')
            elif self.path == '/save-current':
                if length>8*1024*1024:
                    raise ValueError('项目过大')
                data=json.loads(self.rfile.read(length))
                session=data.get('session')
                payload=data.get('project')
                if not isinstance(payload,dict) or not isinstance(payload.get('cues'),list):
                    raise ValueError('项目数据无效')
                encoded=(json.dumps(payload,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
                with self.server.ticket_lock:
                    state=self.server.project_sessions.get(session)
                    if not state:
                        raise ValueError('保存连接已失效，请另存项目并重新打开')
                    path=state['path']
                    try:
                        current=path.read_bytes()
                    except OSError:
                        raise ValueError('原项目无法读取，请另存项目') from None
                    if hashlib.sha256(current).hexdigest()!=state['revision']:
                        raise ValueError('原项目已被其他程序修改，请另存当前项目后比较')
                    tmp=None
                    try:
                        with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.'+path.name+'.',delete=False) as f:
                            tmp=Path(f.name)
                            f.write(encoded)
                            f.flush()
                            os.fsync(f.fileno())
                        os.chmod(tmp,path.stat().st_mode & 0o777)
                        os.replace(tmp,path)
                    finally:
                        if tmp and tmp.exists():
                            tmp.unlink()
                    state['revision']=hashlib.sha256(encoded).hexdigest()
                self.json({'saved':True})
            elif self.path == '/transcribe':
                ref_length = int(self.headers.get('X-Reference-Length','0'))
                hot_length = int(self.headers.get('X-Hotwords-Length','0'))
                if not 0 <= hot_length <= 16384 or not 0 <= ref_length < 1024*1024 or hot_length+ref_length >= length:
                    raise ValueError('参考文本长度无效')
                hotwords = json.loads(self.rfile.read(hot_length).decode('utf-8')) if hot_length else []
                reference = self.rfile.read(ref_length).decode('utf-8-sig')
                mode = self.headers.get('X-Mode','speech')
                if mode not in ('speech','song'):
                    raise ValueError('未知音频类型')
                preset = self.headers.get('X-Model','auto')
                if preset not in ('auto','default','alvanlii','qwen','sensevoice'):
                    raise ValueError('未知模型选项')
                if preset == 'sensevoice' and mode != 'speech':
                    raise ValueError('SenseVoice 仅供粤语口播使用')
                if preset == 'alvanlii' and mode != 'speech':
                    raise ValueError('Alvanlii 仅供粤语口播使用')
                model_path = resolve_model(mode, preset)
                start = self.headers.get('X-Range-Start')
                end = self.headers.get('X-Range-End')
                if (start is None) != (end is None):
                    raise ValueError('请填写局部重听的开始和结束时间')
                time_range = (float(start),float(end)) if start is not None else None
                with tempfile.TemporaryDirectory(prefix='cantonese-audio-') as tmp:
                    path = Path(tmp)/'audio'
                    with path.open('wb') as f:
                        remaining = length-ref_length-hot_length
                        while remaining:
                            chunk = self.rfile.read(min(remaining,1024*1024))
                            if not chunk:
                                raise ValueError('音频上传中断')
                            f.write(chunk)
                            remaining -= len(chunk)
                    with ENGINE:
                        print(f'开始本机处理 · {mode} · {model_path.name}',flush=True)
                        data = transcribe(path,mode,model_path,reference,time_range,hotwords)
                    print(f'处理完成 · {len(data["cues"])} 句',flush=True)
                    self.json(data)
            elif self.path in ('/srt','/txt','/jyutping'):
                if length > 8*1024*1024:
                    raise ValueError('文本过长')
                data=json.loads(self.rfile.read(length))
                if self.path=='/jyutping':
                    self.json({'jyutping':romanize(data['text'])})
                else:
                    content=export(data,self.path[1:],data.get('anchor',True))
                    self.send(content.encode(),'text/plain; charset=utf-8')
            else:
                self.json({'error':'找不到此功能'},404)
        except Exception as error:
            print(f'请求失败 · {error}',flush=True)
            self.json({'error':str(error)},400)


def open_page(url):
    print(f'粤语字幕工作台 {url}',flush=True)
    if not os.environ.get('CANTONESE_NO_BROWSER'):
        webbrowser.open(url)


def serve():
    url = f'http://127.0.0.1:{PORT}/'
    current_version = version()
    try:
        server = WorkbenchServer(('127.0.0.1',PORT),current_version)
    except OSError:
        opener = build_opener(ProxyHandler({}))
        try:
            with opener.open(url+'_health',timeout=2) as response:
                existing = json.load(response)
        except (URLError, OSError, ValueError):
            raise ValueError(f'端口 {PORT} 已被占用，无法确认是本工作台') from None
        if existing.get('service') != SERVICE or existing.get('identity') != IDENTITY:
            raise ValueError(f'端口 {PORT} 已被其他服务或另一份工作台占用')
        if existing.get('version') == current_version:
            open_page(url)
            return
        restart = Request(url+'_restart',data=b'',headers={'X-Workbench-Identity':IDENTITY})
        try:
            with opener.open(restart,timeout=3):
                pass
        except HTTPError as exc:
            if exc.code == 409:
                raise ValueError('工作台正在处理任务，请等完成后再双击启动') from None
            raise
        for _ in range(40):
            time.sleep(.1)
            try:
                server = WorkbenchServer(('127.0.0.1',PORT),current_version)
                break
            except OSError:
                continue
        else:
            raise ValueError('新版工作台暂时无法接管固定端口，请稍后重试')
    with server:
        # A browser can request the page only after the server loop is ready.
        threading.Thread(target=open_page,args=(url,),daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
