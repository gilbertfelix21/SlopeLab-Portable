"""Start the native Streamlit app, or a NumPy-only localhost viewer."""
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.util import find_spec
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import webbrowser

from present import ROOT, DEFAULTS, make_case, analyze, study, package, html, bundle
from seepage import ConvergenceError


@lru_cache(maxsize=1)
def calculate(case):
    return analyze(case)


@lru_cache(maxsize=1)
def sweeps(case):
    return study(calculate(case))


def request_result(path, raw):
    payload=json.loads(raw)
    if (not isinstance(payload,dict) or set(payload)!={'values','include'}
            or not isinstance(payload['include'],bool)):
        raise ValueError('Expected model inputs and a study selection.')
    case=make_case(payload['values'])
    run=calculate(case)
    rows=sweeps(case) if payload['include'] else []
    if path=='/archive':
        return 'application/zip',bundle(run,rows)
    if path!='/solve':
        raise ValueError('Unknown request')
    return 'application/json',json.dumps(package(run,rows),allow_nan=False).encode()


class Handler(BaseHTTPRequestHandler):
    def reply(self,code,mime,body):
        self.send_response(code)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('X-Frame-Options','DENY')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path!='/':
            self.send_error(404)
            return
        self.reply(200,'text/html; charset=utf-8',self.server.home)

    def do_POST(self):
        if (self.path not in ('/solve','/archive')
            or self.headers.get('Host')!=self.server.authority
            or self.headers.get('Origin')!='http://'+self.server.authority
            or self.headers.get_content_type()!='application/json'):
            self.send_error(403)
            return
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<=16384:
                raise ValueError('Invalid request size')
            mime,data=request_result(self.path,self.rfile.read(n))
        except (ValueError,ConvergenceError,ArithmeticError) as error:
            self.reply(422,'text/plain; charset=utf-8',str(error).encode())
            return
        self.reply(200,mime,data)


def local(port, auto_open):
    # Serve only the app document and two calculation endpoints.
    example=package(calculate(make_case(DEFAULTS)))
    with HTTPServer(('127.0.0.1',port),Handler) as server:
        server.home=html(example,True).encode()
        server.authority=f'127.0.0.1:{server.server_port}'
        url='http://'+server.authority+'/'
        print('SlopeLab | NumPy local server |',url,flush=True)
        print('Default analysis complete. Choose Model inputs to recalculate. Ctrl+C stops the server.',flush=True)
        if auto_open:
            threading.Timer(.6,webbrowser.open,args=(url,)).start()
        server.serve_forever()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lite',action='store_true',help='Use the standard-library server')
    parser.add_argument('--no-open',action='store_true',help='Do not open a browser')
    parser.add_argument('--port',type=int,default=8501)
    args=parser.parse_args()
    if not 1<=args.port<=65535:
        parser.error('Port must be in [1, 65535]')
    os.chdir(ROOT)
    if not args.lite and all(find_spec(pkg) for pkg in ['streamlit','plotly']):
        cmd=[sys.executable,'-m','streamlit','run',str(ROOT/'app.py'),
             '--server.address=127.0.0.1','--browser.serverAddress=127.0.0.1','--theme.base=dark','--theme.primaryColor=#40C6B5','--theme.backgroundColor=#0E1726','--theme.secondaryBackgroundColor=#182536','--theme.textColor=#E5EEF5',f'--server.port={args.port}',
             '--browser.gatherUsageStats=false',f'--server.headless={str(args.no_open).lower()}']
        return subprocess.call(cmd)
    try:
        local(args.port,not args.no_open)
    except KeyboardInterrupt:
        return 0
    except OSError as e:
        print(f'Local server could not start: {e}. Use --port 8502 if busy. '
              'For a server-free report run python present.py.',file=sys.stderr)
        return 1


if __name__=='__main__':
    sys.exit(main())
