#!/usr/bin/env python3
"""A tiny HTTP server for connectivity and request testing."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json


HOST = "0.0.0.0"
PORT = 20050

PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="theme-color" content="#030907">
  <title>NEO // 系统已连接</title>
  <style>
    :root { color-scheme: dark; --green: #7dffad; --muted: #c0dfca; }
    * { box-sizing: border-box; }
    body { margin: 0; min-height: 100vh; overflow-x: hidden; background: #030907; color: #e0ffe9; font-family: "Segoe UI", "Microsoft YaHei", sans-serif; }
    #rain { position: fixed; inset: 0; width: 100%; height: 100%; opacity: .68; z-index: 0; }
    .vignette { position: fixed; inset: 0; z-index: 1; pointer-events: none; background: radial-gradient(ellipse at 50% 42%, transparent 28%, #03090724 75%, #03090766 115%); }
    .grid { position: fixed; left: -40%; right: -40%; bottom: -45vh; height: 75vh; z-index: 1; opacity: .12; pointer-events: none; transform: perspective(330px) rotateX(62deg); transform-origin: center top; background-image: linear-gradient(#29ff7a55 1px, transparent 1px), linear-gradient(90deg, #29ff7a55 1px, transparent 1px); background-size: 54px 42px; mask-image: linear-gradient(to bottom, transparent, #000 23%, #000); animation: gridmove 5s linear infinite; }
    @keyframes gridmove { to { background-position-y: 42px; } }
    main { position: relative; z-index: 2; width: min(1120px, calc(100% - 40px)); margin: auto; padding: 28px 0 54px; }
    header { display: flex; align-items: center; justify-content: space-between; border-bottom: 1px solid #5cff9a55; padding: 0 2px 18px; color: var(--muted); font: 15px/1.5 Consolas, monospace; letter-spacing: .14em; }
    .brand { color: var(--green); display: flex; gap: 10px; align-items: center; }
    .brand-mark { width: 9px; height: 9px; background: var(--green); box-shadow: 0 0 15px var(--green); transform: rotate(45deg); }
    .connection { display: inline-flex; align-items: center; gap: 8px; letter-spacing: .1em; }
    .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--green); box-shadow: 0 0 12px var(--green); animation: pulse 1.5s infinite; }
    @keyframes pulse { 50% { opacity: .35; box-shadow: 0 0 3px var(--green); } }
    .hero { min-height: 450px; display: grid; place-items: center; text-align: center; padding: 48px 0 34px; perspective: 900px; }
    .hero-inner { animation: arrive 1s both; }
    @keyframes arrive { from { opacity: 0; transform: translateY(18px) rotateX(8deg); } to { opacity: 1; transform: none; } }
    .eyebrow { color: var(--green); font: 16px Consolas, monospace; letter-spacing: .28em; text-shadow: 0 0 15px #61ff9a88; }
    h1 { margin: 18px 0 12px; font-size: clamp(42px, 8vw, 88px); line-height: .98; letter-spacing: .09em; font-weight: 800; color: #e6fff0; text-shadow: 0 0 30px #53ff8b38, 0 3px 0 #138847; }
    h1 span { color: var(--green); }
    .subtitle { color: #d4e9da; font-size: 20px; letter-spacing: .16em; }
    .orbit { position: relative; width: 92px; height: 92px; margin: 35px auto 0; transform-style: preserve-3d; animation: spin 12s linear infinite; }
    .orbit i { position: absolute; inset: 12px; border: 1px solid #61ff9a99; box-shadow: 0 0 18px #61ff9a22, inset 0 0 18px #61ff9a18; transform: rotateY(0deg); }
    .orbit i:nth-child(2) { transform: rotateY(60deg); }
    .orbit i:nth-child(3) { transform: rotateY(120deg); }
    .orbit i:nth-child(4) { transform: rotateX(70deg) rotateZ(45deg); border-color: #d3ffe477; }
    @keyframes spin { to { transform: rotateX(360deg) rotateY(360deg) rotateZ(180deg); } }
    .panels { display: grid; grid-template-columns: 1.1fr .9fr; gap: 16px; }
    .panel { background: linear-gradient(135deg, #07160df5, #040c08f5); border: 1px solid #61ff9a66; box-shadow: 0 12px 50px #000c, inset 0 1px #c5ffdc16; backdrop-filter: blur(12px); padding: 22px 24px; transform: perspective(900px) rotateX(1deg); }
    .panel-title { display: flex; justify-content: space-between; color: var(--green); font: 15px Consolas, monospace; letter-spacing: .14em; padding-bottom: 14px; border-bottom: 1px solid #61ff9a44; }
    .metrics { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; padding-top: 18px; }
    .metric-label { color: #c0dfca; font: 14px Consolas, monospace; letter-spacing: .08em; }
    .metric-value { margin-top: 7px; font: 23px Consolas, monospace; color: #f0fff4; }
    .metric-value small { color: var(--green); font-size: 15px; }
    .routes { display: grid; gap: 10px; padding-top: 16px; }
    .route { display: flex; justify-content: space-between; gap: 12px; color: #e0f3e6; font: 16px Consolas, monospace; }
    .route b { color: var(--green); font-weight: 500; }
    .route code { color: #d8f5e1; }
    footer { padding-top: 24px; text-align: center; color: #a9cbb5; font: 13px Consolas, monospace; letter-spacing: .14em; }
    @media (max-width: 680px) { main { width: min(100% - 28px, 520px); padding-top: 20px; } header { font-size: 12px; letter-spacing: .08em; } .hero { min-height: 390px; } .eyebrow { font-size: 13px; letter-spacing: .18em; } .subtitle { font-size: 17px; letter-spacing: .08em; } .panels { grid-template-columns: 1fr; } .panel { padding: 18px; } .panel-title { font-size: 13px; } .metric-label { font-size: 12px; } .metric-value { font-size: 19px; } .route { font-size: 13px; gap: 8px; } footer { font-size: 11px; } }
    @media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation-duration: .01ms !important; animation-iteration-count: 1 !important; scroll-behavior: auto !important; } }
  </style>
</head>
<body>
  <canvas id="rain" aria-hidden="true"></canvas><div class="vignette"></div><div class="grid"></div>
  <main>
    <header><div class="brand"><span class="brand-mark"></span> N E O &nbsp; / &nbsp; TEST NODE</div><div class="connection"><span class="dot"></span><span id="connection">SYSTEM ONLINE</span></div></header>
    <section class="hero"><div class="hero-inner"><div class="eyebrow">WELCOME TO THE REAL WORLD</div><h1>WAKE <span>UP</span></h1><div class="subtitle">测试节点已建立连接</div><div class="orbit" aria-hidden="true"><i></i><i></i><i></i><i></i></div></div></section>
    <section class="panels">
      <div class="panel"><div class="panel-title"><span>节点状态 / NODE STATUS</span><span>01</span></div><div class="metrics"><div><div class="metric-label">状态</div><div class="metric-value" id="health">在线 <small>●</small></div></div><div><div class="metric-label">监听地址</div><div class="metric-value">0.0.0.0</div></div><div><div class="metric-label">端口</div><div class="metric-value">20050</div></div></div></div>
      <div class="panel"><div class="panel-title"><span>可用接口 / ENDPOINTS</span><span>02</span></div><div class="routes"><div class="route"><b>GET</b><code>/health</code><span>健康检查</span></div><div class="route"><b>POST</b><code>/echo</code><span>请求回显</span></div></div></div>
    </section>
    <footer>THE MATRIX HAS YOU &nbsp; // &nbsp; <span id="clock"></span></footer>
  </main>
  <script>
    const canvas = document.querySelector('#rain'), ctx = canvas.getContext('2d');
    const glyphs = 'アイウエオカキクケコサシスセソタチツテトナニヌネノ012345789ABCDEFGHIJKLMNOPQRSTUVWXYZ';
    let columns = [], width = 0, height = 0;
    function resize() { const dpr = Math.min(devicePixelRatio || 1, 2); width = innerWidth; height = innerHeight; canvas.width = width * dpr; canvas.height = height * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0); columns = Array.from({length: Math.ceil(width / 24)}, () => Math.random() * height / 24); }
    function draw() { ctx.fillStyle = 'rgba(3, 9, 7, 0.07)'; ctx.fillRect(0, 0, width, height); ctx.font = '20px monospace'; ctx.shadowColor = '#38ff78'; ctx.shadowBlur = 8; columns.forEach((y, x) => { const ch = glyphs[Math.floor(Math.random() * glyphs.length)]; ctx.fillStyle = Math.random() > .94 ? '#eafff0' : '#55ff88'; ctx.fillText(ch, x * 24, y * 24); if (y * 24 > height && Math.random() > .975) columns[x] = 0; else columns[x] += .48 + Math.random() * .65; }); ctx.shadowBlur = 0; requestAnimationFrame(draw); }
    addEventListener('resize', resize); resize(); draw();
    const clock = () => document.querySelector('#clock').textContent = new Date().toISOString().replace('T', ' ').slice(0, 19) + ' UTC';
    clock(); setInterval(clock, 1000);
    async function ping() { try { const r = await fetch('/health', {cache: 'no-store'}); if (!r.ok) throw new Error(); document.querySelector('#health').innerHTML = '在线 <small>●</small>'; document.querySelector('#connection').textContent = 'SYSTEM ONLINE'; } catch (_) { document.querySelector('#health').innerHTML = '离线 <small>●</small>'; document.querySelector('#connection').textContent = 'CONNECTION LOST'; } }
    ping(); setInterval(ping, 5000);
  </script>
</body>
</html>"""


class TestHandler(BaseHTTPRequestHandler):
    def _send_json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send_json(200, {"status": "ok"})
            return

        if self.path not in ("/", "/index.html"):
            self._send_json(404, {"error": "not found"})
            return

        body = PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/echo":
            self._send_json(404, {"error": "not found"})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "invalid Content-Length"})
            return

        body = self.rfile.read(content_length)
        self.send_response(200)
        self.send_header(
            "Content-Type",
            self.headers.get("Content-Type", "application/octet-stream"),
        )
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        print("%s - %s" % (self.address_string(), fmt % args), flush=True)


if __name__ == "__main__":
    server = ThreadingHTTPServer((HOST, PORT), TestHandler)
    print(f"Test server listening on http://{HOST}:{PORT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping server...", flush=True)
    finally:
        server.server_close()
