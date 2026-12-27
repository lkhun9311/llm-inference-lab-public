"""E6: a server process with a low open-file limit cannot hold many connections.

Every TCP connection is one file descriptor. The server runs in a child process with
RLIMIT_NOFILE = LIMIT and an OS-chosen port; the client opens CONNS connections, sends one
line on each and waits for the echo. Recorded:
  server: fds already open before any client connects, and how many accept() resource errors
          asyncio reported (its default handler would log "socket.accept() out of system resource")
  client: its own fd limit (must exceed CONNS), echoed count, and each failure by stage and type
"""
import asyncio, collections, json, multiprocessing as mp, os, resource, sys, time

CONNS = 2000

def serve(limit, conn):
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (limit, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
        errors = collections.Counter()
        async def handle(r, w):
            line = await r.readline(); w.write(line); await w.drain()
            await asyncio.sleep(30)                  # keep the connection (and its fd) open
        async def main():
            loop = asyncio.get_running_loop()
            loop.set_exception_handler(lambda l, ctx: errors.update([ctx.get("message", "?")]))
            srv = await asyncio.start_server(handle, "127.0.0.1", 0, backlog=4096)
            fds = len(os.listdir("/proc/self/fd"))
            conn.send({"ok": True, "port": srv.sockets[0].getsockname()[1], "fds_before_clients": fds,
                       "nofile": resource.getrlimit(resource.RLIMIT_NOFILE)[0]})
            await asyncio.sleep(6)                   # client finishes within ~3 s
            conn.send({"accept_errors": dict(errors)})
        asyncio.run(main())
    except Exception as e:
        conn.send({"ok": False, "error": repr(e)})

async def client(port):
    ok, fails = 0, collections.Counter()
    async def one():
        nonlocal ok
        stage = "connect"
        try:
            r, w = await asyncio.wait_for(asyncio.open_connection("127.0.0.1", port), 3)
            stage = "echo"
            w.write(b"hi\n"); await w.drain()
            if await asyncio.wait_for(r.readline(), 3) == b"hi\n": ok += 1
            else: fails.update([f"{stage}:wrong-reply"])
            return w
        except Exception as e:
            fails.update([f"{stage}:{type(e).__name__}"])
    ws = await asyncio.gather(*(one() for _ in range(CONNS)))
    for w in ws:
        if w: w.close()
    return ok, dict(fails)

def run(limit):
    a, b = mp.Pipe(); p = mp.Process(target=serve, args=(limit, b), daemon=True); p.start()
    if not a.poll(10): raise SystemExit("server did not start")
    hello = a.recv()
    if not hello.get("ok") or not p.is_alive(): raise SystemExit(f"server failed: {hello}")
    t = time.perf_counter(); ok, fails = asyncio.run(client(hello["port"])); dt = time.perf_counter() - t
    srv = a.recv() if a.poll(15) else {"accept_errors": "not reported"}
    p.terminate(); p.join()
    return {"server_nofile": hello["nofile"], "server_fds_before_clients": hello["fds_before_clients"],
            "conns": CONNS, "echoed": ok, "failed": sum(fails.values()), "failures": fails,
            "server_accept_errors": srv["accept_errors"], "client_s": dt}

if __name__ == "__main__":
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft < CONNS + 100:
        resource.setrlimit(resource.RLIMIT_NOFILE, (min(hard, 65536), hard)); soft = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    if soft < CONNS + 100: raise SystemExit(f"client fd limit {soft} too low for {CONNS} connections")
    print(json.dumps({"exp": "e6", "python": sys.version.split()[0], "client_nofile": soft, "rows": [run(1024), run(65536)]}))
