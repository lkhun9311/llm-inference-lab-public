"""E6b: which file descriptors does the E6 server already hold before any client connects?
Same start-up path as e6_fd_limit.py (multiprocessing child, asyncio server on port 0)."""
import asyncio, json, multiprocessing as mp, os

def serve(conn):
    async def main():
        srv = await asyncio.start_server(lambda r, w: None, "127.0.0.1", 0)
        d = os.open("/proc/self/fd", os.O_RDONLY)          # this fd is ours; report it separately
        names = {}
        for fd in sorted(int(x) for x in os.listdir(d)):
            try: names[fd] = os.readlink(f"/proc/self/fd/{fd}")
            except OSError as e: names[fd] = f"<{e.strerror}>"
        conn.send({"listdir_dir_fd": d, "fds": names}); os.close(d); srv.close()
    asyncio.run(main())

if __name__ == "__main__":
    a, b = mp.Pipe(); p = mp.Process(target=serve, args=(b,)); p.start(); r = a.recv(); p.join()
    r["count_including_listing_fds"] = len(r["fds"])
    print(json.dumps({"exp": "e6b", "start_method": mp.get_start_method(), **r}))
