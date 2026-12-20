"""`python -m app` starts the server.

The web app's proxy keeps idle connections to this API open. If the server closed one at the moment
the proxy sends a request on it, the request would be lost. So idle connections live long, and the
`Keep-Alive` header says how long: the other side then stops using them in time.
"""

import os

import uvicorn

KEEP_ALIVE_SECONDS = 75


def main() -> None:
    uvicorn.run(
        "app.main:app",
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "4008")),
        timeout_keep_alive=KEEP_ALIVE_SECONDS,
        headers=[("Keep-Alive", f"timeout={KEEP_ALIVE_SECONDS}")],
    )


if __name__ == "__main__":
    main()
