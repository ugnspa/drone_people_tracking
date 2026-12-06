import argparse
import asyncio
import json
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from secrets import token_urlsafe
from tempfile import TemporaryDirectory
from urllib.parse import unquote

import av
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import ClientDisconnect
from starlette.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from config import MODELS, ROOT, RUN
from pipeline import InvalidVideoError, process_video


WEB_ROOT = ROOT / "web"
MAX_UPLOAD_BYTES = 300 * 1024 * 1024
PRIVATE_HEADERS = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"}
LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class AnalysisProgress:
    token: str
    snapshot: tuple[str, int, int | None] = ("preparing", 0, None)

    def report(self, phase, processed, total):
        self.snapshot = (phase, processed, total)


def error(message, status):
    return JSONResponse({"error": message}, status_code=status)


@asynccontextmanager
async def lifespan(app):
    with TemporaryDirectory(prefix="drone-analysis-", ignore_cleanup_errors=True) as directory:
        app.state.directory = Path(directory)
        app.state.analysis_lock = asyncio.Lock()
        app.state.progress = None
        app.state.result_token = None
        yield


async def home(request):
    return FileResponse(WEB_ROOT / "index.html", headers=PRIVATE_HEADERS)


async def save_upload(request, input_path):
    received = 0
    with input_path.open("wb") as file:
        async for chunk in request.stream():
            received += len(chunk)
            if received > MAX_UPLOAD_BYTES:
                raise HTTPException(413, "Failas viršija 300 MiB ribą.")
            if chunk:
                await run_in_threadpool(file.write, chunk)
    if not received:
        raise HTTPException(422, "Įkeltas failas tuščias.")


def analyze_file(input_path, output_path, config, on_progress=None):
    try:
        with av.open(str(input_path)) as source:
            if "mp4" not in source.format.name.split(",") or not source.streams.video:
                raise InvalidVideoError("Expected an MP4 video stream")
    except av.FFmpegError as exc:
        raise InvalidVideoError("Could not open the uploaded video") from exc

    return process_video(input_path, output_path, config,
                         collect_frames=False, browser_video=True,
                         on_progress=on_progress)["selected_count"]


def remove_artifact(path):
    try:
        path.unlink(missing_ok=True)
    except OSError:
        LOGGER.warning("Could not remove temporary artifact %s", path.name, exc_info=True)


async def analyze(request):
    origin = request.headers.get("origin")
    if origin and origin != f"{request.url.scheme}://{request.headers['host']}":
        return error("Įkelkite failą iš vietinės analizės sąsajos.", 403)

    filename = unquote(request.headers.get("x-video-name", ""))
    if request.headers.get("content-type") != "video/mp4" or not filename.lower().endswith(".mp4"):
        return error("Pasirinkite termovizorinį MP4 failą.", 415)

    length = request.headers.get("content-length")
    if length is not None and (not length.isascii() or not length.isdecimal()):
        return error("Nepavyko nustatyti failo dydžio.", 400)
    if length is not None and int(length) > MAX_UPLOAD_BYTES:
        return error("Failas viršija 300 MiB ribą.", 413)

    state = request.app.state
    if state.analysis_lock.locked():
        return error("Jau vyksta analizė. Palaukite, kol ji baigsis.", 409)

    async with state.analysis_lock:
        token = token_urlsafe(24)
        progress_token = request.headers.get("x-progress-token")
        progress = AnalysisProgress(progress_token) if progress_token else None
        state.progress = progress
        input_path = state.directory / "input.mp4"
        output_path = state.directory / f"{token}.mp4"
        try:
            await save_upload(request, input_path)
            report = progress.report if progress else None
            count = await run_in_threadpool(analyze_file, input_path, output_path, state.config, report)
        except HTTPException as exc:
            return error(exc.detail, exc.status_code)
        except ClientDisconnect:
            return error("Failo įkėlimas nutrūko.", 400)
        except (InvalidVideoError, av.InvalidDataError, av.EOFError, av.DecoderNotFoundError):
            return error("Nepavyko nuskaityti vaizdo. Pasirinkite tinkamą MP4 įrašą.", 422)
        except FileNotFoundError:
            LOGGER.exception("Analysis file is missing")
            return error("Trūksta analizės failų. Patikrinkite projekto modelių katalogą.", 503)
        except Exception:
            LOGGER.exception("Video analysis failed")
            return error("Analizė nepavyko. Techninė informacija pateikta serverio terminale.", 500)
        else:
            previous = state.result_token
            state.result_token = token
            if previous:
                remove_artifact(state.directory / f"{previous}.mp4")
            return JSONResponse({"selected_count": count, "video_url": f"/api/videos/{token}"},
                                headers=PRIVATE_HEADERS)
        finally:
            state.progress = None
            remove_artifact(input_path)
            if state.result_token != token:
                remove_artifact(output_path)


async def progress_events(request):
    token = request.path_params["token"]
    state = request.app.state

    async def events():
        previous = None
        loop = asyncio.get_running_loop()
        registration_deadline = loop.time() + 5
        while True:
            progress = state.progress
            if progress is not None and progress.token == token:
                snapshot = progress.snapshot
                if snapshot != previous:
                    previous = snapshot
                    phase, processed, total = snapshot
                    payload = {"phase": phase, "processed_frames": processed, "total_frames": total}
                    yield f"data: {json.dumps(payload)}\n\n"
            elif previous is not None or loop.time() >= registration_deadline:
                yield "event: finished\ndata: {}\n\n"
                return
            await asyncio.sleep(0.25)

    return StreamingResponse(events(), media_type="text/event-stream", headers=PRIVATE_HEADERS)


async def video(request):
    state = request.app.state
    token = request.path_params["token"]
    if token != state.result_token:
        return error("Šis įrašas nepasiekiamas.", 404)
    return FileResponse(
        state.directory / f"{token}.mp4", media_type="video/mp4",
        filename="anotuotas-irasas.mp4", content_disposition_type="inline",
        headers=PRIVATE_HEADERS,
    )


def create_app(device="cpu"):
    app = Starlette(
        lifespan=lifespan,
        middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])],
        routes=[
            Route("/", home),
            Route("/api/analyze", analyze, methods=["POST"]),
            Route("/api/progress/{token}", progress_events),
            Route("/api/videos/{token}", video),
            Mount("/assets", app=StaticFiles(directory=WEB_ROOT / "assets")),
        ],
    )
    app.state.config = RUN | {"device": device, "video_codec": "libx264"}
    return app


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description="Vietinė termovizorinių įrašų analizės sąsaja.")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda:0"))
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    app = create_app(args.device)
    config = app.state.config
    required = [MODELS[config["detector"]][1]]
    if config["reid"] == "integrated":
        required.append(config["reid_model"])
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        parser.exit(1, "Trūksta šių modelių failų.\n" + "\n".join(missing) + "\n")

    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
