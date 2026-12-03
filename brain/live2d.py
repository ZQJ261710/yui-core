"""Prepare local Cubism assets and serve the Live2D test page."""

import argparse
import asyncio
import hashlib
import json
import locale
import logging
import re
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from http.client import IncompleteRead
from pathlib import Path, PureWindowsPath
from urllib.request import Request, urlopen
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

try:
    from ntpath import isreserved
except ImportError:  # Python 3.11 and 3.12
    def isreserved(name: str) -> bool:
        return PureWindowsPath(name).is_reserved()


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "live2d"
PAGE = ROOT / "webui" / "live2d"
DEFAULT_MODEL = "same-sister"
MODELS = {
    DEFAULT_MODEL: {"name": "鲨鱼修女", "author": "いちごミルク", "link": "https://booth.pm/zh-tw/items/4499251"},
    "kamiyahakuko": {"name": "神宫白子"},
    "jian": {"name": "简"},
}
MODEL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
MAX_UPLOAD_BYTES = 250 * 1024 * 1024
RUNTIME = {
    "live2dcubismcore.min.js": (
        "https://cubism.live2d.com/sdk-web/cubismcore/live2dcubismcore.min.js",
        "25ae938cb4fe282ce189b357bcc97e603d1e1f7ec78bf04150d401c23cdc792f",
    ),
    "pixi.min.js": (
        "https://cdn.jsdelivr.net/npm/pixi.js@6.5.10/dist/browser/pixi.min.js",
        "403f2f2ee8145fa17f60c5c89403056efe2680e5096ec2762036486914ed19c5",
    ),
    "cubism4.min.js": (
        "https://cdn.jsdelivr.net/npm/pixi-live2d-display@0.4.0/dist/cubism4.min.js",
        "af1267e6d52759b245766c578d905bfa025b532d5c3cc727c370957c4409e21b",
    ),
}


def ensure_runtime_script(name: str) -> Path:
    url, digest = RUNTIME[name]
    folder = DATA / "runtime"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / name
    if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == digest:
        return target
    request = Request(url, headers={"User-Agent": "Yui-Core/1.0"})
    with urlopen(request, timeout=30) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"运行库校验失败，请核对上游版本：{name}")
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as temp:
        temp.write(content)
    Path(temp.name).replace(target)
    return target


def install_runtime():
    for name in RUNTIME:
        ensure_runtime_script(name)


def model_files(manifest):
    refs = manifest["FileReferences"]
    if not refs.get("Textures"):
        raise ValueError("模型未列出贴图")
    yield refs["Moc"], ".moc3"
    for texture in refs["Textures"]:
        yield texture, ".png"
    for key in ("Physics", "Pose", "DisplayInfo", "UserData"):
        if refs.get(key):
            yield refs[key], ".json"
    for expression in refs.get("Expressions", []):
        yield expression["File"], ".json"
    for motions in refs.get("Motions", {}).values():
        for motion in motions:
            yield motion["File"], ".json"
            if motion.get("Sound"):
                yield motion["Sound"], (".wav", ".mp3", ".ogg")


def safe_asset(name, suffix):
    path = PureWindowsPath(name)
    if (path.anchor or not path.parts or ".." in path.parts or
            any(c in name for c in '\\:%?#<>|"*') or
            any(part.endswith((" ", ".")) or isreserved(part)
                for part in path.parts) or not name.lower().endswith(suffix)):
        raise ValueError(f"模型资源路径无效：{name}")
    return Path(*path.parts)


@contextmanager
def archive_reader(archive):
    if archive.suffix.lower() == ".rar":
        def tar(*args):
            return subprocess.check_output(["tar", *args], stderr=subprocess.PIPE)

        listing = tar("-tf", str(archive))
        try:
            names = listing.decode("utf-8").splitlines()
        except UnicodeDecodeError:
            names = listing.decode(locale.getencoding()).splitlines()
        yield names, lambda member: tar("-xOf", str(archive), "--", member)
    elif archive.name.endswith(".model3.json"):
        # A previously imported local runtime can be registered without its ZIP.
        yield [archive.name], lambda name: (archive.parent / name).read_bytes()
    else:
        with ZipFile(archive, metadata_encoding="cp932") as package:
            yield package.namelist(), package.read


def read_model_metadata(path: Path) -> dict[str, str] | None:
    try:
        info = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if not isinstance(info, dict) or not isinstance(info.get("name"), str):
        return None
    metadata = {key: info.get(key, "") for key in ("name", "author", "link")}
    if any(not isinstance(value, str) for value in metadata.values()):
        return None
    return metadata


def get_model_catalog(data: Path | None = None) -> dict[str, dict]:
    base_data = DATA if data is None else data
    catalog = {key: {**info, "custom": False} for key, info in MODELS.items()}
    models = base_data / "models"
    if models.is_dir():
        for folder in sorted(models.iterdir()):
            key = folder.name
            if key in MODELS or not MODEL_ID_RE.fullmatch(key) or not folder.is_dir():
                continue
            metadata = read_model_metadata(folder / "meta.json")
            if metadata is not None:
                catalog[key] = {**metadata, "custom": True}
    return catalog


def import_model(archive, data=None, model_id=DEFAULT_MODEL, *,
                 name=None, author=None, link=None, allow_custom=False):
    base_data = DATA if data is None else data
    folder = base_data / "models" / model_id
    meta = folder / "meta.json"
    custom = model_id not in MODELS
    if custom and (not MODEL_ID_RE.fullmatch(model_id) or not (allow_custom or meta.is_file())):
        raise ValueError(f"未知角色：{model_id}")
    runtime = folder / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    with archive_reader(archive) as (names, read):
        manifests = [p for p in names if p.endswith(".model3.json")
                     and "__MACOSX" not in p.split("/") and not Path(p).name.startswith("._")]
        if len(manifests) != 1:
            raise ValueError(f"需要一个 .model3.json，实际找到 {len(manifests)} 个")
        manifest_path = manifests[0]
        prefix = manifest_path[:-len(manifest_path.split("/")[-1])]
        raw = read(manifest_path)
        model = json.loads(raw.decode("utf-8-sig"))
        try:
            assets = [(asset, safe_asset(asset, suffix)) for asset, suffix in model_files(model)]
        except (AttributeError, KeyError, TypeError) as exc:
            raise ValueError("模型资源引用格式无效") from exc
        # Published files must inherit the project's permissions on Windows.
        temp = folder / f".import-{uuid4().hex}"
        temp.mkdir()
        try:
            stage = temp / "model"
            stage.mkdir()
            for asset, relative_path in assets:
                target = stage / relative_path
                try:
                    content = read(prefix + asset)
                except KeyError:
                    raise ValueError(f"压缩包缺少模型引用：{asset}") from None
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
            (stage / "avatar.model3.json").write_bytes(raw)
            if custom:
                previous = read_model_metadata(meta) or {}
                name = previous.get("name") if name is None else name
                author = previous.get("author") if author is None else author
                link = previous.get("link") if link is None else link
                metadata = {
                    "name": (name or model_id).strip(),
                    "author": (author or "").strip(),
                    "link": (link or "").strip(),
                }
                staged_meta = temp / "meta.json"
                staged_meta.write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
            source = folder / "source"
            source.mkdir(exist_ok=True)
            if archive.suffix.lower() in (".zip", ".rar") and archive.resolve().parent != source.resolve():
                saved = temp / archive.name
                shutil.copyfile(archive, saved)
                saved.replace(source / archive.name)
            version = uuid4().hex
            stage.rename(runtime / version)
            pointer = temp / "active"
            pointer.write_text(version, encoding="ascii")
            pointer.replace(folder / "active")
            if custom:
                staged_meta.replace(meta)
        finally:
            shutil.rmtree(temp)


def delete_custom_model(model_id: str, data: Path | None = None) -> None:
    if model_id in MODELS:
        raise ValueError("内置角色不支持删除")
    if not MODEL_ID_RE.fullmatch(model_id):
        raise ValueError("角色 ID 格式无效")
    base_data = DATA if data is None else data
    folder = base_data / "models" / model_id
    if not folder.is_dir() or not (folder / "meta.json").is_file():
        raise FileNotFoundError("自定义角色不存在")
    shutil.rmtree(folder)


def register_live2d(app: FastAPI):
    legacy = DATA / "active"
    if legacy.is_file() and not (DATA / "models" / DEFAULT_MODEL / "active").exists():
        try:
            old = legacy.read_text(encoding="ascii").strip()
            if len(old) != 32 or any(c not in "0123456789abcdef" for c in old):
                raise ValueError("旧模型索引无效")
            import_model(DATA / "assets" / old / "avatar.model3.json", DATA)
        except (OSError, ValueError, TypeError, KeyError) as error:
            logging.getLogger(__name__).warning("旧模型迁移失败，请重新导入：%s", error)
    app.mount("/live2d/ui", StaticFiles(directory=PAGE), name="live2d-ui")

    @app.get("/live2d-test", include_in_schema=False)
    def test_page():
        return FileResponse(PAGE / "index.html")

    @app.get("/live2d/runtime/{name}", include_in_schema=False)
    def runtime(name: str):
        if name not in RUNTIME:
            raise HTTPException(404, "未知运行库")
        try:
            script = ensure_runtime_script(name)
        except (OSError, ValueError, IncompleteRead) as exc:
            logging.getLogger(__name__).warning("Live2D 运行库准备失败 %s: %s", name, exc)
            raise HTTPException(503, f"无法准备运行库：{name}") from exc
        return FileResponse(script, media_type="text/javascript")

    @app.get("/live2d/models/{model_id}/runtime/{asset_path:path}", include_in_schema=False)
    def model_asset(model_id: str, asset_path: str):
        if model_id not in get_model_catalog(DATA) or ".." in PureWindowsPath(asset_path).parts:
            raise HTTPException(404)
        try:
            runtime_root = (DATA / "models" / model_id / "runtime").resolve()
            target = (runtime_root / asset_path).resolve()
            if target.is_relative_to(runtime_root) and target.is_file():
                return FileResponse(target)
        except (OSError, RuntimeError, ValueError) as exc:
            raise HTTPException(404) from exc
        raise HTTPException(404)

    @app.get("/api/live2d/models")
    def list_models():
        return {"default": DEFAULT_MODEL, "models": [
            {"id": key, **info} for key, info in get_model_catalog(DATA).items()
            if (DATA / "models" / key / "active").is_file()
        ]}

    @app.get("/api/live2d/model")
    def model_status(id: str = DEFAULT_MODEL):
        catalog = get_model_catalog(DATA)
        if id not in catalog:
            raise HTTPException(404, "未知角色")
        base = DATA / "models" / id
        pointer = base / "active"
        if not pointer.is_file():
            raise HTTPException(404, "尚未导入模型")
        version = pointer.read_text(encoding="ascii").strip()
        if len(version) != 32 or any(c not in "0123456789abcdef" for c in version):
            raise HTTPException(409, "模型索引损坏，请重新导入")
        folder = base / "runtime" / version
        try:
            model = json.loads((folder / "avatar.model3.json").read_text(encoding="utf-8-sig"))
            for name, suffix in model_files(model):
                if not (folder / safe_asset(name, suffix)).is_file():
                    raise ValueError(f"缺少模型引用：{name}")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise HTTPException(409, f"模型资源不完整，请重新导入：{exc}") from exc
        return {"id": id, **catalog[id], "url": f"/live2d/models/{id}/runtime/{version}/avatar.model3.json"}

    @app.post("/api/live2d/import")
    async def upload_model(
        file: UploadFile = File(...),
        model_id: str = Form(""),
        name: str = Form(""),
        author: str = Form(""),
        link: str = Form(""),
    ):
        filename = Path(file.filename or "")
        suffix = filename.suffix
        if suffix.lower() not in (".zip", ".rar"):
            raise HTTPException(400, "请选择 ZIP 或 RAR 文件")
        display_name = name.strip() or None
        resolved_id = model_id
        if not resolved_id:
            slug = re.sub(r"[^a-z0-9]+", "-", (display_name or filename.stem).lower())
            resolved_id = slug.strip("-")[:48].rstrip("-") or f"custom-{uuid4().hex[:8]}"
        if not MODEL_ID_RE.fullmatch(resolved_id):
            raise HTTPException(400, "角色 ID 格式无效")

        uploads = DATA / ".uploads"
        uploads.mkdir(parents=True, exist_ok=True)
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(dir=uploads, suffix=suffix, delete=False) as temp:
                temp_path = Path(temp.name)
                size = 0
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        raise HTTPException(413, "模型压缩包不能超过 250 MB")
                    temp.write(chunk)
            await asyncio.to_thread(
                import_model, temp_path, DATA, resolved_id,
                name=display_name, author=author or None, link=link or None, allow_custom=True,
            )
        except (BadZipFile, ValueError, subprocess.SubprocessError) as exc:
            raise HTTPException(400, str(exc)) from exc
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
        return {"ok": True, "model": model_status(resolved_id)}

    @app.delete("/api/live2d/models/{model_id}")
    def remove_model(model_id: str):
        try:
            delete_custom_model(model_id, DATA)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        return {"ok": True, "id": model_id}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="准备 Live2D 本地运行库并导入模型")
    parser.add_argument("--runtime-only", action="store_true", help="仅安装网页运行库，保留现有模型")
    parser.add_argument("--id", choices=MODELS, default=DEFAULT_MODEL)
    parser.add_argument("archive", nargs="?", type=Path)
    args = parser.parse_args()
    try:
        install_runtime()
        if args.runtime_only:
            parser.exit(0, "网页运行库已就绪。\n")
        archive = args.archive
        if archive is None:
            source = DATA / "models" / args.id / "source"
            choices = [p for p in source.glob("*") if p.suffix.lower() in (".zip", ".rar")]
            if len(choices) == 1:
                archive = choices[0]
            elif args.id == DEFAULT_MODEL and not choices:
                archive = DATA / "Same_Sister.zip"
            else:
                raise ValueError("请指定要导入的 ZIP 或 RAR 文件")
        import_model(archive, model_id=args.id)
    except (OSError, IncompleteRead, BadZipFile, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"准备失败：{error}\n")
    print("模型准备完成，请打开 http://127.0.0.1:8000/live2d-test")
