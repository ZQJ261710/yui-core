import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from fastapi import FastAPI
from fastapi.testclient import TestClient

from brain import live2d


class ModelImportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data = Path(temp.name)
        self.archive = self.data / "Same_Sister.zip"
        override = patch.object(live2d, "DATA", self.data)
        override.start()
        self.addCleanup(override.stop)
        app = FastAPI()
        live2d.register_live2d(app)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def write_model(self, texture="textures/顔.png"):
        manifest = {"FileReferences": {"Moc": "demo.moc3", "Textures": [texture]}}
        with ZipFile(self.archive, "w") as archive:
            archive.writestr("demo/demo.model3.json", json.dumps(manifest))
            archive.writestr("demo/demo.moc3", b"fixture")
            archive.writestr("demo/textures/顔.png", b"fixture")
            archive.writestr("demo/private.txt", b"unrelated")

    def test_runtime_first_load_and_offline_reload(self):
        body = b"/* runtime fixture */"
        url = "https://example.test/script.js"
        scripts = {"script.js": (url, hashlib.sha256(body).hexdigest())}
        with patch.object(live2d, "RUNTIME", scripts), patch.object(live2d, "urlopen") as download:
            download.side_effect = [io.BytesIO(b"bad digest"), io.BytesIO(body)]
            self.assertEqual(self.client.get("/live2d/runtime/unknown.js").status_code, 404)
            download.assert_not_called()
            path = "/live2d/runtime/script.js"
            self.assertEqual(self.client.get(path).status_code, 503)
            self.assertFalse((self.data / "runtime" / "script.js").exists())
            for _ in range(2):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.content, body)
            self.assertEqual(download.call_count, 2)
            request = download.call_args.args[0]
            self.assertEqual(request.full_url, url)
            self.assertIn("Yui-Core", request.get_header("User-agent"))

    def test_only_referenced_files_are_published(self):
        self.assertEqual(self.client.get("/api/live2d/model").status_code, 404)
        self.write_model()
        live2d.import_model(self.archive, self.data)
        url = self.client.get("/api/live2d/model").json()["url"]
        base = url.rsplit("/", 1)[0]
        self.assertEqual(self.client.get(url).status_code, 200)
        self.assertEqual(self.client.get(base + "/textures/顔.png").content, b"fixture")
        for path in (base + "/private.txt", "/live2d/assets/Same_Sister.zip"):
            self.assertEqual(self.client.get(path).status_code, 404)
        next((self.data / "models").rglob("*.png")).unlink()
        self.assertEqual(self.client.get("/api/live2d/model").status_code, 409)

    def test_invalid_reimport_preserves_current_model(self):
        self.write_model()
        live2d.import_model(self.archive, self.data)
        pointer = self.data / "models" / live2d.DEFAULT_MODEL / "active"
        active = pointer.read_text()
        for ref in ("missing.png", "../outside.png", "https://example.com/image.png"):
            with self.subTest(ref=ref):
                self.write_model(ref)
                with self.assertRaises(ValueError):
                    live2d.import_model(self.archive, self.data)
                self.assertEqual(pointer.read_text(), active)

    def test_catalog_selects_independently_and_keeps_archives_private(self):
        self.write_model()
        for key in ("same-sister", "jian", "kamiyahakuko", "jian"):
            live2d.import_model(self.archive, self.data, key)
        catalog = self.client.get("/api/live2d/models").json()
        self.assertEqual([m["id"] for m in catalog["models"]], list(live2d.MODELS))
        self.assertEqual(self.client.get("/api/live2d/model").json()["id"], "same-sister")
        for key in live2d.MODELS:
            response = self.client.get("/api/live2d/model", params={"id": key}).json()
            self.assertEqual(self.client.get(response["url"]).status_code, 200)
            self.assertTrue((self.data / "models" / key / "source" / self.archive.name).exists())
            self.assertEqual(self.client.get(f"/live2d/models/{key}/source/{self.archive.name}").status_code, 404)
        self.assertEqual(self.client.get("/api/live2d/model?id=unknown").status_code, 404)

    def test_existing_shark_migrates_without_publishing_old_assets(self):
        version = "a" * 32
        folder = self.data / "assets" / version
        folder.mkdir(parents=True)
        (self.data / "active").write_text(version)
        self.write_model()
        with ZipFile(self.archive) as source:
            for name in ("demo.moc3", "textures/顔.png", "private.txt", "demo.model3.json"):
                target = folder / ("avatar.model3.json" if name.endswith(".model3.json") else name)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(source.read("demo/" + name))
        app = FastAPI()
        live2d.register_live2d(app)
        with TestClient(app) as client:
            info = client.get("/api/live2d/model").json()
            self.assertEqual(client.get(info["url"]).status_code, 200)
            self.assertEqual(client.get(f"/live2d/assets/{version}/private.txt").status_code, 404)
