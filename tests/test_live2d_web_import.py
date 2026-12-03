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


class WebModelImportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data = Path(temp.name)
        override = patch.object(live2d, "DATA", self.data)
        override.start()
        self.addCleanup(override.stop)
        app = FastAPI()
        live2d.register_live2d(app)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def model_zip(self, include_texture=True):
        buffer = io.BytesIO()
        manifest = {"FileReferences": {"Moc": "demo.moc3", "Textures": ["textures/顔.png"]}}
        with ZipFile(buffer, "w") as archive:
            archive.writestr("demo/demo.model3.json", json.dumps(manifest))
            archive.writestr("demo/demo.moc3", b"fixture")
            if include_texture:
                archive.writestr("demo/textures/顔.png", b"texture")
        return buffer.getvalue()

    def upload(self, filename="Demo Model.ZIP", content=None, **fields):
        if content is None:
            content = self.model_zip()
        return self.client.post(
            "/api/live2d/import", data=fields,
            files={"file": (filename, content, "application/octet-stream")},
        )

    def test_custom_upload_is_listed_and_serves_unicode_assets(self):
        response = self.upload(model_id="demo", name=" 演示 ", author=" 作者 ", link=" https://example.test/ ")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(response.json()["ok"])
        metadata = {
            "id": "demo", "name": "演示", "author": "作者",
            "link": "https://example.test/", "custom": True,
        }
        catalog = self.client.get("/api/live2d/models").json()
        self.assertEqual(catalog, {"default": live2d.DEFAULT_MODEL, "models": [metadata]})
        response = self.client.get("/api/live2d/model", params={"id": "demo"})
        self.assertEqual(response.status_code, 200)
        model = response.json()
        self.assertEqual(model, {**metadata, "url": model["url"]})
        manifest = self.client.get(model["url"])
        self.assertEqual(manifest.status_code, 200)
        self.assertEqual(manifest.json()["FileReferences"]["Textures"], ["textures/顔.png"])
        assets = model["url"].rsplit("/", 1)[0]
        texture = self.client.get(assets + "/textures/顔.png")
        self.assertEqual(texture.status_code, 200)
        self.assertEqual(texture.content, b"texture")
        self.assertEqual(list((self.data / ".uploads").iterdir()), [])

    def test_automatic_ids_and_builtin_overwrite(self):
        chinese = self.upload(name="中文角色")
        ascii_name = self.upload()
        self.assertEqual(chinese.status_code, 200, chinese.text)
        self.assertRegex(chinese.json()["model"]["id"], r"^custom-[0-9a-f]{8}$")
        self.assertEqual(chinese.json()["model"]["name"], "中文角色")
        self.assertEqual(ascii_name.status_code, 200, ascii_name.text)
        self.assertEqual(ascii_name.json()["model"]["id"], "demo-model")

        model_id = live2d.DEFAULT_MODEL
        first = self.upload(model_id=model_id)
        second = self.upload(model_id=model_id, name="备用名称")
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(second.status_code, 200, second.text)
        info = second.json()["model"]
        self.assertFalse(info["custom"])
        self.assertEqual(info["name"], live2d.MODELS[model_id]["name"])
        self.assertNotEqual(info["url"], first.json()["model"]["url"])
        models = self.client.get("/api/live2d/models").json()["models"]
        self.assertEqual([model["id"] for model in models],
                         [model_id, chinese.json()["model"]["id"], "demo-model"])

    def test_custom_overwrite_preserves_omitted_metadata(self):
        first = self.upload(model_id="demo", name="演示", author="作者", link="https://example.test/")
        second = self.upload(model_id="demo", name="新名称")
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(second.status_code, 200, second.text)
        info = second.json()["model"]
        self.assertEqual(info["name"], "新名称")
        self.assertEqual(info["author"], "作者")
        self.assertEqual(info["link"], "https://example.test/")

    def test_invalid_uploads_are_rejected_and_cleaned_up(self):
        for filename, content in (
            ("model.txt", self.model_zip()),
            ("model.zip", b"not a zip"),
            ("model.zip", self.model_zip(include_texture=False)),
        ):
            with self.subTest(filename=filename, content_length=len(content)):
                self.assertEqual(self.upload(filename, content).status_code, 400)
        self.assertEqual(self.upload(model_id="Invalid!").status_code, 400)
        with patch.object(live2d, "MAX_UPLOAD_BYTES", 1):
            self.assertEqual(self.upload().status_code, 413)
        self.assertEqual(list((self.data / ".uploads").iterdir()), [])
        self.assertEqual(self.client.get("/api/live2d/models").json()["models"], [])

    def test_source_archive_cannot_be_served(self):
        archive = self.model_zip()
        response = self.upload(content=archive, model_id="demo")
        self.assertEqual(response.status_code, 200, response.text)
        source = self.data / "models" / "demo" / "source"
        saved, = source.iterdir()
        self.assertEqual(saved.read_bytes(), archive)
        base = "/live2d/models/demo"
        for path in (
            f"{base}/source/{saved.name}",
            f"{base}/runtime/source/{saved.name}",
            f"{base}/runtime/../../source/{saved.name}",
            f"{base}/runtime/%2e%2e/source/{saved.name}",
        ):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 404)

    def test_delete_custom_model(self):
        imported = self.upload(model_id="demo")
        self.assertEqual(imported.status_code, 200, imported.text)
        path = "/api/live2d/models/demo"
        response = self.client.delete(path)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"ok": True, "id": "demo"})
        self.assertEqual(self.client.get("/api/live2d/model?id=demo").status_code, 404)
        self.assertEqual(self.client.get(imported.json()["model"]["url"]).status_code, 404)
        self.assertEqual(self.client.delete(path).status_code, 404)
        self.assertEqual(self.client.delete("/api/live2d/models/same-sister").status_code, 400)
