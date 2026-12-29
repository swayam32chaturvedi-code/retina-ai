import os, unittest
from fastapi.testclient import TestClient
from app.main import app

class APITests(unittest.TestCase):
    def setUp(self):
        for k in ("SUPABASE_URL", "SUPABASE_ANON_KEY", "ALLOW_ANONYMOUS"):
            os.environ.pop(k, None)
        os.environ["MODEL_PATH"] = "/nonexistent/best.pt"
        self.c = TestClient(app)

    def post(self, data):
        return self.c.post("/api/predict", files={"file": ("a.png", data, "image/png")})

    def test_health_and_info_are_honest(self):
        self.assertFalse(self.c.get("/api/health").json()["model_available"])
        self.assertIsNone(self.c.get("/api/model-info").json()["test_metrics"])

    def test_closed_by_default(self):
        self.assertEqual(self.post(b"x").status_code, 503)

    def test_bad_file_rejected(self):
        os.environ["ALLOW_ANONYMOUS"] = "true"
        self.assertEqual(self.post(b"not an image").status_code, 415)

    def test_token_required(self):
        os.environ.update(SUPABASE_URL="http://example.invalid", SUPABASE_ANON_KEY="x")
        self.assertEqual(self.c.get("/api/history").status_code, 401)

if __name__ == "__main__":
    unittest.main()
