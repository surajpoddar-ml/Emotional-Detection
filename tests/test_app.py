import unittest
from streamlit.testing.v1 import AppTest

from src.config import PROJECT_ROOT


class TestStreamlitApp(unittest.TestCase):
    def test_app_renders_tabs_and_metrics(self) -> None:
        app_path = str(PROJECT_ROOT / "app.py")
        at = AppTest.from_file(app_path, default_timeout=20)
        at.run()
        self.assertFalse(at.exception)
        self.assertGreaterEqual(len(at.title), 1)
        self.assertEqual(
            at.title[0].value, "Emotion Detection Using AI & Machine Learning"
        )
        self.assertGreaterEqual(len(at.tabs), 3)
        self.assertGreaterEqual(len(at.metric), 4)


if __name__ == "__main__":
    unittest.main()
